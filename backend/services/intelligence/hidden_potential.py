"""Module 2: Hidden Potential Detector — uncover capabilities beyond keywords.

Identifies inferred technical capabilities, transferable skills, and adjacent
technology experience linked directly to verbatim resume statements. Evaluates
transferable fit across target job roles without relying purely on exact
keyword matching.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from backend.services.intelligence.role_taxonomy import (
    CAPABILITY_SIGNAL_RULES,
    TARGET_ROLES,
    find_adjacent_technologies,
)
from backend.services.intelligence.schemas import (
    EvidenceUnit,
    HiddenPotentialReport,
    InferredCapability,
    RoleCapabilityMatch,
    RolePotentialMatch,
    SharedResumeContext,
)
from backend.services.intelligence.shared_engine import (
    AIReasoningEngine,
    EvidenceRelationshipEngine,
    build_shared_resume_context,
    compute_semantic_similarity,
    skill_word_in_text,
)
from backend.utils.matching import normalize_skill


def _confidence_label(score: float) -> str:
    if score >= 0.78:
        return "High"
    if score >= 0.55:
        return "Medium"
    return "Low"


def _excerpt_for_trigger(text: str, trigger: str, max_len: int = 240) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_len:
        return clean
    pos = clean.lower().find(trigger.lower())
    if pos < 0:
        return clean[:max_len].strip() + "..."
    start = max(0, pos - 60)
    end = min(len(clean), start + max_len)
    excerpt = clean[start:end].strip()
    if start > 0:
        excerpt = "..." + excerpt
    if end < len(clean):
        excerpt = excerpt + "..."
    return excerpt


def _is_explicitly_listed_skill(capability: str, explicit_skills_norm: set[str]) -> bool:
    cap_norm = normalize_skill(capability)
    if cap_norm in explicit_skills_norm:
        return True
    return any(cap_norm in s or s == cap_norm for s in explicit_skills_norm if len(s) >= 4)


def _discover_capabilities_deterministic(
    context: SharedResumeContext,
    embedder: Any = None,
) -> Tuple[List[InferredCapability], List[InferredCapability]]:
    """Scan evidence units for indirect technical & transferable capabilities."""
    explicit_norm = {normalize_skill(s) for s in context.skills}
    hidden: List[InferredCapability] = []
    transferable: List[InferredCapability] = []
    seen_capabilities: set[str] = set()

    # Prefer substantive units (projects, experience, internships, achievements)
    units = [u for u in context.evidence_units if u.source_type != "skills"]
    if not units:
        return hidden, transferable

    for rule in CAPABILITY_SIGNAL_RULES:
        cap_name = rule["capability"]
        cap_type = rule["type"]
        triggers = rule["triggers"]

        best_unit: Optional[EvidenceUnit] = None
        best_trigger = ""
        best_score = 0.0

        for unit in units:
            hay = f"{unit.title} {unit.text}".lower()
            matched_triggers = [t for t in triggers if t in hay]
            if matched_triggers:
                # Score rises with number of corroborating cues & practical source type
                base = 0.56 + min(len(matched_triggers), 4) * 0.09
                if unit.source_type in ("work_experience", "internship", "personal_project", "academic_project"):
                    base += 0.06
                score = min(0.95, base)
                if score > best_score:
                    best_score = score
                    best_unit = unit
                    best_trigger = matched_triggers[0]
            elif embedder is not None and len(unit.text) >= 30:
                sim = compute_semantic_similarity(cap_name, unit.text, embedder)
                if sim >= 0.52 and sim > best_score:
                    best_score = min(0.76, sim)
                    best_unit = unit
                    best_trigger = ""

        if best_unit is None:
            continue

        cap_key = cap_name.lower()
        if cap_key in seen_capabilities:
            continue
        seen_capabilities.add(cap_key)

        excerpt = (
            _excerpt_for_trigger(best_unit.text, best_trigger)
            if best_trigger
            else best_unit.text[:240].strip()
        )
        explicit = _is_explicitly_listed_skill(cap_name, explicit_norm)
        missing_ev = (
            f"Resume hints at {cap_name} but lacks explicit scope, tools, or measurable outcomes."
            if best_score < 0.8
            else f"Consider naming '{cap_name}' explicitly and adding a concrete outcome or metric."
        )
        item = InferredCapability(
            capability=cap_name,
            capability_type=cap_type,
            label=(
                "Inferred from project/experience context (explicitly named in skills)"
                if explicit
                else "Inferred capability (not explicitly claimed)"
            ),
            original_evidence=excerpt,
            evidence_section=best_unit.section,
            evidence_id=best_unit.evidence_id,
            reasoning=rule["reasoning"],
            confidence_level=_confidence_label(best_score),  # type: ignore[arg-type]
            confidence_score=round(best_score, 2),
            relevant_roles=rule["roles"],
            missing_evidence=missing_ev,
            recommendations=[rule["recommendation"]],
        )

        if cap_type == "transferable_skill":
            transferable.append(item)
        else:
            # Show technical capabilities in hidden list (prioritize ones NOT already listed as exact keywords)
            if not explicit:
                hidden.append(item)
            else:
                # Still keep strong contextual technical inferences as transferable signals
                item.capability_type = "adjacent_concept"
                hidden.append(item)

    hidden.sort(key=lambda c: c.confidence_score, reverse=True)
    transferable.sort(key=lambda c: c.confidence_score, reverse=True)
    return hidden, transferable


class _LLMHiddenItem(BaseModel):
    capability: str
    capability_type: str = "technical_capability"
    original_evidence: str
    reasoning: str
    confidence_score: float = Field(default=0.65, ge=0.0, le=1.0)
    relevant_roles: List[str] = Field(default_factory=list)
    recommendation: str = ""


class _LLMHiddenPayload(BaseModel):
    inferred: List[_LLMHiddenItem] = Field(default_factory=list)


def _augment_with_llm(
    context: SharedResumeContext,
    hidden: List[InferredCapability],
    transferable: List[InferredCapability],
    ai_engine: AIReasoningEngine,
) -> bool:
    if not ai_engine.is_available() or not context.evidence_units:
        return False

    corpus = "\n".join(
        f"[{u.section}] {u.title}: {u.text}"
        for u in context.evidence_units
        if u.source_type != "skills"
    )[:4000]
    if not corpus.strip():
        return False

    existing_names = {c.capability.lower() for c in hidden + transferable}
    system_prompt = (
        "You analyze resumes for hidden and transferable capabilities NOT explicitly listed as keywords. "
        "Every inferred capability MUST quote verbatim text from the resume as original_evidence. "
        "Never invent facts. Return ONLY valid JSON."
    )
    user_prompt = (
        'Return JSON: {"inferred": [{"capability": "...", "capability_type": "technical_capability|transferable_skill", '
        '"original_evidence": "exact quote from resume", "reasoning": "...", "confidence_score": 0.7, '
        '"relevant_roles": ["Backend Developer"], "recommendation": "..."}]}\n\n'
        f"Already listed skills: {context.skills[:25]}\n"
        f"Already detected capabilities: {sorted(existing_names)[:20]}\n"
        f"Resume statements:\n{corpus}"
    )
    payload, _err = ai_engine.query_json(system_prompt, user_prompt, _LLMHiddenPayload)
    if not payload or not isinstance(payload, _LLMHiddenPayload):
        return False

    added = False
    for raw in payload.inferred[:6]:
        name = raw.capability.strip()
        if not name or name.lower() in existing_names:
            continue
        # Anti-hallucination guard: discard any inference whose quote does not appear in resume text
        if not ai_engine.verify_quote_exists(raw.original_evidence, corpus):
            continue
        existing_names.add(name.lower())
        cap_type = "transferable_skill" if raw.capability_type == "transferable_skill" else "technical_capability"
        item = InferredCapability(
            capability=name,
            capability_type=cap_type,  # type: ignore[arg-type]
            label="Inferred capability (AI reasoning, not confirmed skill)",
            original_evidence=raw.original_evidence.strip()[:260],
            evidence_section="Resume Context",
            reasoning=raw.reasoning.strip(),
            confidence_level=_confidence_label(raw.confidence_score),  # type: ignore[arg-type]
            confidence_score=round(raw.confidence_score, 2),
            relevant_roles=raw.relevant_roles[:4] or ["Software Developer"],
            missing_evidence="Add explicit confirmation and measurable impact to turn this inference into direct evidence.",
            recommendations=[raw.recommendation.strip()] if raw.recommendation.strip() else [],
        )
        if cap_type == "transferable_skill":
            transferable.append(item)
        else:
            hidden.append(item)
        added = True
    return added


def _match_target_role(
    role_name: str,
    context: SharedResumeContext,
    all_inferred: List[InferredCapability],
    job_description: str = "",
) -> RolePotentialMatch:
    """Compare candidate's direct + transferable evidence against a target role."""
    role_meta = TARGET_ROLES.get(role_name) or TARGET_ROLES["Software Developer"]
    effective_role = role_name if role_name in TARGET_ROLES else "Software Developer"
    expected_skills = list(role_meta["expected_skills"])
    core_capabilities = list(role_meta["core_capabilities"])

    # Incorporate skills mentioned in optional custom JD text
    if job_description and job_description.strip():
        jd_lower = job_description.lower()
        for skill_group in ("python", "java", "flask", "django", "fastapi", "spring boot", "react", "node.js", "sql", "docker", "kubernetes", "aws", "pytorch", "tensorflow", "pandas"):
            if skill_word_in_text(skill_group, jd_lower) and skill_group not in expected_skills:
                expected_skills.insert(0, skill_group)

    cand_text = " ".join(u.text for u in context.evidence_units if u.source_type != "skills")
    cand_skills_norm = {normalize_skill(s): s for s in context.skills}
    inferred_map = {c.capability.lower(): c for c in all_inferred}

    existing_caps: List[RoleCapabilityMatch] = []
    transferable_caps: List[RoleCapabilityMatch] = []
    needs_verification: List[RoleCapabilityMatch] = []
    learning_areas: List[str] = []

    # 1. Core capabilities check
    for cap in core_capabilities:
        cap_lower = cap.lower()
        inf = inferred_map.get(cap_lower)
        if inf:
            if inf.confidence_score >= 0.72:
                existing_caps.append(
                    RoleCapabilityMatch(
                        capability=cap,
                        status="Strong evidence",
                        evidence=inf.original_evidence,
                        note=f"Supported in {inf.evidence_section}.",
                        confidence_level=inf.confidence_level,
                    )
                )
            else:
                transferable_caps.append(
                    RoleCapabilityMatch(
                        capability=cap,
                        status="Related experience",
                        evidence=inf.original_evidence,
                        note=inf.reasoning,
                        confidence_level=inf.confidence_level,
                    )
                )
        elif any(word in cand_text.lower() for word in cap_lower.split() if len(word) >= 4):
            transferable_caps.append(
                RoleCapabilityMatch(
                    capability=cap,
                    status="Related experience",
                    evidence="Partial phrasing found in resume context.",
                    note=f"Could transfer into {effective_role} with clearer evidence.",
                    confidence_level="Low",
                )
            )
        else:
            needs_verification.append(
                RoleCapabilityMatch(
                    capability=cap,
                    status="Requires verification",
                    evidence="No explicit mention found.",
                    note=f"Explore during screening or add supporting project details.",
                    confidence_level="Low",
                )
            )

    # 2. Expected technology check — detect adjacent transferable ecosystems!
    adjacent_notes: List[str] = []
    for target_skill in expected_skills[:10]:
        t_norm = normalize_skill(target_skill)
        if t_norm in cand_skills_norm or skill_word_in_text(target_skill, cand_text):
            existing_caps.append(
                RoleCapabilityMatch(
                    capability=target_skill.title() if len(target_skill) > 3 else target_skill.upper(),
                    status="Strong evidence",
                    evidence=f"Found directly in resume ({cand_skills_norm.get(t_norm, target_skill)}).",
                    note="Direct technology alignment.",
                    confidence_level="High",
                )
            )
            continue

        adjacent = find_adjacent_technologies(target_skill, context.skills)
        if adjacent:
            adj_str = ", ".join(adjacent[:3])
            label = target_skill.title() if len(target_skill) > 3 else target_skill.upper()
            transferable_caps.append(
                RoleCapabilityMatch(
                    capability=f"{label} (adjacent: {adj_str})",
                    status="Transferable concept",
                    evidence=f"Candidate has related ecosystem experience: {adj_str}.",
                    note=f"Core concepts from {adj_str} often transfer to {label} with ramp-up time.",
                    confidence_level="Medium",
                )
            )
            adjacent_notes.append(f"{adj_str} → {label}")
            learning_areas.append(f"Bridge {adj_str} knowledge to {label}")
        else:
            label = target_skill.title() if len(target_skill) > 3 else target_skill.upper()
            needs_verification.append(
                RoleCapabilityMatch(
                    capability=label,
                    status="Learning gap",
                    evidence="Not demonstrated in resume.",
                    note="Consider adding a project or verifying familiarity.",
                    confidence_level="Low",
                )
            )
            learning_areas.append(f"Build hands-on familiarity with {label}")

    total_items = max(1, len(existing_caps) + len(transferable_caps) + len(needs_verification))
    fit_pct = round(
        ((len(existing_caps) * 1.0 + len(transferable_caps) * 0.6) / total_items) * 100.0,
        1,
    )

    if adjacent_notes:
        ai_insight = (
            f"Candidate shows transferable conceptual foundations for {effective_role}. "
            f"Adjacent ecosystems detected ({'; '.join(adjacent_notes[:3])}) — avoid filtering purely on exact keywords."
        )
    elif existing_caps:
        ai_insight = (
            f"Resume demonstrates {len(existing_caps)} direct and {len(transferable_caps)} transferable "
            f"capability signals relevant to {effective_role}."
        )
    else:
        ai_insight = (
            f"Limited evidence was found for {effective_role}; review transferable projects or add concrete examples."
        )

    return RolePotentialMatch(
        target_role=effective_role,
        fit_indicator_pct=min(100.0, fit_pct),
        relevant_existing_capabilities=existing_caps,
        transferable_capabilities=transferable_caps,
        skills_requiring_verification=needs_verification,
        recommended_learning_areas=learning_areas[:8],
        ai_insight=ai_insight,
    )


def _rank_suggested_roles(
    context: SharedResumeContext,
    all_inferred: List[InferredCapability],
) -> List[Dict[str, Any]]:
    ranked: List[Dict[str, Any]] = []
    for role_name in TARGET_ROLES:
        match = _match_target_role(role_name, context, all_inferred)
        ranked.append(
            {
                "role": role_name,
                "fit_indicator_pct": match.fit_indicator_pct,
                "direct_count": len(match.relevant_existing_capabilities),
                "transferable_count": len(match.transferable_capabilities),
                "gap_count": len(match.skills_requiring_verification),
                "insight": match.ai_insight,
            }
        )
    ranked.sort(key=lambda r: r["fit_indicator_pct"], reverse=True)
    return ranked


def run_hidden_potential(
    parsed_resume: Optional[Dict[str, Any]],
    resume_text: str = "",
    target_role: Optional[str] = "Software Developer",
    job_description: str = "",
    embedder: Any = None,
    use_llm: bool = True,
    llm_callable: Optional[Callable[[str, str], str]] = None,
) -> HiddenPotentialReport:
    """Execute Module 2 (Hidden Potential Detector)."""
    context = build_shared_resume_context(parsed_resume, resume_text)
    warnings = list(context.warnings)
    graph = EvidenceRelationshipEngine()

    hidden, transferable = _discover_capabilities_deterministic(context, embedder=embedder)

    llm_used = False
    if use_llm and context.evidence_units:
        ai_engine = AIReasoningEngine(llm_callable=llm_callable)
        llm_used = _augment_with_llm(context, hidden, transferable, ai_engine)
        if not ai_engine.is_available():
            warnings.append("GROQ_API_KEY not configured — semantic & rule-based capability discovery used.")

    all_inferred = hidden + transferable
    for cap in all_inferred:
        graph.link(
            source_type="evidence_unit",
            source_id=cap.evidence_id or cap.evidence_section,
            relation="implies_capability",
            target_type=cap.capability_type,
            target_id=cap.capability,
            confidence=cap.confidence_level,
        )
        for role in cap.relevant_roles[:3]:
            graph.link(
                source_type=cap.capability_type,
                source_id=cap.capability,
                relation="relevant_to_role",
                target_type="target_role",
                target_id=role,
            )

    suggested_roles = _rank_suggested_roles(context, all_inferred)
    selected_role = target_role if target_role in TARGET_ROLES else (
        suggested_roles[0]["role"] if suggested_roles else "Software Developer"
    )
    role_match = _match_target_role(
        role_name=selected_role,
        context=context,
        all_inferred=all_inferred,
        job_description=job_description,
    )

    recommendations: List[str] = []
    if hidden:
        top_names = ", ".join(c.capability for c in hidden[:4])
        recommendations.append(
            f"Consider explicitly highlighting these demonstrated capabilities in your summary or skills: {top_names}."
        )
    if transferable:
        t_names = ", ".join(c.capability for c in transferable[:3])
        recommendations.append(
            f"Frame your transferable strengths ({t_names}) with concrete outcomes for cross-role applications."
        )
    recommendations.extend(role_match.recommended_learning_areas[:3])
    if not all_inferred:
        recommendations.append(
            "Add detailed project descriptions explaining what you built, how you built it, and what problem it solved."
        )

    return HiddenPotentialReport(
        target_role=selected_role,
        hidden_capabilities=hidden,
        transferable_skills=transferable,
        suggested_roles=suggested_roles,
        role_match=role_match,
        recommendations=recommendations,
        evidence_graph=graph.to_list()[:150],
        llm_used=llm_used,
        warnings=warnings,
    )
