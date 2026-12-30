"""Module 1: Resume Reality Check — evidence verification for claimed skills.

Evaluates whether claimed skills in a resume are supported by concrete
evidence (projects, work experience, internships, achievements, certifications,
and completed-task descriptions). Uses deterministic configurable scoring,
hybrid alias/fuzzy/semantic matching, and optional LLM enrichment with strict
JSON validation and anti-hallucination quote checks.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from backend.core.config import REALITY_CHECK_DEFAULT_WEIGHTS
from backend.services.intelligence.schemas import (
    EvidenceClassification,
    EvidenceUnit,
    RealityCheckReport,
    RealityCheckSummary,
    RealityCheckWeights,
    SharedResumeContext,
    SkillClaim,
    SkillEvidenceResult,
    SupportingEvidenceItem,
)
from backend.services.intelligence.shared_engine import (
    AIReasoningEngine,
    EvidenceRelationshipEngine,
    build_shared_resume_context,
    compute_semantic_similarity,
    skill_word_in_text,
)
from backend.utils.matching import SKILL_ALIASES, normalize_skill

_ACTION_VERBS = {
    "built", "developed", "implemented", "designed", "architected", "deployed",
    "created", "engineered", "automated", "optimized", "trained", "evaluated",
    "integrated", "migrated", "maintained", "configured", "tested", "reduced",
    "increased", "improved", "led", "delivered", "analyzed", "queried", "shipped",
    "refactored", "debugged", "launched", "authored", "orchestrated", "scaled",
}

_METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?%|\$\d+|\b\d+[kKmMbB]\+?|\b\d+\+?\s*"
    r"(?:users|requests|ms|seconds|minutes|hours|days|models|records|rows|queries|apis|endpoints|services|tests|clients|customers|transactions)\b",
    re.IGNORECASE,
)

# Section-type credibility weighting (applied to context depth, NOT inventing ability)
_SOURCE_STRENGTH: Dict[str, float] = {
    "work_experience": 1.0,
    "internship": 0.9,
    "personal_project": 0.85,
    "academic_project": 0.8,
    "achievement": 0.75,
    "certification": 0.55,
    "education": 0.45,
    "summary": 0.35,
}


def _skill_aliases_for(skill: str) -> List[str]:
    norm = normalize_skill(skill)
    aliases = {skill.strip().lower(), norm}
    for alias, canon in SKILL_ALIASES.items():
        if canon == norm or alias == norm:
            aliases.add(alias)
            aliases.add(canon)
    return [a for a in aliases if len(a) >= 1]


def _extract_relevant_excerpt(text: str, terms: List[str], max_len: int = 240) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_len:
        return clean
    lower = clean.lower()
    for term in terms:
        pos = lower.find(term.lower())
        if pos >= 0:
            start = max(0, pos - 70)
            end = min(len(clean), start + max_len)
            excerpt = clean[start:end].strip()
            if start > 0:
                excerpt = "..." + excerpt
            if end < len(clean):
                excerpt = excerpt + "..."
            return excerpt
    return clean[:max_len].strip() + "..."


def _match_claim_to_unit(
    claim: SkillClaim,
    unit: EvidenceUnit,
    embedder: Any = None,
    semantic_threshold: float = 0.58,
) -> Optional[SupportingEvidenceItem]:
    """Match a skill claim against a single resume evidence unit."""
    if unit.source_type == "skills":
        return None

    skill = claim.skill
    aliases = _skill_aliases_for(skill)
    hay = f"{unit.title} {unit.text} {' '.join(unit.technologies)}"

    # 1. Exact word-boundary match
    if skill_word_in_text(skill, hay):
        return SupportingEvidenceItem(
            evidence_id=unit.evidence_id,
            section=unit.section,
            source_title=unit.title,
            excerpt=_extract_relevant_excerpt(unit.text, [skill]),
            match_type="exact",
            similarity=1.0,
        )

    # 2. Alias match (e.g., sklearn <-> scikit-learn, postgres <-> postgresql)
    for alias in aliases:
        if alias != skill.lower() and skill_word_in_text(alias, hay):
            return SupportingEvidenceItem(
                evidence_id=unit.evidence_id,
                section=unit.section,
                source_title=unit.title,
                excerpt=_extract_relevant_excerpt(unit.text, [alias]),
                match_type="alias",
                similarity=0.95,
            )

    # 3. Fuzzy match against declared project technologies
    if unit.technologies:
        norm_skill = normalize_skill(skill)
        for tech in unit.technologies:
            score = fuzz.token_sort_ratio(norm_skill, normalize_skill(tech))
            if score >= 86:
                return SupportingEvidenceItem(
                    evidence_id=unit.evidence_id,
                    section=unit.section,
                    source_title=unit.title,
                    excerpt=_extract_relevant_excerpt(unit.text, [tech]),
                    match_type="fuzzy",
                    similarity=round(score / 100.0, 3),
                )

    # 4. Semantic similarity (reuses SentenceTransformer embedder if loaded)
    if len(unit.text) >= 25 and embedder is not None:
        sim = compute_semantic_similarity(skill, unit.text, embedder)
        if sim >= semantic_threshold:
            return SupportingEvidenceItem(
                evidence_id=unit.evidence_id,
                section=unit.section,
                source_title=unit.title,
                excerpt=_extract_relevant_excerpt(unit.text, [skill]),
                match_type="semantic",
                similarity=round(sim, 3),
            )

    return None


def _score_skill_evidence(
    claim: SkillClaim,
    matches: List[SupportingEvidenceItem],
    unit_map: Dict[str, EvidenceUnit],
    has_any_non_skills_context: bool,
    weights: Dict[str, float],
) -> Tuple[float, Dict[str, float], EvidenceClassification, str]:
    """Compute transparent, deterministic 0–100 evidence score & classification."""
    if not matches:
        empty_breakdown = {k: 0.0 for k in weights}
        if not has_any_non_skills_context:
            return 0.0, empty_breakdown, "Insufficient Information", "Low"
        return 0.0, empty_breakdown, "Mentioned Without Evidence", "High"

    # Factor 1: Evidence relevance (best match similarity, penalized slightly for weak summary-only matches)
    best_sim = max(m.similarity for m in matches)
    best_match_type = max(matches, key=lambda m: m.similarity).match_type
    relevance = best_sim * 100.0
    if all(unit_map.get(m.evidence_id) and unit_map[m.evidence_id].source_type == "summary" for m in matches):
        relevance *= 0.55

    # Factor 2: Task specificity (length/detail + measurable outcomes)
    best_text = max((unit_map[m.evidence_id].text for m in matches if m.evidence_id in unit_map), key=len, default="")
    word_count = len(best_text.split())
    has_metric = bool(_METRIC_RE.search(best_text))
    specificity = min(100.0, (min(word_count, 35) / 35.0) * 75.0 + (25.0 if has_metric else 0.0))

    # Factor 3: Practical application (action verbs + hands-on source types)
    practical_units = [
        unit_map[m.evidence_id]
        for m in matches
        if m.evidence_id in unit_map
        and unit_map[m.evidence_id].source_type in {
            "work_experience", "internship", "personal_project", "academic_project", "achievement"
        }
    ]
    if practical_units:
        words = set(re.findall(r"[a-z]+", best_text.lower()))
        verb_hits = len(words & _ACTION_VERBS)
        practical = min(100.0, 55.0 + min(verb_hits, 3) * 15.0)
    elif any(unit_map.get(m.evidence_id) and unit_map[m.evidence_id].source_type == "certification" for m in matches):
        practical = 40.0
    else:
        practical = 20.0

    # Factor 4: Context depth (strongest source type)
    context_depth = max(
        (_SOURCE_STRENGTH.get(unit_map[m.evidence_id].source_type, 0.3) * 100.0 for m in matches if m.evidence_id in unit_map),
        default=30.0,
    )

    # Factor 5: Cross-section consistency (appears in multiple sections or entries)
    distinct_sections = {m.section for m in matches}
    distinct_entries = {m.evidence_id for m in matches}
    if len(distinct_sections) >= 2:
        consistency = 100.0
    elif len(distinct_entries) >= 2:
        consistency = 75.0
    else:
        consistency = 45.0

    components = {
        "evidence_relevance": round(relevance, 1),
        "task_specificity": round(specificity, 1),
        "practical_application": round(practical, 1),
        "context_depth": round(context_depth, 1),
        "cross_section_consistency": round(consistency, 1),
    }

    total_score = sum(components[k] * weights.get(k, 0.2) for k in components)
    total_score = round(min(100.0, max(0.0, total_score)), 1)

    # Classification thresholds
    only_weak_sources = not practical_units
    if total_score >= 70.0 and practical_units and best_sim >= 0.75:
        classification: EvidenceClassification = "Strongly Supported"
    elif total_score >= 40.0 or (only_weak_sources and matches):
        classification = "Partially Supported"
    else:
        classification = "Insufficient Information"

    # Slightly penalize high claimed proficiency with weak/partial evidence in explanation (transparent)
    if best_match_type in ("exact", "alias") and len(practical_units) >= 1:
        confidence = "High"
    elif matches and best_sim >= 0.65:
        confidence = "Medium"
    else:
        confidence = "Low"

    return total_score, components, classification, confidence


def _build_explanation(
    claim: SkillClaim,
    classification: EvidenceClassification,
    matches: List[SupportingEvidenceItem],
    unit_map: Dict[str, EvidenceUnit],
) -> Tuple[str, str, List[str], List[str]]:
    """Build deterministic explanation, missing-evidence note, validation Qs, and truthful tips."""
    skill = claim.skill
    level_phrase = f" ({claim.claimed_level} level claimed)" if claim.claimed_level else ""

    if classification == "Strongly Supported":
        sections = sorted({m.section for m in matches})
        explanation = (
            f"'{skill}'{level_phrase} is directly supported by {len(matches)} evidence item(s) "
            f"across {', '.join(sections)}, showing practical context."
        )
        additional = "Adding truthful quantitative outcomes or repository links can further strengthen this claim."
        target_title = matches[0].source_title or "your most recent project"
        questions = [
            f"In '{target_title}', what specific problem did you solve using {skill}?",
            f"What key technical decision or trade-off did you make while working with {skill}?",
        ]
        suggestions = [
            f"Include a truthful measurable outcome from your {skill} work (e.g., latency, scale, or accuracy).",
            f"Link a public repository or portfolio sample where {skill} is implemented, if available.",
        ]
    elif classification == "Partially Supported":
        sections = sorted({m.section for m in matches})
        explanation = (
            f"'{skill}'{level_phrase} appears in {', '.join(sections)}, but the description lacks "
            "sufficient technical depth, specific tasks, or measurable contribution details."
        )
        additional = (
            f"Describe how you actually used {skill} (features built, tools combined, and your own contribution)."
        )
        questions = [
            f"You listed {skill}{level_phrase}. Can you walk through how you applied it in a real project or task?",
            f"Which specific part of that work was personally built or owned by you using {skill}?",
        ]
        suggestions = [
            f"Expand your bullet point to describe the exact task you completed with {skill}.",
            f"Clarify your individual contribution and the problem {skill} helped solve.",
            "Include truthful, verifiable outcomes where known (avoid inventing metrics).",
        ]
    elif classification == "Mentioned Without Evidence":
        explanation = (
            f"'{skill}'{level_phrase} is listed in {claim.source_section}, but no supporting project, "
            "internship, work experience, achievement, or certification references it. "
            "This does not prove you lack the skill — only that the resume does not yet demonstrate it."
        )
        additional = (
            f"Add at least one practical project, internship task, or experience bullet showing where you used {skill}."
        )
        questions = [
            f"You mentioned {skill}{level_phrase}, but no project describes it. Where have you practiced {skill}?",
            f"If asked to complete a small task in {skill} today, what approach or example would you reference?",
        ]
        suggestions = [
            f"Add a brief, truthful example of a project or task where you used {skill}.",
            f"Explain how {skill} was applied alongside your other technologies.",
            f"If you have not used {skill} yet, consider removing it or marking it clearly as currently learning.",
        ]
    else:
        explanation = (
            f"There is insufficient context in the resume to evaluate evidence for '{skill}'{level_phrase}. "
            "Ensure project and experience sections contain descriptive text."
        )
        additional = f"Provide structured experience or project descriptions demonstrating {skill}."
        questions = [
            f"Could you describe a project or coursework experience where you applied {skill}?",
        ]
        suggestions = [
            "Add a dedicated Projects or Experience section with concise task descriptions.",
            f"Specify how {skill} was used in practice rather than listing it only as a keyword.",
        ]

    return explanation, additional, questions, suggestions


class _LLMSkillEnrichmentItem(BaseModel):
    skill: str
    validation_questions: List[str] = Field(default_factory=list)
    improvement_suggestions: List[str] = Field(default_factory=list)


class _LLMSkillEnrichmentPayload(BaseModel):
    items: List[_LLMSkillEnrichmentItem] = Field(default_factory=list)


def _enrich_with_llm(
    results: List[SkillEvidenceResult],
    context: SharedResumeContext,
    ai_engine: AIReasoningEngine,
) -> bool:
    """Optionally enhance validation questions & truthful suggestions via Groq."""
    if not ai_engine.is_available() or not results:
        return False

    focus = results[:12]
    brief = [
        {
            "skill": r.skill,
            "claimed_level": r.claimed_level,
            "classification": r.classification,
            "evidence_titles": [e.source_title for e in r.supporting_evidence[:2]],
        }
        for r in focus
    ]
    system_prompt = (
        "You are a resume evidence reviewer. Generate targeted interview validation questions "
        "and truthful improvement suggestions. NEVER invent achievements, experience, metrics, "
        "or tools not present in the resume. Return ONLY valid JSON."
    )
    user_prompt = (
        "Based strictly on the skill evidence classifications below, return JSON matching:\n"
        '{"items": [{"skill": "...", "validation_questions": ["..."], "improvement_suggestions": ["..."]}]}\n\n'
        f"Projects on resume: {[p.get('title', '') for p in context.projects[:6]]}\n"
        f"Skills to review:\n{json.dumps(brief, ensure_ascii=False)}"
    )
    payload, _err = ai_engine.query_json(system_prompt, user_prompt, _LLMSkillEnrichmentPayload)
    if not payload or not isinstance(payload, _LLMSkillEnrichmentPayload):
        return False

    lookup = {normalize_skill(item.skill): item for item in payload.items}
    updated = False
    for r in results:
        enriched = lookup.get(normalize_skill(r.skill))
        if not enriched:
            continue
        if enriched.validation_questions:
            r.validation_questions = [q.strip() for q in enriched.validation_questions[:3] if q.strip()]
            updated = True
        if enriched.improvement_suggestions:
            r.improvement_suggestions = [s.strip() for s in enriched.improvement_suggestions[:4] if s.strip()]
            updated = True
    return updated


def run_reality_check(
    parsed_resume: Optional[Dict[str, Any]],
    resume_text: str = "",
    embedder: Any = None,
    weights: Optional[RealityCheckWeights] = None,
    use_llm: bool = True,
    llm_callable: Optional[Callable[[str, str], str]] = None,
) -> RealityCheckReport:
    """Execute Module 1 (Resume Reality Check) against a parsed resume."""
    context = build_shared_resume_context(parsed_resume, resume_text)
    weight_cfg = weights or RealityCheckWeights(**REALITY_CHECK_DEFAULT_WEIGHTS)
    norm_weights = weight_cfg.normalized()
    unit_map = {u.evidence_id: u for u in context.evidence_units}
    has_any_context = any(u.source_type != "skills" for u in context.evidence_units)

    graph = EvidenceRelationshipEngine()
    skill_results: List[SkillEvidenceResult] = []
    warnings = list(context.warnings)

    for claim in context.skill_claims:
        matches: List[SupportingEvidenceItem] = []
        for unit in context.evidence_units:
            hit = _match_claim_to_unit(claim, unit, embedder=embedder)
            if hit is not None:
                matches.append(hit)
                graph.link(
                    source_type="skill_claim",
                    source_id=claim.skill,
                    relation=f"{hit.match_type}_evidence_in",
                    target_type=unit.source_type,
                    target_id=f"{unit.section}: {unit.title}",
                    confidence=f"{hit.similarity:.2f}",
                )

        # Keep top 5 strongest matches
        matches.sort(key=lambda m: (m.similarity, _SOURCE_STRENGTH.get(unit_map[m.evidence_id].source_type, 0.3)), reverse=True)
        top_matches = matches[:5]

        score, breakdown, classification, confidence = _score_skill_evidence(
            claim=claim,
            matches=top_matches,
            unit_map=unit_map,
            has_any_non_skills_context=has_any_context,
            weights=norm_weights,
        )
        explanation, additional, questions, suggestions = _build_explanation(
            claim=claim,
            classification=classification,
            matches=top_matches,
            unit_map=unit_map,
        )

        skill_results.append(
            SkillEvidenceResult(
                skill=claim.skill,
                category=claim.category,
                claimed_level=claim.claimed_level,
                resume_claim=claim.claim_text,
                source_section=claim.source_section,
                classification=classification,
                evidence_score=score,
                score_breakdown=breakdown,
                confidence_level=confidence,  # type: ignore[arg-type]
                supporting_evidence=top_matches,
                explanation=explanation,
                additional_evidence_needed=additional,
                validation_questions=questions,
                improvement_suggestions=suggestions,
            )
        )

    llm_used = False
    if use_llm and skill_results:
        ai_engine = AIReasoningEngine(llm_callable=llm_callable)
        llm_used = _enrich_with_llm(skill_results, context, ai_engine)
        if not ai_engine.is_available():
            warnings.append("GROQ_API_KEY not configured — deterministic evidence verification & suggestions used.")

    # Aggregate summary metrics
    total = len(skill_results)
    strongly = sum(1 for r in skill_results if r.classification == "Strongly Supported")
    partially = sum(1 for r in skill_results if r.classification == "Partially Supported")
    unverified = sum(1 for r in skill_results if r.classification == "Mentioned Without Evidence")
    insufficient = sum(1 for r in skill_results if r.classification == "Insufficient Information")

    coverage_pct = round(((strongly + partially) / total) * 100.0, 1) if total > 0 else 0.0
    overall_score = round(sum(r.evidence_score for r in skill_results) / total, 1) if total > 0 else 0.0

    # Category breakdown
    category_breakdown: Dict[str, Dict[str, Any]] = {}
    for r in skill_results:
        bucket = category_breakdown.setdefault(
            r.category,
            {"total": 0, "strongly_supported": 0, "partially_supported": 0, "unverified": 0, "avg_score": 0.0, "_sum": 0.0},
        )
        bucket["total"] += 1
        bucket["_sum"] += r.evidence_score
        if r.classification == "Strongly Supported":
            bucket["strongly_supported"] += 1
        elif r.classification == "Partially Supported":
            bucket["partially_supported"] += 1
        else:
            bucket["unverified"] += 1
    for bucket in category_breakdown.values():
        bucket["avg_score"] = round(bucket.pop("_sum") / max(1, bucket["total"]), 1)

    if total == 0:
        warnings.append("No skill claims were detected in this resume.")

    summary = RealityCheckSummary(
        total_skills=total,
        strongly_supported=strongly,
        partially_supported=partially,
        mentioned_without_evidence=unverified,
        insufficient_information=insufficient,
        evidence_coverage_pct=coverage_pct,
        overall_evidence_score=overall_score,
        category_breakdown=category_breakdown,
    )

    sections_overview = {
        "work_experience": len(context.experience),
        "internships": len(context.internships),
        "projects": len(context.projects),
        "education": len(context.education),
        "achievements": len(context.achievements),
        "certifications": len(context.certifications),
        "evidence_units": len(context.evidence_units),
    }

    return RealityCheckReport(
        summary=summary,
        weights_used={k: round(v * 100.0, 1) for k, v in norm_weights.items()},
        skills=sorted(skill_results, key=lambda r: (r.evidence_score, r.skill.lower()), reverse=True),
        extracted_sections_overview=sections_overview,
        evidence_graph=graph.to_list()[:150],
        llm_used=llm_used,
        warnings=warnings,
    )
