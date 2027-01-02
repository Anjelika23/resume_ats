"""Unified Intelligence Report builder.

Combines outputs of all three modules into one structured report while keeping
every module's indicator strictly SEPARATE — never creating a misleading
universal candidate quality score.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.services.intelligence.schemas import (
    HiddenPotentialReport,
    ProjectAuthenticityReport,
    RealityCheckReport,
    UnifiedIntelligenceReport,
)


def build_unified_report(
    filename: Optional[str] = None,
    reality_check: Optional[Dict[str, Any]] = None,
    hidden_potential: Optional[Dict[str, Any]] = None,
    project_authenticity: Optional[List[Dict[str, Any]]] = None,
) -> UnifiedIntelligenceReport:
    rc_model = RealityCheckReport.model_validate(reality_check) if reality_check else None
    hp_model = HiddenPotentialReport.model_validate(hidden_potential) if hidden_potential else None
    pa_models = (
        [ProjectAuthenticityReport.model_validate(item) for item in project_authenticity]
        if project_authenticity
        else None
    )

    recommendations: List[str] = []
    limitations: List[str] = [
        "Individual module indicators measure distinct aspects of resume and repository evidence and are intentionally kept separate.",
        "Resume text analysis cannot conclusively measure real-world competence; missing evidence does not prove lack of a skill.",
    ]

    if rc_model:
        s = rc_model.summary
        unverified = s.mentioned_without_evidence + s.insufficient_information
        if unverified > 0:
            recommendations.append(
                f"Resume Reality Check: Add concrete project or experience evidence for {unverified} skill(s) currently lacking proof."
            )
        if s.partially_supported > 0:
            recommendations.append(
                f"Resume Reality Check: Expand descriptions for {s.partially_supported} partially supported skill(s) with specific tasks and truthful outcomes."
            )
        if not rc_model.llm_used:
            limitations.append("Resume Reality Check ran in deterministic mode without LLM enrichment.")

    if hp_model:
        recommendations.extend(hp_model.recommendations[:3])
        limitations.append(
            "Hidden Potential insights are inferred capabilities to verify — not confirmed mastery."
        )

    if pa_models:
        limitations.append(
            "GitHub repository analysis is read-only and does NOT establish ownership, individual authorship, or academic integrity."
        )
        for rep in pa_models:
            recommendations.extend(rep.recommendations[:2])

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_recs: List[str] = []
    for rec in recommendations:
        key = rec.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique_recs.append(rec.strip())

    return UnifiedIntelligenceReport(
        filename=filename,
        reality_check=rc_model,
        hidden_potential=hp_model,
        project_authenticity=pa_models,
        key_recommendations=unique_recs[:12],
        confidence_and_limitations=limitations,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
