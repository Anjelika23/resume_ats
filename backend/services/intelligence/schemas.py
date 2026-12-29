"""Pydantic schemas for the AI Resume Intelligence Layer."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ── Shared resume evidence models ──

class EvidenceUnit(BaseModel):
    evidence_id: str
    section: str
    title: str = ""
    text: str
    source_type: Literal[
        "work_experience",
        "internship",
        "academic_project",
        "personal_project",
        "achievement",
        "certification",
        "education",
        "summary",
        "skills",
    ]
    technologies: List[str] = Field(default_factory=list)


class SkillClaim(BaseModel):
    skill: str
    category: str = "technical_skill"
    claimed_level: Optional[str] = None
    source_section: str = "Skills"
    claim_text: str = ""


class SharedResumeContext(BaseModel):
    resume_hash: str
    raw_text: str = ""
    skills: List[str] = Field(default_factory=list)
    skill_claims: List[SkillClaim] = Field(default_factory=list)
    experience: List[Dict[str, Any]] = Field(default_factory=list)
    internships: List[Dict[str, Any]] = Field(default_factory=list)
    projects: List[Dict[str, Any]] = Field(default_factory=list)
    education: List[Dict[str, Any]] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    evidence_units: List[EvidenceUnit] = Field(default_factory=list)
    github_url: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


# ── Module 1: Resume Reality Check ──

EvidenceClassification = Literal[
    "Strongly Supported",
    "Partially Supported",
    "Mentioned Without Evidence",
    "Insufficient Information",
]


class RealityCheckWeights(BaseModel):
    evidence_relevance: float = Field(default=25.0, ge=0.0, le=100.0)
    task_specificity: float = Field(default=20.0, ge=0.0, le=100.0)
    practical_application: float = Field(default=25.0, ge=0.0, le=100.0)
    context_depth: float = Field(default=15.0, ge=0.0, le=100.0)
    cross_section_consistency: float = Field(default=15.0, ge=0.0, le=100.0)

    def normalized(self) -> Dict[str, float]:
        raw = self.model_dump()
        total = sum(raw.values())
        if total <= 0:
            return {
                "evidence_relevance": 0.25,
                "task_specificity": 0.20,
                "practical_application": 0.25,
                "context_depth": 0.15,
                "cross_section_consistency": 0.15,
            }
        return {k: v / total for k, v in raw.items()}


class SupportingEvidenceItem(BaseModel):
    evidence_id: str
    section: str
    source_title: str = ""
    excerpt: str
    match_type: Literal["exact", "alias", "fuzzy", "semantic", "llm"]
    similarity: float = Field(ge=0.0, le=1.0)


class SkillEvidenceResult(BaseModel):
    skill: str
    category: str
    claimed_level: Optional[str] = None
    resume_claim: str
    source_section: str
    classification: EvidenceClassification
    evidence_score: float = Field(ge=0.0, le=100.0)
    score_breakdown: Dict[str, float] = Field(default_factory=dict)
    confidence_level: Literal["High", "Medium", "Low"]
    supporting_evidence: List[SupportingEvidenceItem] = Field(default_factory=list)
    explanation: str
    additional_evidence_needed: str
    validation_questions: List[str] = Field(default_factory=list)
    improvement_suggestions: List[str] = Field(default_factory=list)


class RealityCheckSummary(BaseModel):
    total_skills: int = 0
    strongly_supported: int = 0
    partially_supported: int = 0
    mentioned_without_evidence: int = 0
    insufficient_information: int = 0
    evidence_coverage_pct: float = 0.0
    overall_evidence_score: float = 0.0
    category_breakdown: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class RealityCheckReport(BaseModel):
    module: Literal["reality_check"] = "reality_check"
    disclaimer: str = (
        "This Skill Evidence Score reflects how thoroughly claims are backed by evidence "
        "in the submitted resume text. It is NOT a scientifically validated measurement of "
        "actual competence, nor does missing evidence prove a candidate lacks a skill."
    )
    summary: RealityCheckSummary
    weights_used: Dict[str, float]
    skills: List[SkillEvidenceResult] = Field(default_factory=list)
    extracted_sections_overview: Dict[str, int] = Field(default_factory=dict)
    evidence_graph: List[Dict[str, Any]] = Field(default_factory=list)
    llm_used: bool = False
    warnings: List[str] = Field(default_factory=list)


# ── Module 2: Hidden Potential Detector ──

class InferredCapability(BaseModel):
    capability: str
    capability_type: Literal["technical_capability", "transferable_skill", "adjacent_concept"]
    label: str = "Inferred capability (not explicitly confirmed)"
    original_evidence: str
    evidence_section: str
    evidence_id: Optional[str] = None
    reasoning: str
    confidence_level: Literal["High", "Medium", "Low"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    relevant_roles: List[str] = Field(default_factory=list)
    missing_evidence: str = ""
    recommendations: List[str] = Field(default_factory=list)


class RoleCapabilityMatch(BaseModel):
    capability: str
    status: Literal[
        "Strong evidence",
        "Related experience",
        "Transferable concept",
        "Requires verification",
        "Learning gap",
    ]
    evidence: str = ""
    note: str = ""
    confidence_level: Literal["High", "Medium", "Low"] = "Medium"


class RolePotentialMatch(BaseModel):
    target_role: str
    fit_indicator_pct: float = Field(ge=0.0, le=100.0)
    relevant_existing_capabilities: List[RoleCapabilityMatch] = Field(default_factory=list)
    transferable_capabilities: List[RoleCapabilityMatch] = Field(default_factory=list)
    skills_requiring_verification: List[RoleCapabilityMatch] = Field(default_factory=list)
    recommended_learning_areas: List[str] = Field(default_factory=list)
    ai_insight: str = ""


class HiddenPotentialReport(BaseModel):
    module: Literal["hidden_potential"] = "hidden_potential"
    disclaimer: str = (
        "All items below are inferred capabilities derived from resume context and "
        "should be treated as signals to explore — not confirmed mastery."
    )
    target_role: Optional[str] = None
    hidden_capabilities: List[InferredCapability] = Field(default_factory=list)
    transferable_skills: List[InferredCapability] = Field(default_factory=list)
    suggested_roles: List[Dict[str, Any]] = Field(default_factory=list)
    role_match: Optional[RolePotentialMatch] = None
    recommendations: List[str] = Field(default_factory=list)
    evidence_graph: List[Dict[str, Any]] = Field(default_factory=list)
    llm_used: bool = False
    warnings: List[str] = Field(default_factory=list)


# ── Module 3: Project Authenticity Analyzer ──

TechVerificationStatus = Literal[
    "Supported by repository evidence",
    "Partially supported",
    "Claimed but not found",
    "Unable to verify",
]


class RepoOverview(BaseModel):
    full_name: str
    name: str
    owner: str
    html_url: str
    description: str = ""
    is_private: bool = False
    is_fork: bool = False
    is_archived: bool = False
    is_empty: bool = False
    default_branch: str = "main"
    primary_language: Optional[str] = None
    languages: Dict[str, int] = Field(default_factory=dict)
    stars: int = 0
    forks: int = 0
    open_issues: int = 0
    size_kb: int = 0
    topics: List[str] = Field(default_factory=list)
    license_name: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    pushed_at: Optional[str] = None
    has_missing_metadata: bool = False


class StructureAnalysis(BaseModel):
    total_files: int = 0
    total_directories: int = 0
    source_files: int = 0
    test_files: int = 0
    doc_files: int = 0
    config_files: int = 0
    dependency_files: List[str] = Field(default_factory=list)
    build_files: List[str] = Field(default_factory=list)
    generated_or_vendored_files: int = 0
    top_level_entries: List[str] = Field(default_factory=list)
    extension_distribution: Dict[str, int] = Field(default_factory=dict)
    has_tests: bool = False
    has_ci_config: bool = False
    has_container_config: bool = False
    maintainability_indicator: Literal["Strong", "Moderate", "Limited", "Insufficient data"] = "Insufficient data"
    notes: List[str] = Field(default_factory=list)


class TechVerificationItem(BaseModel):
    technology: str
    category: str = "general"
    status: TechVerificationStatus
    dependency_found: bool = False
    implementation_evidence_found: bool = False
    file_references: List[str] = Field(default_factory=list)
    explanation: str = ""


class CodeQualityIndicators(BaseModel):
    quality_indicator_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    files_sampled: int = 0
    modularity: str = "Insufficient data"
    readability: str = "Insufficient data"
    naming_conventions: str = "Insufficient data"
    documentation_comments: str = "Insufficient data"
    error_handling: str = "Insufficient data"
    testing_practices: str = "Insufficient data"
    dependency_management: str = "Insufficient data"
    maintainability: str = "Insufficient data"
    findings: List[str] = Field(default_factory=list)
    static_only_note: str = (
        "Static indicator analysis only — untrusted repository code is never executed."
    )


class DocumentationAnalysis(BaseModel):
    readme_present: bool = False
    readme_length: int = 0
    documentation_score: float = Field(default=0.0, ge=0.0, le=100.0)
    quality_label: Literal["Strong", "Good", "Partial", "Missing"] = "Missing"
    sections_present: Dict[str, bool] = Field(default_factory=dict)
    missing_sections: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


class ClaimConsistencyItem(BaseModel):
    claim: str
    status: TechVerificationStatus
    evidence_summary: str
    file_references: List[str] = Field(default_factory=list)


class ConsistencyReport(BaseModel):
    overall_status: Literal[
        "Consistent with repository evidence",
        "Partially consistent",
        "Significant discrepancies",
        "Unable to verify",
    ]
    consistency_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    claims_checked: List[ClaimConsistencyItem] = Field(default_factory=list)
    discrepancies: List[str] = Field(default_factory=list)
    summary: str = ""
    caveat: str = (
        "Presence of a dependency or file does not prove feature completion, "
        "individual authorship, ownership, or academic integrity."
    )


class ProjectAuthenticityReport(BaseModel):
    module: Literal["project_authenticity"] = "project_authenticity"
    disclaimer: str = (
        "Repository analysis is read-only and evidence-based. It does NOT conclusively "
        "establish project ownership, individual authorship, or academic integrity."
    )
    project_title: str = ""
    resume_claim: str = ""
    repository_overview: RepoOverview
    structure_analysis: StructureAnalysis
    detected_technologies: Dict[str, List[str]] = Field(default_factory=dict)
    tech_stack_verification: List[TechVerificationItem] = Field(default_factory=list)
    code_quality: CodeQualityIndicators
    documentation_analysis: DocumentationAnalysis
    consistency_report: ConsistencyReport
    missing_evidence: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    evidence_graph: List[Dict[str, Any]] = Field(default_factory=list)
    llm_used: bool = False
    warnings: List[str] = Field(default_factory=list)


# ── Unified Intelligence Report ──

class UnifiedIntelligenceReport(BaseModel):
    module: Literal["unified_report"] = "unified_report"
    notice: str = (
        "Each module reports its own separate, evidence-based indicator. "
        "Scores are intentionally NOT merged into a single universal candidate quality score."
    )
    filename: Optional[str] = None
    reality_check: Optional[RealityCheckReport] = None
    hidden_potential: Optional[HiddenPotentialReport] = None
    project_authenticity: Optional[List[ProjectAuthenticityReport]] = None
    key_recommendations: List[str] = Field(default_factory=list)
    confidence_and_limitations: List[str] = Field(default_factory=list)
    generated_at: str


# ── Request models ──

class IntelligenceJSONRequest(BaseModel):
    parsed_resume: Dict[str, Any] = Field(default_factory=dict)
    resume_text: str = ""
    filename: str = "resume"
    analysis_id: Optional[str] = None
    weights: Optional[RealityCheckWeights] = None
    use_llm: bool = True
    run_async: bool = False

    @field_validator("resume_text")
    @classmethod
    def _cap_text(cls, v: str) -> str:
        return v[:60000]


class HiddenPotentialRequest(BaseModel):
    parsed_resume: Dict[str, Any] = Field(default_factory=dict)
    resume_text: str = ""
    filename: str = "resume"
    analysis_id: Optional[str] = None
    target_role: Optional[str] = "Software Developer"
    job_description: str = ""
    use_llm: bool = True
    run_async: bool = False


class GitHubCallbackRequest(BaseModel):
    code: str = Field(min_length=4, max_length=512)
    state: str = Field(min_length=8, max_length=1024)


class ProjectAnalysisRequest(BaseModel):
    repo_full_name: Optional[str] = None
    repo_url: Optional[str] = None
    project_title: str = ""
    resume_claim: str = ""
    claimed_technologies: List[str] = Field(default_factory=list)
    parsed_resume: Dict[str, Any] = Field(default_factory=dict)
    analysis_id: Optional[str] = None
    allow_private: bool = False
    use_llm: bool = True
    run_async: bool = False


class UnifiedReportRequest(BaseModel):
    filename: Optional[str] = None
    reality_check: Optional[Dict[str, Any]] = None
    hidden_potential: Optional[Dict[str, Any]] = None
    project_authenticity: Optional[List[Dict[str, Any]]] = None


class IntelligencePDFRequest(BaseModel):
    report_type: Literal["unified", "reality_check", "hidden_potential", "project_authenticity"] = "unified"
    payload: Dict[str, Any]
