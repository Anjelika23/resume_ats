"""Shared AI Intelligence Engine used by all three intelligence modules.

Reuses existing project components:
- ``backend.services.groq_parser`` for Groq LLM client & JSON extraction
- ``backend.utils.matching`` for skill alias normalization & fuzzy matching
- ``request.app.state.embedder`` (SentenceTransformer) for semantic similarity
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel, ValidationError
from rapidfuzz import fuzz

from backend.services.intelligence.schemas import (
    EvidenceUnit,
    SharedResumeContext,
    SkillClaim,
)
from backend.utils.matching import normalize_skill

logger = logging.getLogger("ats_resume_scorer")

TModel = TypeVar("TModel", bound=BaseModel)


# ── Skill categorization dictionary (deterministic, fast, zero extra deps) ──

_CATEGORY_SETS: Dict[str, set[str]] = {
    "programming_language": {
        "python", "java", "javascript", "typescript", "c", "c++", "c#", "go",
        "golang", "rust", "ruby", "php", "kotlin", "swift", "scala", "r",
        "sql", "bash", "shell", "powershell", "html", "css", "dart", "matlab",
    },
    "framework": {
        "react", "next.js", "vue", "angular", "svelte", "django", "flask",
        "fastapi", "spring", "spring boot", "express", "node.js", "nest.js",
        "laravel", "rails", "ruby on rails", ".net", "asp.net", "streamlit",
        "bootstrap", "tailwind", "flutter", "react native", "graphql",
    },
    "library": {
        "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras",
        "xgboost", "lightgbm", "spacy", "nltk", "opencv", "matplotlib",
        "seaborn", "plotly", "scipy", "sqlalchemy", "pydantic", "httpx",
        "requests", "beautifulsoup", "langchain", "hugging face", "transformers",
        "redux", "axios", "jest", "pytest", "junit",
    },
    "tool": {
        "git", "github", "gitlab", "docker", "kubernetes", "terraform",
        "ansible", "jenkins", "github actions", "gitlab ci", "ci/cd", "aws",
        "gcp", "azure", "linux", "nginx", "redis", "postgresql", "mysql",
        "mongodb", "sqlite", "firebase", "supabase", "postman", "jira",
        "figma", "tableau", "power bi", "excel", "vs code", "webpack", "vite",
        "kafka", "rabbitmq", "elasticsearch", "prometheus", "grafana", "vercel",
    },
    "soft_skill": {
        "communication", "leadership", "teamwork", "collaboration",
        "problem solving", "problem-solving", "critical thinking",
        "time management", "adaptability", "creativity", "presentation",
        "project management", "mentoring", "agile", "scrum", "analytical",
        "attention to detail", "stakeholder management", "negotiation",
    },
}

_PROFICIENCY_RE = re.compile(
    r"^(?P<skill>.+?)\s*(?:[-–—:(]\s*)?(?P<level>expert|advanced|proficient|intermediate|beginner|basic|familiar)\)?$",
    re.IGNORECASE,
)

_GITHUB_URL_RE = re.compile(
    r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)",
    re.IGNORECASE,
)


def categorize_skill(skill: str) -> str:
    norm = normalize_skill(skill)
    for category, members in _CATEGORY_SETS.items():
        if norm in members or skill.strip().lower() in members:
            return category
    return "technical_skill"


def parse_skill_and_level(raw_skill: str) -> Tuple[str, Optional[str]]:
    """Parse entries like 'Python – Advanced' into ('Python', 'Advanced')."""
    text = (raw_skill or "").strip()
    match = _PROFICIENCY_RE.match(text)
    if match and len(match.group("skill").strip()) >= 1:
        skill = match.group("skill").strip(" -–—:(")
        level = match.group("level").capitalize()
        return skill, level
    return text, None


def _hash_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()[:16]


def _extract_achievements_from_text(raw_text: str) -> List[str]:
    if not raw_text:
        return []
    achievements: List[str] = []
    capture = False
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower().rstrip(":")
        if lower in {
            "achievements", "honors", "awards", "accomplishments",
            "honors & awards", "achievements & awards", "key achievements",
        }:
            capture = True
            continue
        if capture and len(stripped) < 40 and stripped.isupper():
            break
        if capture:
            clean = stripped.lstrip("•-*◦ ").strip()
            if len(clean) >= 8:
                achievements.append(clean)
    return achievements[:20]


def _is_internship(exp: Dict[str, Any]) -> bool:
    title = str(exp.get("job_title", "")).lower()
    desc = str(exp.get("description", "")).lower()
    return "intern" in title or "trainee" in title or "apprentice" in title or "internship" in desc[:80]


def _is_academic_project(proj: Dict[str, Any]) -> bool:
    blob = f"{proj.get('title', '')} {proj.get('description', '')}".lower()
    return any(
        kw in blob
        for kw in (
            "college", "university", "academic", "coursework", "capstone",
            "final year", "semester", "thesis", "campus", "student", "faculty",
        )
    )


def build_shared_resume_context(
    parsed_resume: Optional[Dict[str, Any]],
    resume_text: str = "",
) -> SharedResumeContext:
    """Normalize existing parsed resume data into a unified structure for all 3 modules."""
    data = parsed_resume if isinstance(parsed_resume, dict) else {}
    warnings: List[str] = []

    raw_skills = [str(s).strip() for s in (data.get("skills") or []) if str(s).strip()]
    experience_all = [e for e in (data.get("experience") or []) if isinstance(e, dict)]
    projects_all = [p for p in (data.get("projects") or []) if isinstance(p, dict)]
    education_all = [ed for ed in (data.get("education") or []) if isinstance(ed, dict)]
    certifications = [str(c).strip() for c in (data.get("certifications") or []) if str(c).strip()]
    achievements = [str(a).strip() for a in (data.get("achievements") or []) if str(a).strip()]
    if not achievements and resume_text:
        achievements = _extract_achievements_from_text(resume_text)

    summary_text = str(data.get("professional_summary") or "").strip()

    internships = [e for e in experience_all if _is_internship(e)]
    work_exp = [e for e in experience_all if not _is_internship(e)]

    evidence_units: List[EvidenceUnit] = []
    idx = 0

    def _add_unit(section: str, title: str, text: str, source_type: str, techs: Optional[List[str]] = None) -> None:
        nonlocal idx
        clean = (text or "").strip()
        if not clean:
            return
        idx += 1
        evidence_units.append(
            EvidenceUnit(
                evidence_id=f"ev_{idx}",
                section=section,
                title=title.strip(),
                text=clean,
                source_type=source_type,  # type: ignore[arg-type]
                technologies=[str(t).strip() for t in (techs or []) if str(t).strip()],
            )
        )

    for exp in work_exp:
        title = f"{exp.get('job_title', 'Role')} at {exp.get('company', 'Company')}".strip()
        desc = str(exp.get("description", "")).strip()
        _add_unit("Work Experience", title, f"{title}. {desc}", "work_experience")

    for intern in internships:
        title = f"{intern.get('job_title', 'Intern')} at {intern.get('company', 'Company')}".strip()
        desc = str(intern.get("description", "")).strip()
        _add_unit("Internships", title, f"{title}. {desc}", "internship")

    for proj in projects_all:
        p_title = str(proj.get("title") or "Untitled Project").strip()
        p_desc = str(proj.get("description") or "").strip()
        p_techs = [str(t).strip() for t in (proj.get("technologies") or []) if str(t).strip()]
        is_acad = _is_academic_project(proj)
        section = "Academic Projects" if is_acad else "Personal Projects"
        src_type = "academic_project" if is_acad else "personal_project"
        full_text = f"{p_title}: {p_desc}"
        if p_techs:
            full_text += f" [Technologies: {', '.join(p_techs)}]"
        _add_unit(section, p_title, full_text, src_type, p_techs)

    for cert in certifications:
        _add_unit("Certifications", cert[:60], cert, "certification")

    for ach in achievements:
        _add_unit("Achievements", ach[:60], ach, "achievement")

    for edu in education_all:
        deg = str(edu.get("degree") or "").strip()
        inst = str(edu.get("institution") or "").strip()
        year = str(edu.get("year") or "").strip()
        text = " — ".join(p for p in (deg, inst, year) if p)
        _add_unit("Education", deg or inst or "Education", text, "education")

    if summary_text:
        _add_unit("Professional Summary", "Summary", summary_text, "summary")

    if not evidence_units and resume_text.strip():
        warnings.append("Resume has incomplete structured sections; falling back to raw text lines.")
        for line in resume_text.splitlines():
            clean = line.strip()
            if len(clean) >= 20:
                _add_unit("Resume Text", "Raw Statement", clean, "summary")

    if not projects_all:
        warnings.append("No dedicated projects found in this resume.")
    if not experience_all:
        warnings.append("No work experience or internships found in this resume.")
    if not raw_skills and not projects_all and not experience_all:
        warnings.append("Resume contains incomplete information for deep intelligence analysis.")

    seen_skills: set[str] = set()
    skill_claims: List[SkillClaim] = []
    clean_skills: List[str] = []

    def _add_claim(raw: str, section: str, claim_text: str, category_override: Optional[str] = None) -> None:
        skill_name, level = parse_skill_and_level(raw)
        if not skill_name:
            return
        key = normalize_skill(skill_name)
        if key in seen_skills:
            return
        seen_skills.add(key)
        clean_skills.append(skill_name)
        skill_claims.append(
            SkillClaim(
                skill=skill_name,
                category=category_override or categorize_skill(skill_name),
                claimed_level=level,
                source_section=section,
                claim_text=claim_text or raw,
            )
        )

    for s in raw_skills:
        _add_claim(s, "Skills", s)

    for proj in projects_all:
        p_title = str(proj.get("title") or "Project").strip()
        for t in proj.get("technologies") or []:
            _add_claim(str(t), "Projects", f"Listed in project '{p_title}': {t}")

    github_url = data.get("github")
    if not github_url and resume_text:
        m = _GITHUB_URL_RE.search(resume_text)
        if m:
            github_url = m.group(0)

    hash_source = resume_text or repr(data)
    return SharedResumeContext(
        resume_hash=_hash_text(hash_source),
        raw_text=resume_text or "",
        skills=clean_skills,
        skill_claims=skill_claims,
        experience=work_exp,
        internships=internships,
        projects=projects_all,
        education=education_all,
        achievements=achievements,
        certifications=certifications,
        evidence_units=evidence_units,
        github_url=str(github_url) if github_url else None,
        warnings=warnings,
    )


# ── Semantic similarity (reuses SentenceTransformer embedder with safe fallback) ──

def _cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    try:
        import numpy as np

        a = np.asarray(vec_a, dtype=float)
        b = np.asarray(vec_b, dtype=float)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 0.0
        return float(max(0.0, min(1.0, float(np.dot(a, b)) / denom)))
    except Exception:
        return 0.0


def _token_overlap_similarity(a: str, b: str) -> float:
    tokens_a = {t for t in re.findall(r"[a-z0-9+#.]+", a.lower()) if len(t) >= 2}
    tokens_b = {t for t in re.findall(r"[a-z0-9+#.]+", b.lower()) if len(t) >= 2}
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    if inter == 0:
        return float(fuzz.partial_ratio(a.lower(), b.lower())) / 200.0
    return float(min(1.0, inter / max(1, min(len(tokens_a), len(tokens_b)))))


def compute_semantic_similarity(text_a: str, text_b: str, embedder: Any = None) -> float:
    """Compute similarity in [0, 1], reusing SentenceTransformer if available."""
    if not text_a or not text_b:
        return 0.0
    if embedder is not None:
        try:
            vec_a = embedder.encode(text_a[:1500], convert_to_tensor=False)
            vec_b = embedder.encode(text_b[:1500], convert_to_tensor=False)
            return _cosine_similarity(vec_a, vec_b)
        except Exception as exc:
            logger.warning("Embedder similarity failed, using lexical fallback: %s", exc)
    return _token_overlap_similarity(text_a, text_b)


def skill_word_in_text(skill: str, text: str) -> bool:
    """Word-boundary aware skill match so 'R' or 'C' doesn't match inside words."""
    needle = skill.strip().lower()
    hay = (text or "").lower()
    if not needle or not hay:
        return False
    escaped = re.escape(needle)
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return bool(re.search(pattern, hay))


# ── Evidence Relationship Engine ──

class EvidenceRelationshipEngine:
    """Builds traceable graph edges connecting claims, sections, skills, projects, and roles."""

    def __init__(self) -> None:
        self._edges: List[Dict[str, Any]] = []

    def link(
        self,
        source_type: str,
        source_id: str,
        relation: str,
        target_type: str,
        target_id: str,
        confidence: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        edge: Dict[str, Any] = {
            "source_type": source_type,
            "source": source_id,
            "relation": relation,
            "target_type": target_type,
            "target": target_id,
        }
        if confidence:
            edge["confidence"] = confidence
        if metadata:
            edge["metadata"] = metadata
        self._edges.append(edge)

    def to_list(self) -> List[Dict[str, Any]]:
        return list(self._edges)


# ── AI Reasoning Engine (reuses existing Groq client with strict JSON validation) ──

class AIReasoningEngine:
    """Wraps existing ``groq_parser`` LLM client with Pydantic validation & hallucination guards."""

    def __init__(self, llm_callable: Optional[Callable[[str, str], str]] = None):
        self._llm_callable = llm_callable

    def is_available(self) -> bool:
        if self._llm_callable is not None:
            return True
        try:
            from backend.core.config import GROQ_API_KEY

            return bool(GROQ_API_KEY)
        except Exception:
            return False

    def _invoke(self, system_prompt: str, user_prompt: str) -> str:
        if self._llm_callable is not None:
            return self._llm_callable(system_prompt, user_prompt)
        from backend.services.groq_parser import _call_groq, _get_client

        client = _get_client()
        return _call_groq(client, system_prompt, user_prompt)

    def query_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Optional[Type[TModel]] = None,
        max_retries: int = 1,
    ) -> Tuple[Optional[Any], Optional[str]]:
        """Call LLM expecting JSON, parse & validate against Pydantic schema.

        Returns ``(validated_data, error_message)``. Never raises on malformed LLM output.
        """
        from backend.services.groq_parser import _try_parse_json

        if not self.is_available():
            return None, "GROQ_API_KEY is not configured; using deterministic engine."

        prompt = user_prompt
        last_error = "Unknown LLM error"
        for attempt in range(max_retries + 1):
            try:
                raw = self._invoke(system_prompt, prompt)
                parsed = _try_parse_json(raw or "")
                if parsed is None:
                    last_error = "LLM returned invalid JSON."
                    prompt = (
                        "Your previous response was not valid JSON. "
                        "Respond with ONLY a valid JSON object — no markdown fences, no commentary.\n\n"
                        + user_prompt
                    )
                    continue
                if schema is not None:
                    validated = schema.model_validate(parsed)
                    return validated, None
                return parsed, None
            except ValidationError as exc:
                last_error = f"LLM JSON failed schema validation: {exc.error_count()} error(s)."
                logger.warning("Attempt %d: %s", attempt + 1, last_error)
            except Exception as exc:
                last_error = f"LLM call failed: {exc}"
                logger.warning("Attempt %d: %s", attempt + 1, last_error)
                break
        return None, last_error

    @staticmethod
    def verify_quote_exists(quote: str, source_text: str) -> bool:
        """Anti-hallucination guard: verify an LLM-cited evidence quote actually exists."""
        q = re.sub(r"\s+", " ", (quote or "").strip().lower())
        s = re.sub(r"\s+", " ", (source_text or "").strip().lower())
        if len(q) < 6 or not s:
            return False
        if q in s:
            return True
        return fuzz.partial_ratio(q, s) >= 85
