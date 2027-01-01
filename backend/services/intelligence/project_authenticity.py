"""Module 3: Project Authenticity Analyzer — static repository & consistency engine.

Performs strictly read-only analysis of a GitHub repository snapshot and
compares available evidence against the candidate's resume project claims.
NEVER executes untrusted repository code and NEVER claims to conclusively
prove ownership, authorship, or academic integrity.
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.services.intelligence.github_service import _is_generated_or_vendored
from backend.services.intelligence.schemas import (
    ClaimConsistencyItem,
    CodeQualityIndicators,
    ConsistencyReport,
    DocumentationAnalysis,
    ProjectAuthenticityReport,
    RepoOverview,
    StructureAnalysis,
    TechVerificationItem,
)
from backend.services.intelligence.shared_engine import (
    AIReasoningEngine,
    EvidenceRelationshipEngine,
)
from backend.utils.matching import normalize_skill


# Technology detection rules: canonical tech -> (category, dependency tokens, code/import tokens)
_TECH_SIGNATURES: Dict[str, Tuple[str, List[str], List[str]]] = {
    "Python": ("language", [".py"], ["import ", "def ", "class "]),
    "JavaScript": ("language", [".js", ".jsx", ".mjs"], ["const ", "function ", "export ", "require("]),
    "TypeScript": ("language", [".ts", ".tsx"], ["interface ", "type ", ": string", ": number"]),
    "Java": ("language", [".java"], ["public class ", "import java."]),
    "Go": ("language", [".go"], ["package ", "func "]),
    "Rust": ("language", [".rs"], ["fn ", "impl "]),
    "C++": ("language", [".cpp", ".cc", ".hpp"], ["#include"]),
    "C#": ("language", [".cs"], ["using System", "namespace "]),
    "PHP": ("language", [".php"], ["<?php"]),
    "SQL": ("database", [".sql"], ["select ", "create table", "insert into"]),
    "HTML": ("language", [".html", ".htm"], ["<html", "<div", "<!doctype"]),
    "CSS": ("language", [".css", ".scss"], ["display:", "color:", "margin:"]),
    # Frameworks & Libraries
    "FastAPI": ("framework", ["fastapi"], ["from fastapi", "import fastapi", "FastAPI("]),
    "Flask": ("framework", ["flask"], ["from flask", "import flask", "Flask("]),
    "Django": ("framework", ["django"], ["from django", "import django", "urlpatterns"]),
    "React": ("framework", ["react", "react-dom"], ["from 'react'", 'from "react"', "useState", "useEffect"]),
    "Next.js": ("framework", ["next"], ["from 'next", 'from "next', "getServerSideProps", "next/"]),
    "Vue": ("framework", ["vue"], ["createApp", "<template>"]),
    "Angular": ("framework", ["@angular/core"], ["@Component", "@NgModule"]),
    "Express": ("framework", ["express"], ["require('express')", 'from "express"', "app.listen("]),
    "Node.js": ("framework", ["express", "node"], ["require(", "module.exports", "process.env"]),
    "Spring Boot": ("framework", ["spring-boot", "springframework"], ["@SpringBootApplication", "@RestController"]),
    "Streamlit": ("framework", ["streamlit"], ["import streamlit", "st."]),
    "Tailwind": ("framework", ["tailwindcss"], ["tailwind"]),
    "PyTorch": ("library", ["torch", "pytorch"], ["import torch", "from torch", "nn.Module"]),
    "TensorFlow": ("library", ["tensorflow", "keras"], ["import tensorflow", "from tensorflow", "keras."]),
    "Scikit-Learn": ("library", ["scikit-learn", "sklearn"], ["from sklearn", "import sklearn"]),
    "Pandas": ("library", ["pandas"], ["import pandas", "pd.DataFrame", "read_csv"]),
    "NumPy": ("library", ["numpy"], ["import numpy", "np.array"]),
    "spaCy": ("library", ["spacy"], ["import spacy", "spacy.load"]),
    "Hugging Face": ("library", ["transformers", "huggingface"], ["from transformers", "AutoModel", "AutoTokenizer"]),
    "NLP": ("concept", ["nltk", "spacy", "transformers", "gensim", "sentence-transformers"], ["tokenize", "embedding", "tfidf", "sentiment", "nlp", "bert"]),
    "Machine Learning": ("concept", ["scikit-learn", "sklearn", "torch", "tensorflow", "xgboost", "lightgbm", "keras"], [".fit(", ".predict(", "train_test_split", "model", "accuracy", "loss.backward"]),
    "Deep Learning": ("concept", ["torch", "tensorflow", "keras", "transformers"], ["nn.Module", "Sequential(", "Conv2d", "LSTM", "transformer", "epoch"]),
    "Recommendation System": ("concept", ["surprise", "implicit", "scikit-learn", "sklearn"], ["recommend", "collaborative", "cosine_similarity", "similarity"]),
    "Chatbot": ("concept", ["openai", "groq", "langchain", "rasa", "transformers", "nltk"], ["chatbot", "chat", "conversation", "prompt", "reply"]),
    # Databases
    "PostgreSQL": ("database", ["psycopg2", "psycopg", "asyncpg", "pg", "postgres"], ["postgresql", "postgres://"]),
    "MySQL": ("database", ["pymysql", "mysqlclient", "mysql2", "mysql-connector"], ["mysql://", "mysql"]),
    "MongoDB": ("database", ["pymongo", "mongoose", "mongodb"], ["MongoClient", "mongodb://"]),
    "SQLite": ("database", ["sqlite3", "better-sqlite3"], ["sqlite3", ".db", "sqlite://"]),
    "Redis": ("database", ["redis", "ioredis"], ["import redis", "createClient"]),
    "Supabase": ("database", ["supabase"], ["create_client", "supabase"]),
    "Firebase": ("database", ["firebase", "firebase-admin"], ["initializeApp", "firestore"]),
    # Tools & APIs
    "Docker": ("tool", ["dockerfile", "docker-compose"], ["FROM ", "WORKDIR ", "services:"]),
    "REST API": ("api", ["fastapi", "flask", "express", "djangorestframework", "axios"], ["@app.get", "@app.post", "@router.", "app.get(", "@RestController", "fetch("]),
    "GraphQL": ("api", ["graphql", "apollo-server", "graphene", "strawberry"], ["Query", "Mutation", "gql`"]),
    "GitHub Actions": ("tool", [".github/workflows"], ["on:", "jobs:", "steps:"]),
    "Pytest": ("tool", ["pytest"], ["import pytest", "def test_"]),
    "Jest": ("tool", ["jest"], ["describe(", "expect("]),
}

_EXT_TO_LANG: Dict[str, str] = {
    ".py": "Python", ".js": "JavaScript", ".jsx": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript", ".java": "Java",
    ".go": "Go", ".rs": "Rust", ".rb": "Ruby", ".php": "PHP",
    ".cs": "C#", ".cpp": "C++", ".c": "C", ".sql": "SQL",
    ".html": "HTML", ".css": "CSS", ".scss": "CSS", ".ipynb": "Python",
    ".kt": "Kotlin", ".swift": "Swift",
}

_DEPENDENCY_FILES = {
    "requirements.txt", "pyproject.toml", "setup.py", "pipfile", "environment.yml",
    "package.json", "pom.xml", "build.gradle", "build.gradle.kts", "go.mod",
    "cargo.toml", "composer.json", "gemfile",
}

_BUILD_FILES = {
    "dockerfile", "docker-compose.yml", "docker-compose.yaml", "makefile",
    "webpack.config.js", "vite.config.ts", "vite.config.js", "tsconfig.json",
    "vercel.json", "netlify.toml", "procfile",
}

_CONFIG_EXTS = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml", ".env.example"}
_DOC_EXTS = {".md", ".rst", ".txt", ".adoc"}


def _build_overview(snapshot: Dict[str, Any]) -> RepoOverview:
    meta = snapshot.get("metadata") or {}
    languages = snapshot.get("languages") or {}
    owner_obj = meta.get("owner") or {}
    owner = owner_obj.get("login", "") if isinstance(owner_obj, dict) else str(owner_obj)
    name = str(meta.get("name") or "")
    full_name = str(meta.get("full_name") or f"{owner}/{name}".strip("/"))
    license_obj = meta.get("license")
    license_name = license_obj.get("spdx_id") or license_obj.get("name") if isinstance(license_obj, dict) else None

    missing_meta = not meta.get("description") or not meta.get("created_at") or not meta.get("default_branch")
    return RepoOverview(
        full_name=full_name,
        name=name,
        owner=owner,
        html_url=str(meta.get("html_url") or f"https://github.com/{full_name}"),
        description=str(meta.get("description") or ""),
        is_private=bool(meta.get("private", False)),
        is_fork=bool(meta.get("fork", False)),
        is_archived=bool(meta.get("archived", False)),
        is_empty=bool(snapshot.get("is_empty", False)),
        default_branch=str(meta.get("default_branch") or "main"),
        primary_language=meta.get("language"),
        languages=languages if isinstance(languages, dict) else {},
        stars=int(meta.get("stargazers_count") or 0),
        forks=int(meta.get("forks_count") or 0),
        open_issues=int(meta.get("open_issues_count") or 0),
        size_kb=int(meta.get("size") or 0),
        topics=list(meta.get("topics") or []),
        license_name=license_name,
        created_at=meta.get("created_at"),
        updated_at=meta.get("updated_at"),
        pushed_at=meta.get("pushed_at"),
        has_missing_metadata=missing_meta,
    )


def _analyze_structure(tree: List[Dict[str, Any]], is_empty: bool) -> StructureAnalysis:
    if is_empty or not tree:
        return StructureAnalysis(
            maintainability_indicator="Insufficient data",
            notes=["Repository appears empty or has no readable files on its default branch."],
        )

    total_files = 0
    total_dirs = 0
    source_files = 0
    test_files = 0
    doc_files = 0
    config_files = 0
    generated_count = 0
    dep_files: List[str] = []
    build_files: List[str] = []
    top_level: set[str] = set()
    ext_counter: Counter[str] = Counter()
    has_ci = False
    has_container = False

    for entry in tree:
        path = str(entry.get("path") or "")
        etype = entry.get("type")
        if not path:
            continue
        top_level.add(path.split("/", 1)[0])
        if etype == "tree":
            total_dirs += 1
            continue
        total_files += 1
        lower_path = path.lower()
        filename = lower_path.rsplit("/", 1)[-1]
        ext = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""

        if _is_generated_or_vendored(path):
            generated_count += 1
            continue

        if ext:
            ext_counter[ext] += 1

        if ".github/workflows/" in lower_path or filename in (".gitlab-ci.yml", "jenkinsfile"):
            has_ci = True
        if filename in ("dockerfile", "docker-compose.yml", "docker-compose.yaml"):
            has_container = True
        if filename in _DEPENDENCY_FILES:
            dep_files.append(path)
        if filename in _BUILD_FILES:
            build_files.append(path)

        if "test" in lower_path or filename.startswith("test_") or filename.endswith(("_test.py", ".test.js", ".test.ts", ".spec.js", ".spec.ts")):
            test_files += 1
        elif ext in _EXT_TO_LANG:
            source_files += 1
        elif ext in _DOC_EXTS or filename.startswith("readme"):
            doc_files += 1
        elif ext in _CONFIG_EXTS:
            config_files += 1

    has_tests = test_files > 0
    notes: List[str] = []
    if source_files == 0:
        notes.append("No primary source code files detected (may be documentation-only, generated, or incomplete).")
    if total_dirs >= 2:
        notes.append("Project uses multi-directory organization separating components.")
    elif total_files > 6:
        notes.append("Files are concentrated in the root directory; grouping into modules may improve maintainability.")
    if generated_count > 0:
        notes.append(f"Excluded {generated_count} generated/vendored/lock file(s) from primary source counts.")
    if has_ci:
        notes.append("CI/CD workflow configuration detected.")
    if has_tests:
        notes.append(f"Found {test_files} test file(s).")
    else:
        notes.append("No dedicated test directory or test files detected.")

    if source_files == 0:
        maint = "Insufficient data"
    else:
        pts = (
            (1 if total_dirs >= 2 else 0)
            + (1 if dep_files else 0)
            + (1 if has_tests else 0)
            + (1 if doc_files > 0 else 0)
            + (1 if has_ci or has_container else 0)
        )
        maint = "Strong" if pts >= 4 else ("Moderate" if pts >= 2 else "Limited")

    return StructureAnalysis(
        total_files=total_files,
        total_directories=total_dirs,
        source_files=source_files,
        test_files=test_files,
        doc_files=doc_files,
        config_files=config_files,
        dependency_files=dep_files[:15],
        build_files=build_files[:15],
        generated_or_vendored_files=generated_count,
        top_level_entries=sorted(top_level)[:25],
        extension_distribution=dict(ext_counter.most_common(12)),
        has_tests=has_tests,
        has_ci_config=has_ci,
        has_container_config=has_container,
        maintainability_indicator=maint,  # type: ignore[arg-type]
        notes=notes,
    )


def _extract_manifest_dependencies(files_content: Dict[str, str]) -> set[str]:
    """Parse common dependency manifest files safely without executing code."""
    deps: set[str] = set()
    for path, content in files_content.items():
        fname = path.lower().rsplit("/", 1)[-1]
        if fname == "requirements.txt":
            for line in content.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("-"):
                    continue
                pkg = re.split(r"[=<>!~\[\s;]", line, maxsplit=1)[0].strip().lower()
                if pkg:
                    deps.add(pkg)
        elif fname == "package.json":
            try:
                pkg_json = json.loads(content)
                for sec in ("dependencies", "devDependencies", "peerDependencies"):
                    for k in (pkg_json.get(sec) or {}):
                        deps.add(str(k).lower())
            except Exception:
                pass
        elif fname in ("pyproject.toml", "setup.py", "pipfile", "pom.xml", "build.gradle", "build.gradle.kts", "go.mod", "cargo.toml"):
            lower = content.lower()
            for tech, (_cat, dep_tokens, _code_tokens) in _TECH_SIGNATURES.items():
                for tok in dep_tokens:
                    if not tok.startswith(".") and tok in lower:
                        deps.add(tok)
        elif fname in ("dockerfile", "docker-compose.yml", "docker-compose.yaml"):
            deps.add(fname)
    return deps


def _detect_technologies(
    overview: RepoOverview,
    tree: List[Dict[str, Any]],
    files_content: Dict[str, str],
    manifest_deps: set[str],
) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    """Detect languages, frameworks, libraries, databases, APIs & tools with file references."""
    detected: Dict[str, set[str]] = {
        "languages": set(),
        "frameworks": set(),
        "libraries": set(),
        "databases": set(),
        "apis": set(),
        "tools": set(),
    }
    evidence_map: Dict[str, Dict[str, Any]] = {}

    if overview.primary_language:
        detected["languages"].add(overview.primary_language)
    for lang in overview.languages:
        detected["languages"].add(lang)

    non_vendor_paths = [
        str(e.get("path", ""))
        for e in tree
        if e.get("type") == "blob" and e.get("path") and not _is_generated_or_vendored(str(e.get("path", "")))
    ]

    for path in non_vendor_paths:
        lower = path.lower()
        ext = "." + lower.rsplit(".", 1)[-1] if "." in lower else ""
        if ext in _EXT_TO_LANG:
            detected["languages"].add(_EXT_TO_LANG[ext])

    cat_bucket = {
        "language": "languages",
        "framework": "frameworks",
        "library": "libraries",
        "database": "databases",
        "api": "apis",
        "tool": "tools",
    }

    for tech, (category, dep_tokens, code_tokens) in _TECH_SIGNATURES.items():
        dep_found = False
        impl_found = False
        refs: List[str] = []

        # Extension or path-based evidence
        for tok in dep_tokens:
            if tok.startswith(".") and "/" not in tok:
                matched_paths = [p for p in non_vendor_paths if p.lower().endswith(tok)]
                if matched_paths:
                    impl_found = True
                    refs.extend(matched_paths[:3])
            elif "/" in tok:
                matched_paths = [p for p in non_vendor_paths if tok in p.lower()]
                if matched_paths:
                    dep_found = True
                    impl_found = True
                    refs.extend(matched_paths[:2])
            elif any(tok == d or tok in d for d in manifest_deps):
                dep_found = True
                for path in files_content:
                    fname = path.lower().rsplit("/", 1)[-1]
                    if fname in _DEPENDENCY_FILES or fname in ("dockerfile", "docker-compose.yml", "docker-compose.yaml"):
                        if tok in files_content[path].lower() or tok == fname:
                            refs.append(path)

        # Language confirmed via GitHub language stats
        if category == "language" and tech in overview.languages:
            impl_found = True

        # Actual implementation evidence inside sampled source files
        for path, content in files_content.items():
            if path.lower().rsplit("/", 1)[-1] in _DEPENDENCY_FILES:
                continue
            lower_c = content.lower()
            for c_tok in code_tokens:
                if c_tok.lower() in lower_c:
                    impl_found = True
                    if path not in refs:
                        refs.append(path)
                    break

        if dep_found or impl_found:
            bucket = cat_bucket.get(category)
            if bucket:
                detected[bucket].add(tech)
            evidence_map[normalize_skill(tech)] = {
                "technology": tech,
                "category": category,
                "dependency_found": dep_found,
                "implementation_evidence_found": impl_found,
                "file_references": refs[:5],
            }

    return (
        {k: sorted(v) for k, v in detected.items() if v},
        evidence_map,
    )


def _extract_claimed_techs(
    claimed_technologies: List[str],
    resume_claim: str,
) -> List[str]:
    result: List[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        clean = item.strip()
        key = normalize_skill(clean)
        if clean and key not in seen:
            seen.add(key)
            result.append(clean)

    for tech in claimed_technologies:
        _add(tech)

    if resume_claim:
        lower = resume_claim.lower()
        for tech in _TECH_SIGNATURES:
            if re.search(rf"(?<![a-z0-9]){re.escape(tech.lower())}(?![a-z0-9])", lower):
                _add(tech)
        # Also match common short aliases
        alias_map = {"ml": "Machine Learning", "nlp": "NLP", "dl": "Deep Learning", "ai": "Machine Learning"}
        for short, canonical in alias_map.items():
            if re.search(rf"(?<![a-z0-9]){short}(?![a-z0-9])", lower):
                _add(canonical)
    return result


def _verify_claimed_technologies(
    claimed: List[str],
    evidence_map: Dict[str, Dict[str, Any]],
    overview: RepoOverview,
    structure: StructureAnalysis,
    files_content: Dict[str, str],
) -> List[TechVerificationItem]:
    items: List[TechVerificationItem] = []

    if not claimed:
        return items

    for tech in claimed:
        key = normalize_skill(tech)
        ev = evidence_map.get(key)

        if overview.is_empty or structure.total_files == 0:
            items.append(
                TechVerificationItem(
                    technology=tech,
                    status="Unable to verify",
                    explanation="Repository is empty or contains no readable files.",
                )
            )
            continue

        if ev:
            dep_f = bool(ev["dependency_found"])
            impl_f = bool(ev["implementation_evidence_found"])
            refs = ev["file_references"]
            if impl_f:
                status = "Supported by repository evidence"
                explanation = (
                    f"Found implementation evidence for {tech}"
                    + (" and manifest dependency declaration" if dep_f else "")
                    + (f" in {', '.join(refs[:3])}." if refs else ".")
                )
            elif dep_f:
                # Explicitly distinguish dependency presence from actual implementation!
                status = "Partially supported"
                explanation = (
                    f"{tech} appears in dependency/config files ({', '.join(refs[:2])}), "
                    "but sampled source files did not confirm active feature implementation."
                )
            else:
                status = "Unable to verify"
                explanation = f"Insufficient evidence for {tech} in sampled files."
            items.append(
                TechVerificationItem(
                    technology=tech,
                    category=ev["category"],
                    status=status,  # type: ignore[arg-type]
                    dependency_found=dep_f,
                    implementation_evidence_found=impl_f,
                    file_references=refs[:5],
                    explanation=explanation,
                )
            )
        else:
            # Check raw text presence in sampled files (case-insensitive) for unmapped niche libs
            needle = tech.strip().lower()
            raw_refs = [p for p, content in files_content.items() if needle in content.lower()]
            if raw_refs:
                items.append(
                    TechVerificationItem(
                        technology=tech,
                        status="Partially supported",
                        dependency_found=any(p.lower().rsplit("/", 1)[-1] in _DEPENDENCY_FILES for p in raw_refs),
                        implementation_evidence_found=any(p.lower().rsplit("/", 1)[-1] not in _DEPENDENCY_FILES for p in raw_refs),
                        file_references=raw_refs[:4],
                        explanation=f"Mentions of '{tech}' were found in {', '.join(raw_refs[:3])}, but manual review is advised.",
                    )
                )
            elif structure.source_files == 0:
                items.append(
                    TechVerificationItem(
                        technology=tech,
                        status="Unable to verify",
                        explanation="No source files were available to verify this technology.",
                    )
                )
            else:
                items.append(
                    TechVerificationItem(
                        technology=tech,
                        status="Claimed but not found",
                        explanation=(
                            f"No manifest dependency or source-file evidence for '{tech}' "
                            "was detected in the inspected repository files."
                        ),
                    )
                )
    return items


def _analyze_documentation(readme: str) -> DocumentationAnalysis:
    if not readme or not readme.strip():
        return DocumentationAnalysis(
            readme_present=False,
            readme_length=0,
            documentation_score=0.0,
            quality_label="Missing",
            sections_present={},
            missing_sections=[
                "Project overview",
                "Problem statement",
                "Installation instructions",
                "Technology stack",
                "Features",
                "Usage instructions",
                "Screenshots/demo",
                "Architecture explanation",
            ],
            recommendations=[
                "Add a README.md with a clear project overview, problem statement, setup steps, and usage examples."
            ],
        )

    lower = readme.lower()
    checks = {
        "Project overview": len(readme.strip()) >= 120,
        "Problem statement": any(k in lower for k in ("problem", "motivation", "why ", "challenge", "background", "goal")),
        "Installation instructions": any(k in lower for k in ("install", "setup", "pip install", "npm install", "getting started", "clone")),
        "Technology stack": any(k in lower for k in ("tech stack", "technologies", "built with", "stack", "frameworks")),
        "Features": any(k in lower for k in ("feature", "capabilities", "what it does", "highlights")),
        "Screenshots/demo": bool(re.search(r"!\[.*?\]\(.*?\)|<img|demo|screenshot|preview", lower)),
        "Usage instructions": any(k in lower for k in ("usage", "how to run", "run ", "uvicorn", "streamlit", "npm start", "example")),
        "Architecture explanation": any(k in lower for k in ("architecture", "structure", "workflow", "pipeline", "diagram", "design")),
    }
    present_count = sum(1 for v in checks.values() if v)
    score = round((present_count / len(checks)) * 100.0, 1)
    missing = [k for k, v in checks.items() if not v]

    label = "Strong" if score >= 80 else ("Good" if score >= 55 else "Partial")
    recs = [f"Add a '{m}' section to the README." for m in missing[:5]]
    return DocumentationAnalysis(
        readme_present=True,
        readme_length=len(readme),
        documentation_score=score,
        quality_label=label,  # type: ignore[arg-type]
        sections_present=checks,
        missing_sections=missing,
        recommendations=recs,
    )


def _analyze_code_quality(
    structure: StructureAnalysis,
    files_content: Dict[str, str],
) -> CodeQualityIndicators:
    """Safe static quality indicators — never executes untrusted code."""
    code_files = {
        p: c for p, c in files_content.items()
        if p.lower().rsplit("/", 1)[-1] not in _DEPENDENCY_FILES
        and "." in p
        and not p.lower().endswith((".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".lock"))
    }
    if not code_files:
        return CodeQualityIndicators(
            quality_indicator_score=None,
            files_sampled=0,
            findings=["Insufficient source code samples to compute static quality indicators."],
        )

    total_lines = 0
    comment_lines = 0
    error_handling_hits = 0
    docstring_hits = 0
    long_lines = 0
    python_files_parsed = 0
    python_func_count = 0
    snake_case_funcs = 0
    findings: List[str] = []

    for path, content in code_files.items():
        lines = content.splitlines()
        total_lines += len(lines)
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(("#", "//", "/*", "*")):
                comment_lines += 1
            if len(line) > 120:
                long_lines += 1

        if re.search(r"\b(try:|try\s*\{|catch\s*\(|except\b)", content):
            error_handling_hits += 1
        if '"""' in content or "'''" in content or "/**" in content:
            docstring_hits += 1

        if path.lower().endswith(".py"):
            try:
                tree = ast.parse(content)
                python_files_parsed += 1
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        python_func_count += 1
                        if re.match(r"^[a-z_][a-z0-9_]*$", node.name):
                            snake_case_funcs += 1
            except SyntaxError:
                findings.append(f"Static syntax parse warning in `{path}` (could not build AST).")

    # Compute transparent sub-scores (0–100)
    modularity_pts = 85.0 if structure.total_directories >= 2 and structure.source_files >= 3 else (55.0 if structure.source_files >= 2 else 35.0)
    long_ratio = long_lines / max(1, total_lines)
    readability_pts = round(max(30.0, 95.0 - long_ratio * 200.0), 1)
    comment_ratio = comment_lines / max(1, total_lines)
    doc_pts = 85.0 if (comment_ratio >= 0.05 or docstring_hits >= max(1, len(code_files) // 2)) else (55.0 if comment_ratio > 0 else 25.0)
    err_pts = 85.0 if error_handling_hits >= max(1, len(code_files) // 2) else (55.0 if error_handling_hits > 0 else 25.0)
    test_pts = 85.0 if structure.has_tests else 20.0
    dep_pts = 85.0 if structure.dependency_files else 30.0
    if python_func_count > 0:
        naming_pts = round((snake_case_funcs / python_func_count) * 100.0, 1)
    else:
        naming_pts = 70.0

    overall = round(
        (modularity_pts * 0.2 + readability_pts * 0.15 + doc_pts * 0.15 + err_pts * 0.15 + test_pts * 0.15 + dep_pts * 0.1 + naming_pts * 0.1),
        1,
    )

    def _band(val: float) -> str:
        return "Good" if val >= 75 else ("Moderate" if val >= 50 else "Needs improvement")

    if not structure.has_tests:
        findings.append("No automated test files were detected in the repository tree.")
    if not structure.dependency_files:
        findings.append("No standard dependency manifest (e.g., requirements.txt, package.json) detected.")
    if error_handling_hits == 0:
        findings.append("Limited error handling patterns (try/except or try/catch) in sampled files.")
    if python_files_parsed > 0 and python_func_count > 0:
        findings.append(f"Sampled {python_func_count} Python function(s) across {python_files_parsed} file(s).")

    return CodeQualityIndicators(
        quality_indicator_score=overall,
        files_sampled=len(code_files),
        modularity=_band(modularity_pts),
        readability=_band(readability_pts),
        naming_conventions=_band(naming_pts),
        documentation_comments=_band(doc_pts),
        error_handling=_band(err_pts),
        testing_practices="Present" if structure.has_tests else "Limited / None found",
        dependency_management="Present" if structure.dependency_files else "Missing manifest",
        maintainability=structure.maintainability_indicator,
        findings=findings,
    )


def _build_consistency_report(
    resume_claim: str,
    tech_items: List[TechVerificationItem],
    doc_analysis: DocumentationAnalysis,
    overview: RepoOverview,
    structure: StructureAnalysis,
) -> Tuple[ConsistencyReport, List[str]]:
    claims_checked: List[ClaimConsistencyItem] = []
    discrepancies: List[str] = []
    missing_evidence: List[str] = []

    if overview.is_empty:
        return (
            ConsistencyReport(
                overall_status="Unable to verify",
                consistency_score=None,
                claims_checked=[],
                discrepancies=["Repository is empty — cannot compare against resume claims."],
                summary="Repository contains no readable files for verification.",
            ),
            ["Repository contains no source code or documentation files."],
        )

    for item in tech_items:
        claims_checked.append(
            ClaimConsistencyItem(
                claim=item.technology,
                status=item.status,
                evidence_summary=item.explanation,
                file_references=item.file_references,
            )
        )
        if item.status == "Claimed but not found":
            discrepancies.append(f"Claimed technology '{item.technology}' was not found in repository evidence.")
            missing_evidence.append(f"No repository evidence found for '{item.technology}'.")
        elif item.status == "Partially supported":
            missing_evidence.append(
                f"'{item.technology}' appears partially supported — confirm active feature implementation beyond dependencies."
            )

    if not doc_analysis.readme_present:
        missing_evidence.append("README.md is missing.")
    if not structure.has_tests:
        missing_evidence.append("Automated tests were not detected.")

    if not tech_items:
        return (
            ConsistencyReport(
                overall_status="Unable to verify",
                consistency_score=None,
                claims_checked=[],
                discrepancies=[],
                summary="No specific resume technologies were provided to cross-check against this repository.",
            ),
            missing_evidence,
        )

    supported = sum(1 for t in tech_items if t.status == "Supported by repository evidence")
    partial = sum(1 for t in tech_items if t.status == "Partially supported")
    not_found = sum(1 for t in tech_items if t.status == "Claimed but not found")
    total = len(tech_items)
    score = round(((supported * 1.0 + partial * 0.5) / total) * 100.0, 1)

    if not_found == 0 and supported >= max(1, total - partial):
        overall = "Consistent with repository evidence"
    elif supported + partial > 0 and not_found < total:
        overall = "Partially consistent"
    else:
        overall = "Significant discrepancies"

    summary = (
        f"Of {total} claimed technology/concept(s), {supported} supported by repository evidence, "
        f"{partial} partially supported, and {not_found} not found in inspected files."
    )
    if resume_claim:
        summary += f" Reviewed claim: \"{resume_claim[:180]}\"."

    return (
        ConsistencyReport(
            overall_status=overall,  # type: ignore[arg-type]
            consistency_score=score,
            claims_checked=claims_checked,
            discrepancies=discrepancies,
            summary=summary,
        ),
        missing_evidence,
    )


def analyze_repository_snapshot(
    snapshot: Dict[str, Any],
    project_title: str = "",
    resume_claim: str = "",
    claimed_technologies: Optional[List[str]] = None,
    use_llm: bool = False,
    llm_callable: Optional[Callable[[str, str], str]] = None,
) -> ProjectAuthenticityReport:
    """Analyze a read-only GitHub repository snapshot against a resume project claim."""
    overview = _build_overview(snapshot)
    tree = snapshot.get("tree") or []
    files_content = snapshot.get("files_content") or {}
    readme = snapshot.get("readme") or ""
    warnings: List[str] = []

    if snapshot.get("tree_truncated"):
        warnings.append("Repository file tree was truncated by GitHub API due to large size; results reflect sampled files.")
    if overview.has_missing_metadata:
        warnings.append("Some repository metadata fields (description, dates, or branch) are missing.")
    if overview.is_empty:
        warnings.append("Repository appears empty; analysis results are limited.")
    if overview.is_fork:
        warnings.append("Repository is marked as a fork — verify individual contribution independently.")

    structure = _analyze_structure(tree, overview.is_empty)
    manifest_deps = _extract_manifest_dependencies(files_content)
    detected_techs, evidence_map = _detect_technologies(overview, tree, files_content, manifest_deps)

    claimed = _extract_claimed_techs(claimed_technologies or [], resume_claim)
    tech_verification = _verify_claimed_technologies(claimed, evidence_map, overview, structure, files_content)
    doc_analysis = _analyze_documentation(readme)
    code_quality = _analyze_code_quality(structure, files_content)
    consistency, missing_evidence = _build_consistency_report(
        resume_claim=resume_claim,
        tech_items=tech_verification,
        doc_analysis=doc_analysis,
        overview=overview,
        structure=structure,
    )

    recommendations: List[str] = []
    recommendations.extend(doc_analysis.recommendations[:3])
    if not structure.has_tests:
        recommendations.append("Add unit/integration tests to strengthen verification and code reliability.")
    if not structure.dependency_files and not overview.is_empty:
        recommendations.append("Commit a dependency manifest (e.g., requirements.txt, package.json) for reproducibility.")
    for disc in consistency.discrepancies[:3]:
        recommendations.append(f"Clarify discrepancy: {disc}")

    graph = EvidenceRelationshipEngine()
    proj_label = project_title or overview.name
    for item in tech_verification:
        graph.link(
            source_type="project_claim",
            source_id=proj_label,
            relation=item.status.lower().replace(" ", "_"),
            target_type="repository_technology",
            target_id=item.technology,
            metadata={"files": item.file_references[:3]},
        )

    llm_used = False
    if use_llm and not overview.is_empty:
        ai_engine = AIReasoningEngine(llm_callable=llm_callable)
        if ai_engine.is_available():
            prompt = (
                "Summarize the repository evidence vs resume claim in strictly 1 JSON object "
                '{"additional_recommendations": ["..."]}. Never claim authorship or invent files.\n'
                f"Claim: {resume_claim[:300]}\n"
                f"Consistency summary: {consistency.summary}\n"
                f"Missing evidence: {missing_evidence[:5]}"
            )
            parsed, _ = ai_engine.query_json(
                "You review software project repository evidence conservatively. Return ONLY valid JSON.",
                prompt,
            )
            if isinstance(parsed, dict) and isinstance(parsed.get("additional_recommendations"), list):
                for rec in parsed["additional_recommendations"][:3]:
                    if isinstance(rec, str) and rec.strip():
                        recommendations.append(rec.strip())
                llm_used = True

    return ProjectAuthenticityReport(
        project_title=proj_label,
        resume_claim=resume_claim,
        repository_overview=overview,
        structure_analysis=structure,
        detected_technologies=detected_techs,
        tech_stack_verification=tech_verification,
        code_quality=code_quality,
        documentation_analysis=doc_analysis,
        consistency_report=consistency,
        missing_evidence=missing_evidence,
        recommendations=recommendations[:10],
        evidence_graph=graph.to_list()[:150],
        llm_used=llm_used,
        warnings=warnings,
    )
