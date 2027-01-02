"""Supabase REST persistence layer for the AI Resume Intelligence Layer.

Reuses the existing ``supabase_db._get_headers`` helper and ``SUPABASE_URL``
configuration — never creates a duplicate database client or bypasses user
ownership checks.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

from backend.core.config import SUPABASE_URL
from backend.database.supabase_db import _get_headers

logger = logging.getLogger("ats_resume_scorer")

# In-memory job tracker used only for active background task polling when
# Supabase is not configured in local development or tests.
_JOB_STORE: Dict[str, Dict[str, Any]] = {}
_JOB_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _serialize(obj: Any) -> Any:
    def _default(o: Any) -> Any:
        if hasattr(o, "model_dump"):
            return o.model_dump()
        return str(o)

    return json.loads(json.dumps(obj, default=_default))


def is_db_configured() -> bool:
    return _get_headers() is not None


async def _post_row(table: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    headers = _get_headers()
    if not headers:
        return None
    url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/{table}"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, headers=headers, json=_serialize(payload))
            resp.raise_for_status()
            rows = resp.json()
            return rows[0] if isinstance(rows, list) and rows else None
    except Exception as exc:
        logger.error("Supabase insert into %s failed: %s", table, exc)
        return None


async def _upsert_row(table: str, payload: Dict[str, Any], on_conflict: str) -> Optional[Dict[str, Any]]:
    headers = _get_headers()
    if not headers:
        return None
    upsert_headers = {**headers, "Prefer": "resolution=merge-duplicates,return=representation"}
    url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/{table}"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                headers=upsert_headers,
                params={"on_conflict": on_conflict},
                json=_serialize(payload),
            )
            resp.raise_for_status()
            rows = resp.json()
            return rows[0] if isinstance(rows, list) and rows else None
    except Exception as exc:
        logger.error("Supabase upsert into %s failed: %s", table, exc)
        return None


async def _get_rows(table: str, params: Dict[str, str]) -> List[Dict[str, Any]]:
    headers = _get_headers()
    if not headers:
        return []
    url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/{table}"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(url, headers=headers, params=params)
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []
    except Exception as exc:
        logger.error("Supabase select from %s failed: %s", table, exc)
        return []


async def _patch_rows(table: str, params: Dict[str, str], payload: Dict[str, Any]) -> bool:
    headers = _get_headers()
    if not headers:
        return False
    url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/{table}"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.patch(url, headers=headers, params=params, json=_serialize(payload))
            resp.raise_for_status()
            return True
    except Exception as exc:
        logger.error("Supabase patch on %s failed: %s", table, exc)
        return False


async def _delete_rows(table: str, params: Dict[str, str]) -> bool:
    headers = _get_headers()
    if not headers:
        return False
    url = f"{SUPABASE_URL.rstrip('/')}/rest/v1/{table}"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.delete(url, headers=headers, params=params)
            resp.raise_for_status()
            return True
    except Exception as exc:
        logger.error("Supabase delete on %s failed: %s", table, exc)
        return False


# ── Resume evidence & skill claims ──

async def save_resume_evidence(
    user_id: str,
    filename: str,
    resume_hash: str,
    structured_data: Dict[str, Any],
    analysis_id: Optional[str] = None,
) -> Optional[str]:
    row = await _post_row(
        "resume_evidence",
        {
            "user_id": user_id,
            "analysis_id": analysis_id,
            "filename": filename,
            "resume_hash": resume_hash,
            "structured_data": structured_data,
            "created_at": _now_iso(),
        },
    )
    return str(row["id"]) if row and row.get("id") else None


async def save_reality_check_records(
    user_id: str,
    evidence_id: Optional[str],
    report: Dict[str, Any],
) -> None:
    """Persist skill claims and evidence mappings for Module 1."""
    if not is_db_configured():
        return
    for item in report.get("skills", []):
        claim_row = await _post_row(
            "skill_claims",
            {
                "user_id": user_id,
                "evidence_id": evidence_id,
                "skill_name": item.get("skill", ""),
                "category": item.get("category", "technical_skill"),
                "claimed_level": item.get("claimed_level"),
                "source_section": item.get("source_section", "Skills"),
                "claim_text": item.get("resume_claim", ""),
                "created_at": _now_iso(),
            },
        )
        claim_id = str(claim_row["id"]) if claim_row and claim_row.get("id") else None
        await _post_row(
            "evidence_mappings",
            {
                "user_id": user_id,
                "evidence_id": evidence_id,
                "skill_claim_id": claim_id,
                "skill_name": item.get("skill", ""),
                "classification": item.get("classification", "Insufficient Information"),
                "evidence_score": float(item.get("evidence_score", 0.0)),
                "confidence_level": item.get("confidence_level", "Low"),
                "supporting_evidence": item.get("supporting_evidence", []),
                "explanation": item.get("explanation", ""),
                "missing_evidence": item.get("additional_evidence_needed", ""),
                "validation_questions": item.get("validation_questions", []),
                "suggestions": item.get("improvement_suggestions", []),
                "score_breakdown": item.get("score_breakdown", {}),
                "created_at": _now_iso(),
            },
        )


async def save_hidden_potential_record(
    user_id: str,
    evidence_id: Optional[str],
    report: Dict[str, Any],
) -> Optional[str]:
    row = await _post_row(
        "hidden_potential_insights",
        {
            "user_id": user_id,
            "evidence_id": evidence_id,
            "target_role": report.get("target_role"),
            "inferred_capabilities": report.get("hidden_capabilities", []),
            "transferable_skills": report.get("transferable_skills", []),
            "role_match_analysis": report.get("role_match") or {},
            "recommendations": report.get("recommendations", []),
            "llm_used": bool(report.get("llm_used", False)),
            "created_at": _now_iso(),
        },
    )
    return str(row["id"]) if row and row.get("id") else None


# ── GitHub connections (tokens are ALWAYS encrypted before calling save) ──

async def save_github_connection(
    user_id: str,
    github_user_id: str,
    github_username: str,
    encrypted_token: str,
    scopes: str,
    private_authorized: bool,
    avatar_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    now = _now_iso()
    return await _upsert_row(
        "github_connections",
        {
            "user_id": user_id,
            "github_user_id": str(github_user_id),
            "github_username": github_username,
            "avatar_url": avatar_url,
            "encrypted_token": encrypted_token,
            "scopes": scopes,
            "private_authorized": bool(private_authorized),
            "connected_at": now,
            "updated_at": now,
        },
        on_conflict="user_id",
    )


async def get_github_connection(user_id: str) -> Optional[Dict[str, Any]]:
    rows = await _get_rows(
        "github_connections",
        {"user_id": f"eq.{user_id}", "limit": "1"},
    )
    return rows[0] if rows else None


async def delete_github_connection(user_id: str) -> bool:
    return await _delete_rows("github_connections", {"user_id": f"eq.{user_id}"})


# ── Repository analyses & consistency reports ──

async def save_repository_analysis(
    user_id: str,
    report: Dict[str, Any],
    evidence_id: Optional[str] = None,
) -> Optional[str]:
    overview = report.get("repository_overview", {})
    row = await _post_row(
        "repository_analyses",
        {
            "user_id": user_id,
            "repo_full_name": overview.get("full_name", ""),
            "repo_url": overview.get("html_url", ""),
            "is_private": bool(overview.get("is_private", False)),
            "default_branch": overview.get("default_branch"),
            "primary_language": overview.get("primary_language"),
            "languages": overview.get("languages", {}),
            "metadata": overview,
            "structure_analysis": report.get("structure_analysis", {}),
            "tech_stack_verification": report.get("tech_stack_verification", []),
            "code_quality": report.get("code_quality", {}),
            "documentation_analysis": report.get("documentation_analysis", {}),
            "analyzed_at": _now_iso(),
        },
    )
    repo_analysis_id = str(row["id"]) if row and row.get("id") else None

    if repo_analysis_id and report.get("consistency_report"):
        consistency = report["consistency_report"]
        await _post_row(
            "project_consistency_reports",
            {
                "user_id": user_id,
                "repository_analysis_id": repo_analysis_id,
                "evidence_id": evidence_id,
                "project_title": report.get("project_title", ""),
                "resume_claim": report.get("resume_claim", ""),
                "consistency_status": consistency.get("overall_status", "Unable to verify"),
                "consistency_report": consistency,
                "discrepancies": consistency.get("discrepancies", []),
                "missing_evidence": report.get("missing_evidence", []),
                "recommendations": report.get("recommendations", []),
                "created_at": _now_iso(),
            },
        )
    return repo_analysis_id


# ── Unified AI analysis history & background jobs ──

async def save_intelligence_history(
    user_id: str,
    module: str,
    summary: Dict[str, Any],
    result: Dict[str, Any],
    status: str = "completed",
    filename: Optional[str] = None,
    target_role: Optional[str] = None,
    repo_full_name: Optional[str] = None,
    analysis_id: Optional[str] = None,
    error_message: Optional[str] = None,
) -> Optional[str]:
    now = _now_iso()
    row = await _post_row(
        "ai_analysis_history",
        {
            "user_id": user_id,
            "analysis_id": analysis_id,
            "module": module,
            "status": status,
            "filename": filename,
            "target_role": target_role,
            "repo_full_name": repo_full_name,
            "summary": summary,
            "result": result,
            "error_message": error_message,
            "created_at": now,
            "updated_at": now,
        },
    )
    return str(row["id"]) if row and row.get("id") else None


async def get_intelligence_history(
    user_id: str,
    module: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    params = {
        "user_id": f"eq.{user_id}",
        "order": "created_at.desc",
        "limit": str(max(1, min(limit, 100))),
    }
    if module:
        params["module"] = f"eq.{module}"
    return await _get_rows("ai_analysis_history", params)


async def delete_intelligence_history(entry_id: str, user_id: str) -> bool:
    if not is_db_configured():
        return False
    return await _delete_rows(
        "ai_analysis_history",
        {"id": f"eq.{entry_id}", "user_id": f"eq.{user_id}"},
    )


def create_job(user_id: str, module: str) -> Dict[str, Any]:
    job_id = str(uuid.uuid4())
    now = _now_iso()
    job = {
        "job_id": job_id,
        "user_id": user_id,
        "module": module,
        "status": "pending",
        "result": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    with _JOB_LOCK:
        _JOB_STORE[job_id] = job
    return dict(job)


def update_job(
    job_id: str,
    status: str,
    result: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    with _JOB_LOCK:
        job = _JOB_STORE.get(job_id)
        if not job:
            return
        job["status"] = status
        job["updated_at"] = _now_iso()
        if result is not None:
            job["result"] = _serialize(result)
        if error is not None:
            job["error"] = error


def get_job(job_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    with _JOB_LOCK:
        job = _JOB_STORE.get(job_id)
        if not job or job["user_id"] != user_id:
            return None
        return dict(job)
