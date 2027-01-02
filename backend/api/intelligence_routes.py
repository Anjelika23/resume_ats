"""FastAPI routes for the AI Resume Intelligence Layer.

Reuses existing authentication (``backend.api.auth.get_current_user``),
resume parsing (``backend.services.resume_parser.parse_resume_file`` &
``backend.services.groq_parser.parse_resume``), embedder
(``request.app.state.embedder``), and Supabase DB configuration.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response

from backend.core.config import GROQ_API_KEY, SUPABASE_KEY, SUPABASE_URL
from backend.core.crypto import InvalidOAuthStateError, is_encryption_configured
from backend.core.rate_limit import enforce_intelligence_rate_limit
from backend.database import intelligence_db
from backend.services.intelligence.github_service import (
    GitHubIntegrationError,
    GitHubNotConfiguredError,
    GitHubUnauthorizedPrivateRepoError,
    build_oauth_authorize_url,
    exchange_code_for_token,
    fetch_repository_snapshot,
    is_github_oauth_configured,
    list_user_repositories,
    parse_github_repo_identifier,
    safe_decrypt_token,
)
from backend.services.intelligence.hidden_potential import run_hidden_potential
from backend.services.intelligence.intelligence_report_pdf import generate_intelligence_pdf
from backend.services.intelligence.project_authenticity import analyze_repository_snapshot
from backend.services.intelligence.reality_check import run_reality_check
from backend.services.intelligence.role_taxonomy import list_target_roles
from backend.services.intelligence.schemas import (
    GitHubCallbackRequest,
    HiddenPotentialRequest,
    IntelligenceJSONRequest,
    IntelligencePDFRequest,
    ProjectAnalysisRequest,
    UnifiedReportRequest,
)
from backend.services.intelligence.shared_engine import build_shared_resume_context
from backend.services.intelligence.unified_report import build_unified_report

logger = logging.getLogger("ats_resume_scorer")

router = APIRouter(prefix="/api/v1/intelligence", tags=["AI Resume Intelligence"])


def _get_embedder(request: Request) -> Any:
    return getattr(request.app.state, "embedder", None)


async def _load_parsed_resume_from_history(analysis_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    from backend.database.supabase_db import get_user_history

    history = await get_user_history(user_id)
    entry = next((item for item in history if str(item.get("id")) == str(analysis_id)), None)
    if not entry:
        return None
    result = entry.get("analysis_result") or {}
    if isinstance(result.get("parsed_resume"), dict):
        return result["parsed_resume"]
    # Fallback for older analyses saved before parsed_resume was stored
    return {
        "skills": result.get("skills", []),
        "experience": [],
        "projects": [],
        "education": [],
        "certifications": [],
        "professional_summary": "",
    }


def _resolve_resume_payload(
    parsed_resume: Dict[str, Any],
    resume_text: str,
) -> tuple[Dict[str, Any], str]:
    """Validate/ensure at least parsed_resume or resume_text is provided."""
    has_parsed = isinstance(parsed_resume, dict) and any(
        bool(parsed_resume.get(k)) for k in ("skills", "experience", "projects", "education", "certifications", "professional_summary")
    )
    if not has_parsed and not (resume_text or "").strip():
        raise HTTPException(
            status_code=422,
            detail="Provide parsed_resume data, resume_text, or a valid analysis_id.",
        )
    return parsed_resume or {}, resume_text or ""


# ── Configuration status & role catalog ──

@router.get("/config-status")
async def config_status(user_id: str = Depends(enforce_intelligence_rate_limit)):
    """Return non-secret capability flags so the UI can explain setup cleanly."""
    conn = await intelligence_db.get_github_connection(user_id)
    return {
        "groq_configured": bool(GROQ_API_KEY),
        "supabase_configured": bool(SUPABASE_URL and SUPABASE_KEY),
        "github_oauth_configured": is_github_oauth_configured(),
        "token_encryption_configured": is_encryption_configured(),
        "github_connected": bool(conn),
        "github_username": conn.get("github_username") if conn else None,
        "github_private_authorized": bool(conn.get("private_authorized")) if conn else False,
        "disclaimer": (
            "Missing external API keys degrade gracefully to deterministic analysis "
            "or display clear setup instructions without fabricating results."
        ),
    }


@router.get("/roles")
async def get_supported_roles(user_id: str = Depends(enforce_intelligence_rate_limit)):
    return {"roles": list_target_roles()}


# ── Resume parsing helper endpoint (reuses existing resume_parser + groq_parser) ──

@router.post("/parse-resume")
async def parse_resume_for_intelligence(
    resume: UploadFile = File(..., description="Resume file — PDF or DOCX, max 5 MB"),
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    from backend.services.groq_parser import parse_resume
    from backend.services.resume_parser import parse_resume_file

    try:
        file_bytes = await resume.read()
        filename = resume.filename or "resume"
        resume_text, metadata = parse_resume_file(file_bytes, filename)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not read resume file: {exc}")

    parsed: Dict[str, Any] = {}
    warnings: List[str] = []
    if GROQ_API_KEY:
        try:
            parsed = parse_resume(resume_text)
        except Exception as exc:
            logger.warning("Groq parse failed for intelligence upload: %s", exc)
            warnings.append(f"LLM structured parsing unavailable ({exc}); raw text will be used.")
    else:
        warnings.append("GROQ_API_KEY is not configured; using raw resume text fallback.")

    return {
        "filename": metadata.get("filename", filename),
        "resume_text": resume_text,
        "parsed_resume": parsed,
        "warnings": warnings,
    }


# ── Module 1: Resume Reality Check ──

async def _execute_reality_check_job(
    job_id: str,
    user_id: str,
    payload: IntelligenceJSONRequest,
    embedder: Any,
) -> None:
    intelligence_db.update_job(job_id, "running")
    try:
        report = run_reality_check(
            parsed_resume=payload.parsed_resume,
            resume_text=payload.resume_text,
            embedder=embedder,
            weights=payload.weights,
            use_llm=payload.use_llm,
        )
        data = report.model_dump()
        ctx = build_shared_resume_context(payload.parsed_resume, payload.resume_text)
        ev_id = await intelligence_db.save_resume_evidence(
            user_id=user_id,
            filename=payload.filename,
            resume_hash=ctx.resume_hash,
            structured_data=ctx.model_dump(exclude={"raw_text"}),
            analysis_id=payload.analysis_id,
        )
        await intelligence_db.save_reality_check_records(user_id, ev_id, data)
        await intelligence_db.save_intelligence_history(
            user_id=user_id,
            module="reality_check",
            summary=data["summary"],
            result=data,
            filename=payload.filename,
            analysis_id=payload.analysis_id,
        )
        intelligence_db.update_job(job_id, "completed", result=data)
    except Exception as exc:
        logger.error("Async reality check job %s failed: %s", job_id, exc)
        intelligence_db.update_job(job_id, "failed", error=str(exc))


@router.post("/reality-check")
async def reality_check_endpoint(
    payload: IntelligenceJSONRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    parsed = payload.parsed_resume
    if not parsed and payload.analysis_id:
        loaded = await _load_parsed_resume_from_history(payload.analysis_id, user_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail="Referenced analysis_id not found for this user.")
        parsed = loaded

    parsed, resume_text = _resolve_resume_payload(parsed, payload.resume_text)
    resolved_payload = payload.model_copy(update={"parsed_resume": parsed, "resume_text": resume_text})
    embedder = _get_embedder(request)

    if payload.run_async:
        job = intelligence_db.create_job(user_id, "reality_check")
        background_tasks.add_task(
            _execute_reality_check_job,
            job["job_id"],
            user_id,
            resolved_payload,
            embedder,
        )
        return {"job_id": job["job_id"], "status": "pending", "module": "reality_check"}

    try:
        report = run_reality_check(
            parsed_resume=parsed,
            resume_text=resume_text,
            embedder=embedder,
            weights=payload.weights,
            use_llm=payload.use_llm,
        )
    except Exception as exc:
        logger.error("Reality check failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Resume Reality Check failed: {exc}")

    data = report.model_dump()
    try:
        ctx = build_shared_resume_context(parsed, resume_text)
        ev_id = await intelligence_db.save_resume_evidence(
            user_id=user_id,
            filename=payload.filename,
            resume_hash=ctx.resume_hash,
            structured_data=ctx.model_dump(exclude={"raw_text"}),
            analysis_id=payload.analysis_id,
        )
        await intelligence_db.save_reality_check_records(user_id, ev_id, data)
        await intelligence_db.save_intelligence_history(
            user_id=user_id,
            module="reality_check",
            summary=data["summary"],
            result=data,
            filename=payload.filename,
            analysis_id=payload.analysis_id,
        )
    except Exception as exc:
        logger.warning("Non-blocking reality check DB save failed: %s", exc)

    return data


# ── Module 2: Hidden Potential Detector ──

async def _execute_hidden_potential_job(
    job_id: str,
    user_id: str,
    payload: HiddenPotentialRequest,
    embedder: Any,
) -> None:
    intelligence_db.update_job(job_id, "running")
    try:
        report = run_hidden_potential(
            parsed_resume=payload.parsed_resume,
            resume_text=payload.resume_text,
            target_role=payload.target_role,
            job_description=payload.job_description,
            embedder=embedder,
            use_llm=payload.use_llm,
        )
        data = report.model_dump()
        ctx = build_shared_resume_context(payload.parsed_resume, payload.resume_text)
        ev_id = await intelligence_db.save_resume_evidence(
            user_id=user_id,
            filename=payload.filename,
            resume_hash=ctx.resume_hash,
            structured_data=ctx.model_dump(exclude={"raw_text"}),
            analysis_id=payload.analysis_id,
        )
        await intelligence_db.save_hidden_potential_record(user_id, ev_id, data)
        await intelligence_db.save_intelligence_history(
            user_id=user_id,
            module="hidden_potential",
            summary={
                "target_role": data.get("target_role"),
                "hidden_count": len(data.get("hidden_capabilities", [])),
                "transferable_count": len(data.get("transferable_skills", [])),
                "fit_indicator_pct": (data.get("role_match") or {}).get("fit_indicator_pct", 0),
            },
            result=data,
            filename=payload.filename,
            target_role=data.get("target_role"),
            analysis_id=payload.analysis_id,
        )
        intelligence_db.update_job(job_id, "completed", result=data)
    except Exception as exc:
        logger.error("Async hidden potential job %s failed: %s", job_id, exc)
        intelligence_db.update_job(job_id, "failed", error=str(exc))


@router.post("/hidden-potential")
async def hidden_potential_endpoint(
    payload: HiddenPotentialRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    parsed = payload.parsed_resume
    if not parsed and payload.analysis_id:
        loaded = await _load_parsed_resume_from_history(payload.analysis_id, user_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail="Referenced analysis_id not found for this user.")
        parsed = loaded

    parsed, resume_text = _resolve_resume_payload(parsed, payload.resume_text)
    resolved_payload = payload.model_copy(update={"parsed_resume": parsed, "resume_text": resume_text})
    embedder = _get_embedder(request)

    if payload.run_async:
        job = intelligence_db.create_job(user_id, "hidden_potential")
        background_tasks.add_task(
            _execute_hidden_potential_job,
            job["job_id"],
            user_id,
            resolved_payload,
            embedder,
        )
        return {"job_id": job["job_id"], "status": "pending", "module": "hidden_potential"}

    try:
        report = run_hidden_potential(
            parsed_resume=parsed,
            resume_text=resume_text,
            target_role=payload.target_role,
            job_description=payload.job_description,
            embedder=embedder,
            use_llm=payload.use_llm,
        )
    except Exception as exc:
        logger.error("Hidden potential analysis failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Hidden Potential analysis failed: {exc}")

    data = report.model_dump()
    try:
        ctx = build_shared_resume_context(parsed, resume_text)
        ev_id = await intelligence_db.save_resume_evidence(
            user_id=user_id,
            filename=payload.filename,
            resume_hash=ctx.resume_hash,
            structured_data=ctx.model_dump(exclude={"raw_text"}),
            analysis_id=payload.analysis_id,
        )
        await intelligence_db.save_hidden_potential_record(user_id, ev_id, data)
        await intelligence_db.save_intelligence_history(
            user_id=user_id,
            module="hidden_potential",
            summary={
                "target_role": data.get("target_role"),
                "hidden_count": len(data.get("hidden_capabilities", [])),
                "transferable_count": len(data.get("transferable_skills", [])),
                "fit_indicator_pct": (data.get("role_match") or {}).get("fit_indicator_pct", 0),
            },
            result=data,
            filename=payload.filename,
            target_role=data.get("target_role"),
            analysis_id=payload.analysis_id,
        )
    except Exception as exc:
        logger.warning("Non-blocking hidden potential DB save failed: %s", exc)

    return data


# ── Module 3: GitHub OAuth & Repository Analyzer ──

@router.get("/github/oauth/url")
async def github_oauth_url(
    include_private: bool = Query(False, description="Request private repo read access explicitly"),
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    try:
        return build_oauth_authorize_url(user_id=user_id, include_private=include_private)
    except GitHubNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not start GitHub OAuth: {exc}")


@router.post("/github/oauth/callback")
async def github_oauth_callback(
    payload: GitHubCallbackRequest,
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    try:
        conn_data = await exchange_code_for_token(
            code=payload.code,
            state=payload.state,
            user_id=user_id,
        )
    except InvalidOAuthStateError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except GitHubNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except GitHubIntegrationError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    saved = await intelligence_db.save_github_connection(user_id=user_id, **conn_data)
    if saved is None and intelligence_db.is_db_configured():
        raise HTTPException(status_code=500, detail="Failed to store encrypted GitHub connection.")

    return {
        "connected": True,
        "github_username": conn_data["github_username"],
        "avatar_url": conn_data["avatar_url"],
        "scopes": conn_data["scopes"],
        "private_authorized": conn_data["private_authorized"],
        "persisted": saved is not None,
    }


@router.get("/github/status")
async def github_status(user_id: str = Depends(enforce_intelligence_rate_limit)):
    conn = await intelligence_db.get_github_connection(user_id)
    if not conn:
        return {
            "connected": False,
            "oauth_configured": is_github_oauth_configured(),
            "encryption_configured": is_encryption_configured(),
        }
    return {
        "connected": True,
        "github_username": conn.get("github_username"),
        "avatar_url": conn.get("avatar_url"),
        "scopes": conn.get("scopes"),
        "private_authorized": bool(conn.get("private_authorized")),
        "connected_at": conn.get("connected_at"),
        "oauth_configured": is_github_oauth_configured(),
        "encryption_configured": is_encryption_configured(),
    }


@router.delete("/github/disconnect")
async def github_disconnect(user_id: str = Depends(enforce_intelligence_rate_limit)):
    await intelligence_db.delete_github_connection(user_id)
    return {"connected": False, "status": "disconnected"}


@router.get("/github/repos")
async def github_repos(
    include_private: bool = Query(False),
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    conn = await intelligence_db.get_github_connection(user_id)
    if not conn:
        raise HTTPException(status_code=401, detail="Connect your GitHub account first.")

    if include_private and not conn.get("private_authorized"):
        raise HTTPException(
            status_code=403,
            detail="Private repository access was not authorized during GitHub OAuth. Reconnect with private access enabled.",
        )

    try:
        token = safe_decrypt_token(conn)
        if not token:
            raise HTTPException(status_code=401, detail="Stored GitHub authorization is unavailable.")
        repos = await list_user_repositories(access_token=token, include_private=include_private)
        return {"repos": repos, "private_included": include_private}
    except GitHubIntegrationError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


async def _run_project_analysis(
    user_id: str,
    payload: ProjectAnalysisRequest,
) -> Dict[str, Any]:
    owner, repo = parse_github_repo_identifier(
        repo_full_name=payload.repo_full_name,
        repo_url=payload.repo_url,
    )

    access_token: Optional[str] = None
    allow_private = False
    conn = await intelligence_db.get_github_connection(user_id)
    if conn:
        try:
            access_token = safe_decrypt_token(conn)
            allow_private = bool(payload.allow_private and conn.get("private_authorized"))
        except Exception as exc:
            logger.warning("Could not decrypt stored GitHub token for user %s: %s", user_id, exc)
    elif payload.allow_private:
        raise GitHubUnauthorizedPrivateRepoError(
            "Private repository analysis requires connecting GitHub with explicit private authorization."
        )

    snapshot = await fetch_repository_snapshot(
        owner=owner,
        repo=repo,
        access_token=access_token,
        allow_private=allow_private,
    )
    report = analyze_repository_snapshot(
        snapshot=snapshot,
        project_title=payload.project_title or repo,
        resume_claim=payload.resume_claim,
        claimed_technologies=payload.claimed_technologies,
        use_llm=payload.use_llm,
    )
    data = report.model_dump()

    try:
        await intelligence_db.save_repository_analysis(user_id=user_id, report=data)
        await intelligence_db.save_intelligence_history(
            user_id=user_id,
            module="project_authenticity",
            summary={
                "repo_full_name": data["repository_overview"]["full_name"],
                "consistency_status": data["consistency_report"]["overall_status"],
                "documentation_quality": data["documentation_analysis"]["quality_label"],
                "has_tests": data["structure_analysis"]["has_tests"],
            },
            result=data,
            repo_full_name=data["repository_overview"]["full_name"],
            analysis_id=payload.analysis_id,
        )
    except Exception as exc:
        logger.warning("Non-blocking project authenticity DB save failed: %s", exc)

    return data


async def _execute_project_job(job_id: str, user_id: str, payload: ProjectAnalysisRequest) -> None:
    intelligence_db.update_job(job_id, "running")
    try:
        data = await _run_project_analysis(user_id, payload)
        intelligence_db.update_job(job_id, "completed", result=data)
    except Exception as exc:
        logger.error("Async project analysis job %s failed: %s", job_id, exc)
        intelligence_db.update_job(job_id, "failed", error=str(exc))


@router.post("/project-authenticity")
async def project_authenticity_endpoint(
    payload: ProjectAnalysisRequest,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    try:
        # Validate identifier eagerly
        parse_github_repo_identifier(payload.repo_full_name, payload.repo_url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if payload.run_async:
        job = intelligence_db.create_job(user_id, "project_authenticity")
        background_tasks.add_task(_execute_project_job, job["job_id"], user_id, payload)
        return {"job_id": job["job_id"], "status": "pending", "module": "project_authenticity"}

    try:
        return await _run_project_analysis(user_id, payload)
    except GitHubUnauthorizedPrivateRepoError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except GitHubIntegrationError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error("Project authenticity analysis failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Project analysis failed: {exc}")


# ── Unified report, PDF export, jobs & history ──

@router.post("/unified-report")
async def unified_report_endpoint(
    payload: UnifiedReportRequest,
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    if not any([payload.reality_check, payload.hidden_potential, payload.project_authenticity]):
        raise HTTPException(
            status_code=422,
            detail="Run at least one intelligence module before building a unified report.",
        )
    try:
        report = build_unified_report(
            filename=payload.filename,
            reality_check=payload.reality_check,
            hidden_potential=payload.hidden_potential,
            project_authenticity=payload.project_authenticity,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid report payload: {exc}")

    data = report.model_dump()
    try:
        await intelligence_db.save_intelligence_history(
            user_id=user_id,
            module="unified_report",
            summary={
                "has_reality_check": bool(payload.reality_check),
                "has_hidden_potential": bool(payload.hidden_potential),
                "project_count": len(payload.project_authenticity or []),
            },
            result=data,
            filename=payload.filename,
        )
    except Exception as exc:
        logger.warning("Non-blocking unified report save failed: %s", exc)

    return data


@router.post("/export-pdf")
async def export_intelligence_pdf(
    payload: IntelligencePDFRequest,
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    try:
        pdf_bytes = generate_intelligence_pdf(payload.report_type, payload.payload)
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.error("Intelligence PDF generation failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to generate PDF: {exc}")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="ai_intelligence_{payload.report_type}.pdf"'
        },
    )


@router.get("/jobs/{job_id}")
async def get_job_status(
    job_id: str,
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    job = intelligence_db.get_job(job_id, user_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or not owned by this user.")
    return job


@router.get("/history")
async def get_intelligence_history_endpoint(
    module: Optional[str] = Query(None),
    limit: int = Query(30, ge=1, le=100),
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    rows = await intelligence_db.get_intelligence_history(user_id=user_id, module=module, limit=limit)
    return {"history": rows}


@router.delete("/history/{entry_id}")
async def delete_intelligence_history_endpoint(
    entry_id: str,
    user_id: str = Depends(enforce_intelligence_rate_limit),
):
    deleted = await intelligence_db.delete_intelligence_history(entry_id=entry_id, user_id=user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="History entry not found or database not configured.")
    return {"status": "deleted", "id": entry_id}
