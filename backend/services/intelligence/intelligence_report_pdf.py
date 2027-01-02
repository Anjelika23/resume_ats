"""PDF export for the AI Resume Intelligence Layer.

Reuses the existing Jinja2 + WeasyPrint pipeline (``backend.services.pdf_export``).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict

from jinja2 import Environment, FileSystemLoader

from backend.services.pdf_export import generate_combined_pdf

_TEMPLATE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "templates", "intelligence"
)
_env = Environment(loader=FileSystemLoader(_TEMPLATE_DIR), autoescape=True)


def render_intelligence_html(report_type: str, payload: Dict[str, Any]) -> str:
    """Render HTML for any intelligence module or unified report."""
    generated = datetime.now(timezone.utc).strftime("%B %d, %Y at %H:%M UTC")
    template = _env.get_template("report.html")

    if report_type == "reality_check":
        context = {"title": "Resume Reality Check Report", "reality_check": payload}
    elif report_type == "hidden_potential":
        context = {"title": "Hidden Potential Detector Report", "hidden_potential": payload}
    elif report_type == "project_authenticity":
        projects = payload if isinstance(payload, list) else [payload]
        context = {"title": "Project Authenticity Analysis Report", "project_authenticity": projects}
    else:
        context = {
            "title": "Unified AI Resume Intelligence Report",
            "filename": payload.get("filename"),
            "reality_check": payload.get("reality_check"),
            "hidden_potential": payload.get("hidden_potential"),
            "project_authenticity": payload.get("project_authenticity") or [],
            "key_recommendations": payload.get("key_recommendations") or [],
            "confidence_and_limitations": payload.get("confidence_and_limitations") or [],
        }

    context["generated_at"] = generated
    return template.render(**context)


def generate_intelligence_pdf(report_type: str, payload: Dict[str, Any]) -> bytes:
    html = render_intelligence_html(report_type, payload)
    return generate_combined_pdf({"intelligence_report": html})
