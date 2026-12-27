import io
import logging

logger = logging.getLogger('ats_resume_scorer')

_WEASYPRINT_ERROR = None
try:
    from weasyprint import HTML, CSS
    WEASYPRINT_INSTALLED = True
except (ImportError, OSError) as exc:
    WEASYPRINT_INSTALLED = False
    _WEASYPRINT_ERROR = str(exc)
    logger.warning("WeasyPrint unavailable (PDF export disabled): %s", exc)

def generate_combined_pdf(html_docs: dict[str, str]) -> bytes:
    if not WEASYPRINT_INSTALLED:
        raise ImportError(
            "WeasyPrint system libraries are not available on this machine — "
            "PDF export is temporarily disabled. Install GTK/Pango runtime for Windows "
            f"to enable PDF export. Details: {_WEASYPRINT_ERROR}"
        )
        
    documents = []
    
    # Render all 3 HTML strings to WeasyPrint Document objects
    for name, html_str in html_docs.items():
        doc = HTML(string=html_str).render()
        documents.append(doc)
    
    # Merge them into the first document
    first_doc = documents[0]
    for other_doc in documents[1:]:
        for page in other_doc.pages:
            first_doc.pages.append(page)
            
    # Write combined PDF bytes
    pdf_bytes = first_doc.write_pdf()
    return pdf_bytes
