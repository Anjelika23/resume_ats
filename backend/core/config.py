import os
from pathlib import Path

# Load .env from the project root (two levels up from this file) explicitly —
# load_dotenv() with no args relies on caller-frame inspection that can fail
# silently under uvicorn reload, leaving env vars unset.
try:
    from dotenv import load_dotenv
    _ENV_PATH = Path(__file__).resolve().parents[2] / '.env'
    load_dotenv(_ENV_PATH)
except ImportError:
    pass

#api metadata
APP_TITLE='ATS RESUME ANALYZER API'
APP_VERSION='1.0.0'
APP_DESCRIPTION='analyse resumes against job description using nlp + ml'

ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    'https://appapppy-ktwxupi73vqhjzweksze9d.streamlit.app'
]  

#file 
MAX_FILE_SIZE_MB=5
MAX_FILE_SIZE_BYTES=MAX_FILE_SIZE_MB*1024*1024

#Supported MIME types and their short names
SUPPORTED_MIME_TYPES = {
    'application/pdf': 'pdf',
    'application/msword': 'doc',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
}

SUPPORTED_EXTENSIONS = {'.pdf', '.doc', '.docx'}

SPACY_MODEL_PRIMARY="en_core_web_md" #better accuracy
SPACY_MODEL_SECONDARY="en_core_web_sm"
SENTENCE_TRANSFORMER_MODEL = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")

# Score component weights — this is business logic treated as config
SCORE_WEIGHTS = {
    "formatting": 20, "keywords": 25, "content": 25,
    "skill_validation": 15, "ats_compatibility": 15,
}

# Configurable Resume Reality Check evidence score weights (must sum to 100)
REALITY_CHECK_DEFAULT_WEIGHTS = {
    "evidence_relevance": float(os.getenv("RC_WEIGHT_RELEVANCE", "25")),
    "task_specificity": float(os.getenv("RC_WEIGHT_SPECIFICITY", "20")),
    "practical_application": float(os.getenv("RC_WEIGHT_PRACTICAL", "25")),
    "context_depth": float(os.getenv("RC_WEIGHT_CONTEXT", "15")),
    "cross_section_consistency": float(os.getenv("RC_WEIGHT_CONSISTENCY", "15")),
}

JD_KEYWORD_WEIGHT=0.6
JD_SEMANTIC_WEIGHT=0.4


SUPABASE_URL             = os.getenv('SUPABASE_URL', '')
# Modern Supabase keys (preferred); falls back to legacy service_role / anon names
SUPABASE_SECRET_KEY      = os.getenv('SUPABASE_SECRET_KEY', '') or os.getenv('SUPABASE_KEY', '')
SUPABASE_PUBLISHABLE_KEY = os.getenv('SUPABASE_PUBLISHABLE_KEY', '') or os.getenv('SUPABASE_ANON_KEY', '')
# Backwards-compatible aliases used across existing modules
SUPABASE_KEY             = SUPABASE_SECRET_KEY
SUPABASE_ANON_KEY        = SUPABASE_PUBLISHABLE_KEY
SUPABASE_JWT_SECRET      = os.getenv('SUPABASE_JWT_SECRET', '')   # only needed for legacy HS256 JWT verification
GROQ_API_KEY             = os.getenv('GROQ_API_KEY', '')

# ── AI Resume Intelligence Layer configuration ──
GITHUB_CLIENT_ID           = os.getenv('GITHUB_CLIENT_ID', '')
GITHUB_CLIENT_SECRET       = os.getenv('GITHUB_CLIENT_SECRET', '')
GITHUB_OAUTH_REDIRECT_URI  = os.getenv('GITHUB_OAUTH_REDIRECT_URI', 'http://localhost:8501')
GITHUB_API_BASE_URL        = os.getenv('GITHUB_API_BASE_URL', 'https://api.github.com')
GITHUB_MAX_FILES_TO_FETCH  = int(os.getenv('GITHUB_MAX_FILES_TO_FETCH', '20'))
GITHUB_MAX_FILE_SIZE_BYTES = int(os.getenv('GITHUB_MAX_FILE_SIZE_BYTES', '100000'))

# Fernet key (or passphrase derived via SHA-256) used to encrypt GitHub OAuth tokens at rest
TOKEN_ENCRYPTION_KEY       = os.getenv('TOKEN_ENCRYPTION_KEY', '')
# HMAC secret for signing GitHub OAuth CSRF state tokens (falls back to TOKEN_ENCRYPTION_KEY or SUPABASE_JWT_SECRET)
OAUTH_STATE_SECRET         = os.getenv('OAUTH_STATE_SECRET', '') or TOKEN_ENCRYPTION_KEY or SUPABASE_JWT_SECRET

# Rate limit for AI Intelligence endpoints (requests per minute per user)
INTELLIGENCE_RATE_LIMIT_PER_MIN = int(os.getenv('INTELLIGENCE_RATE_LIMIT_PER_MIN', '30'))
# Optional local dev flag; keep false in production
ALLOW_LOCAL_ORIGIN_CORS    = os.getenv('ALLOW_LOCAL_ORIGIN_CORS', 'true').lower() == 'true'
if ALLOW_LOCAL_ORIGIN_CORS:
    ALLOWED_ORIGINS = ALLOWED_ORIGINS + [
        'http://localhost:8501',
        'http://127.0.0.1:8501',
    ]


