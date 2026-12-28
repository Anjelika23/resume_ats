"""Encryption & signed-state helpers for the AI Resume Intelligence Layer.

Never stores OAuth access tokens in plain text. Uses Fernet symmetric
encryption (provided by ``cryptography``, already bundled with PyJWT[crypto]).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Dict, Optional, Tuple

from backend.core.config import OAUTH_STATE_SECRET, TOKEN_ENCRYPTION_KEY

try:
    from cryptography.fernet import Fernet, InvalidToken

    CRYPTO_AVAILABLE = True
except ImportError:  # pragma: no cover - surfaced explicitly to callers
    Fernet = None  # type: ignore[assignment]
    InvalidToken = Exception  # type: ignore[assignment,misc]
    CRYPTO_AVAILABLE = False


class EncryptionNotConfiguredError(RuntimeError):
    """Raised when token encryption is requested without a valid key."""


class InvalidOAuthStateError(ValueError):
    """Raised when a GitHub OAuth state parameter fails verification."""


def _derive_fernet_key(raw_key: str) -> bytes:
    """Accept either a valid 32-byte urlsafe base64 Fernet key or derive one via SHA-256."""
    stripped = raw_key.strip()
    try:
        decoded = base64.urlsafe_b64decode(stripped.encode("ascii"))
        if len(decoded) == 32:
            return stripped.encode("ascii")
    except Exception:
        pass
    digest = hashlib.sha256(stripped.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest)


def is_encryption_configured() -> bool:
    return CRYPTO_AVAILABLE and bool((TOKEN_ENCRYPTION_KEY or "").strip())


def encrypt_secret(plaintext: str, key_override: Optional[str] = None) -> str:
    """Encrypt a sensitive token string using Fernet. Never returns plaintext."""
    if not plaintext:
        raise ValueError("Cannot encrypt an empty secret.")
    raw_key = key_override if key_override is not None else TOKEN_ENCRYPTION_KEY
    if not CRYPTO_AVAILABLE:
        raise EncryptionNotConfiguredError(
            "The 'cryptography' package is required to encrypt GitHub tokens. "
            "Install dependencies from requirements.txt."
        )
    if not raw_key or not raw_key.strip():
        raise EncryptionNotConfiguredError(
            "TOKEN_ENCRYPTION_KEY is not configured. Refusing to store OAuth tokens in plain text."
        )
    fernet = Fernet(_derive_fernet_key(raw_key))
    return fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(ciphertext: str, key_override: Optional[str] = None) -> str:
    """Decrypt a Fernet-encrypted token string."""
    if not ciphertext:
        raise ValueError("Cannot decrypt an empty value.")
    raw_key = key_override if key_override is not None else TOKEN_ENCRYPTION_KEY
    if not CRYPTO_AVAILABLE:
        raise EncryptionNotConfiguredError(
            "The 'cryptography' package is required to decrypt GitHub tokens."
        )
    if not raw_key or not raw_key.strip():
        raise EncryptionNotConfiguredError(
            "TOKEN_ENCRYPTION_KEY is not configured."
        )
    fernet = Fernet(_derive_fernet_key(raw_key))
    try:
        return fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("Stored token could not be decrypted with the current key.") from exc


def generate_oauth_state(
    user_id: str,
    include_private: bool = False,
    ttl_seconds: int = 600,
    secret_override: Optional[str] = None,
) -> str:
    """Create an HMAC-SHA256 signed, expiring OAuth CSRF state parameter."""
    secret = (secret_override if secret_override is not None else OAUTH_STATE_SECRET).strip()
    if not secret:
        raise EncryptionNotConfiguredError(
            "OAUTH_STATE_SECRET (or TOKEN_ENCRYPTION_KEY / SUPABASE_JWT_SECRET) is required for GitHub OAuth."
        )
    payload = {
        "uid": user_id,
        "priv": bool(include_private),
        "nonce": secrets.token_urlsafe(12),
        "exp": int(time.time()) + int(ttl_seconds),
    }
    raw = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).decode("ascii").rstrip("=")
    sig = hmac.new(secret.encode("utf-8"), raw.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def verify_oauth_state(
    state: str,
    expected_user_id: str,
    secret_override: Optional[str] = None,
) -> Tuple[bool, Dict]:
    """Verify HMAC signature, expiry, and user binding for an OAuth state token."""
    secret = (secret_override if secret_override is not None else OAUTH_STATE_SECRET).strip()
    if not secret:
        raise EncryptionNotConfiguredError("OAUTH_STATE_SECRET is not configured.")
    if not state or "." not in state:
        raise InvalidOAuthStateError("Malformed OAuth state parameter.")

    raw, provided_sig = state.rsplit(".", 1)
    expected_sig = hmac.new(
        secret.encode("utf-8"), raw.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise InvalidOAuthStateError("Invalid OAuth state signature.")

    padded = raw + "=" * (-len(raw) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise InvalidOAuthStateError("Could not decode OAuth state payload.") from exc

    if int(payload.get("exp", 0)) < int(time.time()):
        raise InvalidOAuthStateError("OAuth state has expired. Please reconnect GitHub.")

    if payload.get("uid") != expected_user_id:
        raise InvalidOAuthStateError("OAuth state does not belong to the signed-in user.")

    return True, payload


def redact_token_preview(token: str) -> str:
    """Safe masked preview for logs only — never exposes token material."""
    if not token:
        return "<empty>"
    if len(token) <= 8:
        return "***"
    return f"{token[:4]}...{token[-2:]}"
