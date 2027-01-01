"""Secure, read-only GitHub OAuth & REST API client for Module 3.

Security principles:
- Minimal scopes: ``read:user`` for public repositories only; ``repo`` requested
  ONLY when the user explicitly opts in to private repository analysis.
- Never requests write/delete/admin scopes.
- OAuth state is HMAC-signed, bound to user_id, and expiring (CSRF protection).
- Access tokens are Fernet-encrypted before database storage; never returned
  to the frontend or written to logs in plain text.
- Repository inspection is strictly read-only — untrusted code is never executed.
"""

from __future__ import annotations

import base64
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode, urlparse

import httpx

from backend.core.config import (
    GITHUB_API_BASE_URL,
    GITHUB_CLIENT_ID,
    GITHUB_CLIENT_SECRET,
    GITHUB_MAX_FILES_TO_FETCH,
    GITHUB_MAX_FILE_SIZE_BYTES,
    GITHUB_OAUTH_REDIRECT_URI,
)
from backend.core.crypto import (
    decrypt_secret,
    encrypt_secret,
    generate_oauth_state,
    is_encryption_configured,
    redact_token_preview,
    verify_oauth_state,
)

logger = logging.getLogger("ats_resume_scorer")

_GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
_GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class GitHubIntegrationError(RuntimeError):
    """Base error for GitHub OAuth / API failures."""


class GitHubNotConfiguredError(GitHubIntegrationError):
    """Raised when GitHub OAuth app credentials are missing."""


class GitHubUnauthorizedPrivateRepoError(GitHubIntegrationError):
    """Raised when a private repo is accessed without explicit authorization."""


def is_github_oauth_configured() -> bool:
    return bool(GITHUB_CLIENT_ID.strip() and GITHUB_CLIENT_SECRET.strip())


def parse_github_repo_identifier(repo_full_name: Optional[str] = None, repo_url: Optional[str] = None) -> Tuple[str, str]:
    """Safely extract ``(owner, repo)`` from a GitHub URL or ``owner/repo`` string."""
    candidate = (repo_full_name or "").strip()
    if not candidate and repo_url:
        raw_url = repo_url.strip()
        if not raw_url.startswith(("http://", "https://")):
            raw_url = "https://" + raw_url
        parsed = urlparse(raw_url)
        if parsed.netloc.lower() not in ("github.com", "www.github.com"):
            raise ValueError("Only github.com repository URLs are supported.")
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) < 2:
            raise ValueError("GitHub URL must include both owner and repository name.")
        owner, repo = parts[0], parts[1]
    elif "/" in candidate:
        parts = [p for p in candidate.strip("/").split("/") if p]
        if len(parts) != 2:
            raise ValueError("Repository identifier must be in 'owner/repo' format.")
        owner, repo = parts[0], parts[1]
    else:
        raise ValueError("Provide a valid GitHub repository URL or 'owner/repo' name.")

    if repo.endswith(".git"):
        repo = repo[:-4]
    if not _REPO_SEGMENT_RE.match(owner) or not _REPO_SEGMENT_RE.match(repo):
        raise ValueError("Repository owner or name contains invalid characters.")
    if owner in (".", "..") or repo in (".", ".."):
        raise ValueError("Invalid repository path segment.")
    return owner, repo


def build_oauth_authorize_url(user_id: str, include_private: bool = False) -> Dict[str, Any]:
    """Build a CSRF-protected GitHub OAuth authorization URL."""
    if not is_github_oauth_configured():
        raise GitHubNotConfiguredError(
            "GitHub OAuth is not configured on the server. "
            "Set GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET in .env to enable OAuth."
        )
    if not is_encryption_configured():
        raise GitHubNotConfiguredError(
            "TOKEN_ENCRYPTION_KEY is not configured on the server. "
            "Refusing to start OAuth without secure token encryption."
        )

    # Minimum necessary scopes — never request write/admin/delete scopes.
    # Note: GitHub has no fine-grained classic read-only scope for private repos,
    # so `repo` is requested ONLY when the user explicitly opts into private repos.
    scopes = "read:user repo" if include_private else "read:user"
    state = generate_oauth_state(user_id=user_id, include_private=include_private)
    params = {
        "client_id": GITHUB_CLIENT_ID,
        "redirect_uri": GITHUB_OAUTH_REDIRECT_URI,
        "scope": scopes,
        "state": state,
        "allow_signup": "false",
    }
    return {
        "url": f"{_GITHUB_AUTHORIZE_URL}?{urlencode(params)}",
        "scopes": scopes,
        "private_authorized": bool(include_private),
    }


async def exchange_code_for_token(
    code: str,
    state: str,
    user_id: str,
) -> Dict[str, Any]:
    """Verify OAuth CSRF state, exchange code for access token, and encrypt it."""
    if not is_github_oauth_configured():
        raise GitHubNotConfiguredError(
            "GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET must be set to complete GitHub OAuth."
        )
    _, state_payload = verify_oauth_state(state=state, expected_user_id=user_id)
    include_private = bool(state_payload.get("priv", False))

    async with httpx.AsyncClient(timeout=20.0) as client:
        token_resp = await client.post(
            _GITHUB_TOKEN_URL,
            headers={"Accept": "application/json"},
            data={
                "client_id": GITHUB_CLIENT_ID,
                "client_secret": GITHUB_CLIENT_SECRET,
                "code": code,
                "redirect_uri": GITHUB_OAUTH_REDIRECT_URI,
            },
        )
        token_resp.raise_for_status()
        token_data = token_resp.json()

    access_token = token_data.get("access_token")
    if not access_token:
        err = token_data.get("error_description") or token_data.get("error") or "No token returned"
        raise GitHubIntegrationError(f"GitHub OAuth exchange failed: {err}")

    granted_scopes = str(token_data.get("scope", ""))
    private_granted = include_private and ("repo" in granted_scopes.split(",") or "repo" in granted_scopes.split())

    async with httpx.AsyncClient(timeout=20.0) as client:
        user_resp = await client.get(
            f"{GITHUB_API_BASE_URL.rstrip('/')}/user",
            headers=_gh_headers(access_token),
        )
        user_resp.raise_for_status()
        gh_user = user_resp.json()

    encrypted = encrypt_secret(access_token)
    logger.info(
        "GitHub OAuth connected for user %s (gh=%s, scopes=%s, token=%s)",
        user_id,
        gh_user.get("login"),
        granted_scopes,
        redact_token_preview(access_token),
    )
    return {
        "github_user_id": str(gh_user.get("id", "")),
        "github_username": str(gh_user.get("login", "")),
        "avatar_url": gh_user.get("avatar_url"),
        "encrypted_token": encrypted,
        "scopes": granted_scopes or ("read:user repo" if private_granted else "read:user"),
        "private_authorized": private_granted,
    }


def _gh_headers(access_token: Optional[str] = None) -> Dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ATS-Resume-Intelligence-Analyzer",
    }
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    return headers


def safe_decrypt_token(connection: Optional[Dict[str, Any]]) -> Optional[str]:
    if not connection or not connection.get("encrypted_token"):
        return None
    return decrypt_secret(connection["encrypted_token"])


async def list_user_repositories(
    access_token: str,
    include_private: bool = False,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """List repositories accessible to the authenticated GitHub user (read-only)."""
    params = {
        "sort": "updated",
        "per_page": str(max(1, min(limit, 100))),
        "visibility": "all" if include_private else "public",
        "affiliation": "owner,collaborator",
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(
            f"{GITHUB_API_BASE_URL.rstrip('/')}/user/repos",
            headers=_gh_headers(access_token),
            params=params,
        )
        if resp.status_code == 401:
            raise GitHubIntegrationError("GitHub token expired or revoked. Please reconnect GitHub.")
        if resp.status_code == 403:
            raise GitHubIntegrationError("GitHub API rate limit reached or insufficient scope.")
        resp.raise_for_status()
        repos = resp.json()

    results: List[Dict[str, Any]] = []
    for r in repos:
        is_priv = bool(r.get("private", False))
        if is_priv and not include_private:
            continue
        results.append(
            {
                "full_name": r.get("full_name", ""),
                "name": r.get("name", ""),
                "owner": (r.get("owner") or {}).get("login", ""),
                "description": r.get("description") or "",
                "html_url": r.get("html_url", ""),
                "is_private": is_priv,
                "is_fork": bool(r.get("fork", False)),
                "primary_language": r.get("language"),
                "stars": int(r.get("stargazers_count") or 0),
                "forks": int(r.get("forks_count") or 0),
                "updated_at": r.get("updated_at"),
                "default_branch": r.get("default_branch") or "main",
            }
        )
    return results


async def fetch_repository_snapshot(
    owner: str,
    repo: str,
    access_token: Optional[str] = None,
    allow_private: bool = False,
) -> Dict[str, Any]:
    """Fetch read-only repository metadata, languages, file tree, README, and key text files."""
    base = GITHUB_API_BASE_URL.rstrip("/")
    headers = _gh_headers(access_token)

    async with httpx.AsyncClient(timeout=25.0) as client:
        meta_resp = await client.get(f"{base}/repos/{owner}/{repo}", headers=headers)
        if meta_resp.status_code == 404:
            if not access_token:
                raise GitHubUnauthorizedPrivateRepoError(
                    f"Repository '{owner}/{repo}' was not found or is private. "
                    "Connect GitHub with explicit private-repository authorization to inspect private repos."
                )
            raise GitHubIntegrationError(f"Repository '{owner}/{repo}' not found or inaccessible.")
        if meta_resp.status_code == 403:
            raise GitHubIntegrationError("GitHub API rate limit reached or access forbidden.")
        meta_resp.raise_for_status()
        meta = meta_resp.json()

        if bool(meta.get("private", False)) and not allow_private:
            raise GitHubUnauthorizedPrivateRepoError(
                f"'{owner}/{repo}' is a private repository. Explicit user authorization is required."
            )

        # Languages
        languages: Dict[str, int] = {}
        try:
            lang_resp = await client.get(f"{base}/repos/{owner}/{repo}/languages", headers=headers)
            if lang_resp.status_code == 200 and isinstance(lang_resp.json(), dict):
                languages = lang_resp.json()
        except Exception as exc:
            logger.warning("Could not fetch languages for %s/%s: %s", owner, repo, exc)

        # README
        readme_text = ""
        try:
            readme_resp = await client.get(f"{base}/repos/{owner}/{repo}/readme", headers=headers)
            if readme_resp.status_code == 200:
                payload = readme_resp.json()
                encoded = payload.get("content", "")
                if encoded:
                    readme_text = base64.b64decode(encoded).decode("utf-8", errors="ignore")
        except Exception as exc:
            logger.warning("Could not fetch README for %s/%s: %s", owner, repo, exc)

        # Recursive git tree (read-only)
        default_branch = meta.get("default_branch") or "main"
        tree_entries: List[Dict[str, Any]] = []
        tree_truncated = False
        is_empty = int(meta.get("size") or 0) == 0
        try:
            tree_resp = await client.get(
                f"{base}/repos/{owner}/{repo}/git/trees/{default_branch}",
                headers=headers,
                params={"recursive": "1"},
            )
            if tree_resp.status_code == 409:
                # GitHub returns 409 Conflict for empty repositories
                is_empty = True
            elif tree_resp.status_code == 200:
                tree_json = tree_resp.json()
                tree_entries = tree_json.get("tree", []) or []
                tree_truncated = bool(tree_json.get("truncated", False))
                if not tree_entries:
                    is_empty = True
        except Exception as exc:
            logger.warning("Could not fetch tree for %s/%s: %s", owner, repo, exc)

        # Select dependency manifests & representative source files (capped strictly for safety)
        files_content: Dict[str, str] = {}
        candidates = _select_files_to_read(tree_entries, max_files=GITHUB_MAX_FILES_TO_FETCH)
        for path in candidates:
            try:
                content_resp = await client.get(
                    f"{base}/repos/{owner}/{repo}/contents/{path}",
                    headers=headers,
                    params={"ref": default_branch},
                )
                if content_resp.status_code != 200:
                    continue
                item = content_resp.json()
                if not isinstance(item, dict) or item.get("encoding") != "base64":
                    continue
                size = int(item.get("size") or 0)
                if size > GITHUB_MAX_FILE_SIZE_BYTES:
                    continue
                decoded = base64.b64decode(item.get("content", "")).decode("utf-8", errors="ignore")
                files_content[path] = decoded
            except Exception as exc:
                logger.warning("Skipping file %s in %s/%s: %s", path, owner, repo, exc)

    return {
        "metadata": meta,
        "languages": languages,
        "readme": readme_text,
        "tree": tree_entries,
        "tree_truncated": tree_truncated,
        "is_empty": is_empty,
        "files_content": files_content,
    }


_MANIFEST_FILENAMES = {
    "requirements.txt", "pyproject.toml", "setup.py", "pipfile", "environment.yml",
    "package.json", "pom.xml", "build.gradle", "build.gradle.kts", "go.mod",
    "cargo.toml", "composer.json", "gemfile", "dockerfile", "docker-compose.yml",
    "docker-compose.yaml",
}

_SOURCE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs", ".rb",
    ".php", ".cs", ".cpp", ".c", ".h", ".sql", ".ipynb", ".kt", ".swift",
}

_SKIP_PATH_PARTS = {
    "node_modules", "vendor", "dist", "build", "__pycache__", ".venv", "venv",
    "target", ".next", "coverage", ".git", "migrations", "bower_components",
}


def _is_generated_or_vendored(path: str) -> bool:
    parts = {p.lower() for p in path.split("/")}
    if parts & _SKIP_PATH_PARTS:
        return True
    name = path.rsplit("/", 1)[-1].lower()
    return name.endswith((".min.js", ".min.css", ".bundle.js", ".lock", ".map")) or name in {
        "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "cargo.lock",
    }


def _select_files_to_read(tree_entries: List[Dict[str, Any]], max_files: int = 20) -> List[str]:
    manifests: List[str] = []
    sources: List[str] = []
    tests: List[str] = []

    for entry in tree_entries:
        if entry.get("type") != "blob":
            continue
        path = str(entry.get("path", ""))
        if not path or _is_generated_or_vendored(path):
            continue
        size = int(entry.get("size") or 0)
        if size > GITHUB_MAX_FILE_SIZE_BYTES:
            continue

        filename = path.rsplit("/", 1)[-1].lower()
        if filename in _MANIFEST_FILENAMES:
            manifests.append(path)
            continue

        ext = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""
        if ext not in _SOURCE_EXTENSIONS:
            continue

        lower_path = path.lower()
        if "test" in lower_path or lower_path.startswith("spec/"):
            tests.append(path)
        else:
            sources.append(path)

    # Prioritize manifests first, then representative source files, then a couple of test files
    ordered: List[str] = []
    ordered.extend(manifests[:8])
    remaining = max(0, max_files - len(ordered))
    test_budget = min(len(tests), 2 if remaining >= 4 else 0)
    src_budget = max(0, remaining - test_budget)
    ordered.extend(sources[:src_budget])
    ordered.extend(tests[:test_budget])
    return ordered[:max_files]
