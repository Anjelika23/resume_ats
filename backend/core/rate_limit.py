"""Lightweight per-user sliding-window rate limiter for FastAPI endpoints."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict

from fastapi import Depends, HTTPException, status

from backend.api.auth import get_current_user
from backend.core.config import INTELLIGENCE_RATE_LIMIT_PER_MIN


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window rate limiter (thread-safe)."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60):
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._buckets[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


intelligence_rate_limiter = SlidingWindowRateLimiter(
    max_requests=INTELLIGENCE_RATE_LIMIT_PER_MIN,
    window_seconds=60,
)


def enforce_intelligence_rate_limit(user_id: str = Depends(get_current_user)) -> str:
    """FastAPI dependency that verifies auth and applies per-user rate limiting."""
    allowed, retry_after = intelligence_rate_limiter.check(user_id)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Rate limit exceeded ({intelligence_rate_limiter.max_requests} requests/min). "
                f"Please wait {retry_after}s and try again."
            ),
            headers={"Retry-After": str(retry_after)},
        )
    return user_id
