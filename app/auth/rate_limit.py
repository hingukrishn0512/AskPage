"""Thread-safe in-memory sliding-window rate limiter shared across Auth and RAG endpoints."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, status

from app.config import get_settings

_RATE_LOCK = threading.Lock()
_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def reset_rate_limits() -> None:
    """Clear all in-memory rate-limit buckets (used in automated tests)."""
    with _RATE_LOCK:
        _BUCKETS.clear()


def enforce_rate_limit(
    key: str,
    max_attempts: int,
    window_sec: float = 60.0,
    detail: str = "Too many requests. Please wait a moment and try again.",
) -> None:
    """Enforce a sliding-window limit per key, raising HTTP 429 on bursts."""
    if get_settings().app_env == "test":
        return
    now = time.monotonic()
    with _RATE_LOCK:
        q = _BUCKETS[key]
        while q and (now - q[0]) > window_sec:
            q.popleft()
        if len(q) >= max_attempts:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=detail,
                headers={"Retry-After": str(max(1, int(window_sec)))},
            )
        q.append(now)
