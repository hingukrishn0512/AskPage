"""Thread-safe in-memory sliding-window rate limiter shared across Auth and RAG endpoints."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, status

from app.config import get_settings

_RATE_LOCK = threading.Lock()
_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_MAX_BUCKETS = 2048


def reset_rate_limits() -> None:
    """Clear all in-memory rate-limit buckets (used in automated tests)."""
    with _RATE_LOCK:
        _BUCKETS.clear()


def _prune_buckets(now: float, max_idle_sec: float) -> None:
    """Drop expired/empty rate-limit buckets to prevent unbounded memory growth."""
    stale_keys = [
        k for k, dq in _BUCKETS.items() if not dq or (now - dq[-1]) > max_idle_sec
    ]
    for k in stale_keys:
        _BUCKETS.pop(k, None)
    if len(_BUCKETS) >= _MAX_BUCKETS:
        # Evict oldest-activity keys first if still at cap
        by_oldest = sorted(_BUCKETS.items(), key=lambda item: item[1][-1] if item[1] else 0.0)
        for k, _ in by_oldest[: len(_BUCKETS) - _MAX_BUCKETS + 1]:
            _BUCKETS.pop(k, None)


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
        if len(_BUCKETS) >= _MAX_BUCKETS // 2:
            _prune_buckets(now, max(window_sec, 3600.0))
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
