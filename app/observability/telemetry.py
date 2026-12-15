"""Observability: Optional Langfuse tracing + structured stage-latency & cost telemetry."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.config import get_settings

logger = logging.getLogger("hybrid_rag.telemetry")

# Approximate pricing per 1M tokens (USD) for observability cost estimation
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "qwen/qwen3.8-27b": (0.20, 0.40),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
}


def estimate_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate USD cost for a single LLM invocation."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.50, 1.00))
    cost = (tokens_in / 1_000_000.0) * in_rate + (tokens_out / 1_000_000.0) * out_rate
    return round(cost, 6)


@dataclass(slots=True)
class StageTelemetry:
    """Per-request stage latencies, token accounting, and retrieval diagnostics."""

    trace_id: str
    query: str
    mode: str
    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    llm_total_ms: float = 0.0
    total_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    estimated_cost_usd: float = 0.0
    abstained: bool = False
    max_rerank_score: float | None = None
    citation_count: int = 0
    provider: str = ""
    model: str = ""
    user_id: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_telemetry_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate KPIs and recent trace list from telemetry dicts."""
    if not dicts:
        return {
            "total_queries": 0,
            "abstention_rate": 0.0,
            "avg_total_ms": 0.0,
            "p95_total_ms": 0.0,
            "avg_embed_ms": 0.0,
            "avg_retrieve_ms": 0.0,
            "avg_rerank_ms": 0.0,
            "avg_llm_ttft_ms": 0.0,
            "total_tokens_in": 0,
            "total_tokens_out": 0,
            "total_cost_usd": 0.0,
            "mode_breakdown": {},
            "recent_traces": [],
        }

    n = len(dicts)
    totals = sorted(float(i.get("total_ms", 0.0)) for i in dicts)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))

    modes: dict[str, int] = {}
    for i in dicts:
        m = str(i.get("mode", "unknown"))
        modes[m] = modes.get(m, 0) + 1

    return {
        "total_queries": n,
        "abstention_rate": round(sum(1 for i in dicts if i.get("abstained")) / n, 4),
        "avg_total_ms": round(sum(float(i.get("total_ms", 0.0)) for i in dicts) / n, 2),
        "p95_total_ms": round(totals[p95_idx], 2),
        "avg_embed_ms": round(sum(float(i.get("embed_ms", 0.0)) for i in dicts) / n, 2),
        "avg_retrieve_ms": round(sum(float(i.get("retrieve_ms", 0.0)) for i in dicts) / n, 2),
        "avg_rerank_ms": round(sum(float(i.get("rerank_ms", 0.0)) for i in dicts) / n, 2),
        "avg_llm_ttft_ms": round(sum(float(i.get("llm_ttft_ms", 0.0)) for i in dicts) / n, 2),
        "total_tokens_in": sum(int(i.get("tokens_in", 0)) for i in dicts),
        "total_tokens_out": sum(int(i.get("tokens_out", 0)) for i in dicts),
        "total_cost_usd": round(sum(float(i.get("estimated_cost_usd", 0.0)) for i in dicts), 6),
        "mode_breakdown": modes,
        "recent_traces": list(dicts[:15]),
    }


class MetricsStore:
    """Thread-safe in-memory telemetry buffer powering /api/v1/metrics."""

    def __init__(self, maxlen: int = 500) -> None:
        self._lock = threading.Lock()
        self._records: deque[StageTelemetry] = deque(maxlen=maxlen)

    def record(self, entry: StageTelemetry) -> None:
        with self._lock:
            self._records.append(entry)

    def clear_user(self, user_id: str) -> None:
        with self._lock:
            self._records = deque(
                (i for i in self._records if i.user_id != user_id),
                maxlen=self._records.maxlen,
            )

    def recent(self, limit: int = 25, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = [i for i in self._records if user_id is None or i.user_id == user_id]
        return [item.to_dict() for item in reversed(items[-limit:])]

    def summary(self, user_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            items = [i for i in self._records if user_id is None or i.user_id == user_id]
        ordered = [i.to_dict() for i in reversed(items)]
        return summarize_telemetry_dicts(ordered)


class LangfuseTracer:
    """Graceful Langfuse wrapper (no-op if keys are unset or SDK fails)."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client = None
        if settings.langfuse_enabled:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                logger.info("Langfuse observability initialized (%s).", settings.langfuse_host)
            except Exception as exc:
                logger.warning("Langfuse init skipped: %s", exc)
                self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def emit_rag_trace(self, telemetry: StageTelemetry, answer_preview: str) -> None:
        """Emit structured JSON log locally and push trace/spans to Langfuse when enabled."""
        logger.info("rag_telemetry %s", json.dumps(telemetry.to_dict()))
        if self._client is None:
            return
        try:
            trace = self._client.trace(
                id=telemetry.trace_id,
                name="hybrid_rag_query",
                input={"query": telemetry.query, "mode": telemetry.mode},
                output={"answer_preview": answer_preview[:300], "abstained": telemetry.abstained},
                metadata={
                    "embed_ms": telemetry.embed_ms,
                    "retrieve_ms": telemetry.retrieve_ms,
                    "rerank_ms": telemetry.rerank_ms,
                    "llm_ttft_ms": telemetry.llm_ttft_ms,
                    "total_ms": telemetry.total_ms,
                    "max_rerank_score": telemetry.max_rerank_score,
                    "citation_count": telemetry.citation_count,
                },
            )
            trace.generation(
                name=f"{telemetry.provider}/{telemetry.model}",
                model=telemetry.model,
                usage={
                    "input": telemetry.tokens_in,
                    "output": telemetry.tokens_out,
                    "unit": "TOKENS",
                },
            )
            self._client.flush()
        except Exception as exc:
            logger.debug("Langfuse trace emit failed gracefully: %s", exc)


_metrics_store = MetricsStore()
_tracer_instance: LangfuseTracer | None = None


def get_metrics_store() -> MetricsStore:
    return _metrics_store


def get_tracer() -> LangfuseTracer:
    global _tracer_instance
    if _tracer_instance is None:
        _tracer_instance = LangfuseTracer()
    return _tracer_instance


def new_trace_id() -> str:
    return str(uuid.uuid4())


def perf_ms(start_t: float) -> float:
    return round((time.perf_counter() - start_t) * 1000, 2)
