"""End-to-end RAG pipeline: retrieval -> reranking -> grounded generation/abstention -> history & telemetry."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import QueryHistory
from app.generation.llm_client import BaseLLMClient, LLMConfigurationError, get_llm_client
from app.generation.prompts import (
    ABSTENTION_TEXT,
    GROUNDED_SYSTEM_PROMPT,
    build_user_prompt,
)
from app.observability.telemetry import (
    StageTelemetry,
    estimate_cost_usd,
    get_metrics_store,
    get_tracer,
    new_trace_id,
    perf_ms,
)
from app.retrieval.embedder import BaseEmbedder
from app.retrieval.hybrid_search import (
    BaseReranker,
    MetadataFilter,
    RetrievalMode,
    RetrievedChunk,
    retrieve_from_postgres,
)

logger = logging.getLogger(__name__)

INLINE_CITATION_RE = re.compile(r"[\[【]([^,\[\]【】]+?),\s*p\.?\s*(\d+)[\]】]", re.IGNORECASE)


class Citation(BaseModel):
    """Grounded citation object returned alongside generated answers."""

    chunk_id: str
    doc_name: str
    page: int
    section_heading: str | None = None
    snippet: str
    rerank_score: float | None = None
    rrf_score: float | None = None
    dense_score: float | None = None
    sparse_score: float | None = None


class QueryFilters(BaseModel):
    """Optional metadata filters on retrieval."""

    doc_id: uuid.UUID | None = None
    doc_ids: list[uuid.UUID] | None = None
    page: int | None = None
    section: str | None = None


class ConversationTurn(BaseModel):
    """Single recent conversation turn for multi-turn follow-up resolution."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=1200)


class QueryRequest(BaseModel):
    """Request schema for /api/v1/query and /api/v1/query/stream."""

    query: str = Field(..., min_length=2, max_length=2000)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    filters: QueryFilters | None = None
    include_shared_corpus: bool = True
    conversation_history: list[ConversationTurn] = Field(default_factory=list, max_length=8)


_FOLLOWUP_HINTS_RE = re.compile(
    r"\b(it|its|that|this|they|them|their|theirs|those|these|above|same)\b",
    re.IGNORECASE,
)


def _build_retrieval_query(query: str, history: list[ConversationTurn]) -> str:
    """Enrich referential pronoun follow-ups with prior user topic keywords for retrieval."""
    if not history:
        return query
    prior_users = [t.content.strip() for t in history if t.role == "user" and t.content.strip()]
    if not prior_users:
        return query
    if not _FOLLOWUP_HINTS_RE.search(query):
        return query
    return f"{prior_users[-1][:200]} {query}"


class QueryResponse(BaseModel):
    """Structured response returned by /api/v1/query."""

    trace_id: str
    query: str
    mode: RetrievalMode
    answer: str
    abstained: bool
    citations: list[Citation]
    telemetry: dict


def _chunk_to_citation(chunk: RetrievedChunk) -> Citation:
    snippet = chunk.content.strip()
    if len(snippet) > 360:
        snippet = snippet[:357] + "..."
    return Citation(
        chunk_id=chunk.chunk_id,
        doc_name=chunk.doc_name,
        page=chunk.page_number,
        section_heading=chunk.section_heading,
        snippet=snippet,
        rerank_score=chunk.rerank_score,
        rrf_score=chunk.rrf_score,
        dense_score=chunk.dense_score,
        sparse_score=chunk.sparse_score,
    )


def map_citations_to_chunks(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """
    Match inline [doc_name, p.N] citations inside the LLM answer to retrieved chunks.
    Falls back to retrieved context chunks if answer is grounded without exact bracket formatting.
    """
    if ABSTENTION_TEXT.lower() in answer.lower() or not chunks:
        return []

    cited_pairs = {
        (m.group(1).strip().lower(), int(m.group(2)))
        for m in INLINE_CITATION_RE.finditer(answer)
    }

    matched: list[Citation] = []
    seen_ids: set[str] = set()

    for chunk in chunks:
        doc_lower = chunk.doc_name.lower()
        for cited_doc, cited_page in cited_pairs:
            if (cited_doc == doc_lower or cited_doc in doc_lower) and chunk.page_number == cited_page:
                if chunk.chunk_id not in seen_ids:
                    matched.append(_chunk_to_citation(chunk))
                    seen_ids.add(chunk.chunk_id)
                break

    if not matched:
        for chunk in chunks:
            if chunk.chunk_id not in seen_ids:
                matched.append(_chunk_to_citation(chunk))
                seen_ids.add(chunk.chunk_id)

    return matched


def _to_metadata_filter(
    filters: QueryFilters | None,
    user_id: uuid.UUID | None,
    include_shared: bool,
) -> MetadataFilter | None:
    if filters is None and user_id is None:
        return None
    return MetadataFilter(
        doc_id=filters.doc_id if filters else None,
        doc_ids=filters.doc_ids if filters else None,
        page_number=filters.page if filters else None,
        section_heading=filters.section if filters else None,
        user_id=user_id,
        include_shared=include_shared,
    )


async def _persist_history(
    db: AsyncSession,
    user_id: uuid.UUID | None,
    query: str,
    mode: str,
    answer: str,
    abstained: bool,
    citations: list[Citation],
    telemetry: StageTelemetry,
) -> None:
    """Persist completed query/answer/citations into per-user QueryHistory."""
    if user_id is None:
        return
    try:
        record = QueryHistory(
            user_id=user_id,
            query=query,
            mode=mode,
            answer=answer,
            abstained=abstained,
            citations_json=[c.model_dump() for c in citations],
            telemetry_json=telemetry.to_dict(),
        )
        db.add(record)
        await db.commit()
    except Exception as exc:
        logger.warning("Failed to persist query history for user=%s: %s", user_id, exc)


async def run_rag_query(
    db: AsyncSession,
    req: QueryRequest,
    user_id: uuid.UUID | None = None,
    embedder: BaseEmbedder | None = None,
    reranker: BaseReranker | None = None,
    llm_client: BaseLLMClient | None = None,
    retrieved_override: tuple[list[RetrievedChunk], dict[str, float]] | None = None,
) -> QueryResponse:
    """Execute full Hybrid RAG pipeline returning grounded JSON with citations & telemetry."""
    settings = get_settings()
    t_total = time.perf_counter()
    trace_id = new_trace_id()
    active_llm = llm_client or get_llm_client()

    if retrieved_override is not None:
        chunks, timings = retrieved_override
    else:
        retrieval_query = _build_retrieval_query(req.query, req.conversation_history)
        chunks, timings = await retrieve_from_postgres(
            db=db,
            query=retrieval_query,
            mode=req.mode,
            top_k=req.top_k,
            filters=_to_metadata_filter(req.filters, user_id, req.include_shared_corpus),
            embedder=embedder,
            reranker=reranker,
        )

    rerank_scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
    max_rerank = max(rerank_scores) if rerank_scores else None

    if not chunks:
        answer = (
            f"{ABSTENTION_TEXT}. No passages in the indexed corpus met the relevance threshold "
            f"for this query."
        )
        telemetry = StageTelemetry(
            trace_id=trace_id,
            query=req.query,
            mode=req.mode,
            embed_ms=timings.get("embed_ms", 0.0),
            retrieve_ms=timings.get("retrieve_ms", 0.0),
            rerank_ms=timings.get("rerank_ms", 0.0),
            total_ms=perf_ms(t_total),
            abstained=True,
            max_rerank_score=max_rerank,
            citation_count=0,
            provider=active_llm.provider,
            model=active_llm.model,
            user_id=str(user_id) if user_id else None,
        )
        get_metrics_store().record(telemetry)
        get_tracer().emit_rag_trace(telemetry, answer)
        await _persist_history(db, user_id, req.query, req.mode, answer, True, [], telemetry)
        return QueryResponse(
            trace_id=trace_id,
            query=req.query,
            mode=req.mode,
            answer=answer,
            abstained=True,
            citations=[],
            telemetry=telemetry.to_dict(),
        )

    user_prompt = build_user_prompt(req.query, chunks, req.conversation_history)
    llm_res = await active_llm.generate(GROUNDED_SYSTEM_PROMPT, user_prompt)

    abstained = ABSTENTION_TEXT.lower() in llm_res.text.lower()
    citations = [] if abstained else map_citations_to_chunks(llm_res.text, chunks)
    cost = estimate_cost_usd(llm_res.model, llm_res.tokens_in, llm_res.tokens_out)

    telemetry = StageTelemetry(
        trace_id=trace_id,
        query=req.query,
        mode=req.mode,
        embed_ms=timings.get("embed_ms", 0.0),
        retrieve_ms=timings.get("retrieve_ms", 0.0),
        rerank_ms=timings.get("rerank_ms", 0.0),
        llm_ttft_ms=llm_res.ttft_ms,
        llm_total_ms=llm_res.total_ms,
        total_ms=perf_ms(t_total),
        tokens_in=llm_res.tokens_in,
        tokens_out=llm_res.tokens_out,
        estimated_cost_usd=cost,
        abstained=abstained,
        max_rerank_score=max_rerank,
        citation_count=len(citations),
        provider=llm_res.provider,
        model=llm_res.model,
        user_id=str(user_id) if user_id else None,
    )
    get_metrics_store().record(telemetry)
    get_tracer().emit_rag_trace(telemetry, llm_res.text)
    await _persist_history(
        db, user_id, req.query, req.mode, llm_res.text, abstained, citations, telemetry
    )

    _ = settings
    return QueryResponse(
        trace_id=trace_id,
        query=req.query,
        mode=req.mode,
        answer=llm_res.text,
        abstained=abstained,
        citations=citations,
        telemetry=telemetry.to_dict(),
    )


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def stream_rag_query(
    db: AsyncSession,
    req: QueryRequest,
    user_id: uuid.UUID | None = None,
    embedder: BaseEmbedder | None = None,
    reranker: BaseReranker | None = None,
    llm_client: BaseLLMClient | None = None,
    retrieved_override: tuple[list[RetrievedChunk], dict[str, float]] | None = None,
) -> AsyncIterator[str]:
    """Stream SSE events: meta -> token* -> citations -> telemetry -> done."""
    t_total = time.perf_counter()
    trace_id = new_trace_id()
    active_llm = llm_client or get_llm_client()

    if retrieved_override is not None:
        chunks, timings = retrieved_override
    else:
        retrieval_query = _build_retrieval_query(req.query, req.conversation_history)
        try:
            chunks, timings = await retrieve_from_postgres(
                db=db,
                query=retrieval_query,
                mode=req.mode,
                top_k=req.top_k,
                filters=_to_metadata_filter(req.filters, user_id, req.include_shared_corpus),
                embedder=embedder,
                reranker=reranker,
            )
        except Exception as exc:
            logger.exception("Retrieval failed during streaming query: %s", exc)
            yield _format_sse("error", {"detail": f"Search failed: {exc}"})
            yield _format_sse("done", {"trace_id": trace_id})
            return

    rerank_scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
    max_rerank = max(rerank_scores) if rerank_scores else None

    yield _format_sse(
        "meta",
        {
            "trace_id": trace_id,
            "mode": req.mode,
            "retrieved_count": len(chunks),
            "embed_ms": timings.get("embed_ms", 0.0),
            "retrieve_ms": timings.get("retrieve_ms", 0.0),
            "rerank_ms": timings.get("rerank_ms", 0.0),
        },
    )

    if not chunks:
        abstention = (
            f"{ABSTENTION_TEXT}. No passages in the indexed corpus met the relevance threshold "
            f"for this query."
        )
        yield _format_sse("token", {"delta": abstention})
        telemetry = StageTelemetry(
            trace_id=trace_id,
            query=req.query,
            mode=req.mode,
            embed_ms=timings.get("embed_ms", 0.0),
            retrieve_ms=timings.get("retrieve_ms", 0.0),
            rerank_ms=timings.get("rerank_ms", 0.0),
            total_ms=perf_ms(t_total),
            abstained=True,
            max_rerank_score=max_rerank,
            citation_count=0,
            provider=active_llm.provider,
            model=active_llm.model,
            user_id=str(user_id) if user_id else None,
        )
        get_metrics_store().record(telemetry)
        get_tracer().emit_rag_trace(telemetry, abstention)
        await _persist_history(db, user_id, req.query, req.mode, abstention, True, [], telemetry)
        yield _format_sse("citations", {"abstained": True, "citations": []})
        yield _format_sse("telemetry", telemetry.to_dict())
        yield _format_sse("done", {"trace_id": trace_id})
        return

    user_prompt = build_user_prompt(req.query, chunks, req.conversation_history)
    full_answer_parts: list[str] = []
    final_event = None

    try:
        async for ev in active_llm.stream(GROUNDED_SYSTEM_PROMPT, user_prompt):
            if ev.delta:
                full_answer_parts.append(ev.delta)
                yield _format_sse("token", {"delta": ev.delta})
            if ev.done:
                final_event = ev
    except LLMConfigurationError as exc:
        yield _format_sse("error", {"detail": str(exc)})
        yield _format_sse("done", {"trace_id": trace_id})
        return
    except Exception as exc:
        yield _format_sse("error", {"detail": f"LLM stream failed: {exc}"})
        yield _format_sse("done", {"trace_id": trace_id})
        return

    full_answer = "".join(full_answer_parts).strip()
    abstained = ABSTENTION_TEXT.lower() in full_answer.lower()
    citations = [] if abstained else map_citations_to_chunks(full_answer, chunks)

    tin = final_event.tokens_in if final_event else 0
    tout = final_event.tokens_out if final_event else 0
    ttft_ms = final_event.ttft_ms if final_event else 0.0
    llm_total_ms = final_event.total_ms if final_event else 0.0

    telemetry = StageTelemetry(
        trace_id=trace_id,
        query=req.query,
        mode=req.mode,
        embed_ms=timings.get("embed_ms", 0.0),
        retrieve_ms=timings.get("retrieve_ms", 0.0),
        rerank_ms=timings.get("rerank_ms", 0.0),
        llm_ttft_ms=ttft_ms,
        llm_total_ms=llm_total_ms,
        total_ms=perf_ms(t_total),
        tokens_in=tin,
        tokens_out=tout,
        estimated_cost_usd=estimate_cost_usd(active_llm.model, tin, tout),
        abstained=abstained,
        max_rerank_score=max_rerank,
        citation_count=len(citations),
        provider=active_llm.provider,
        model=active_llm.model,
        user_id=str(user_id) if user_id else None,
    )
    get_metrics_store().record(telemetry)
    get_tracer().emit_rag_trace(telemetry, full_answer)
    await _persist_history(
        db, user_id, req.query, req.mode, full_answer, abstained, citations, telemetry
    )

    yield _format_sse(
        "citations",
        {"abstained": abstained, "citations": [c.model_dump() for c in citations]},
    )
    yield _format_sse("telemetry", telemetry.to_dict())
    yield _format_sse("done", {"trace_id": trace_id})
