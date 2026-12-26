"""Hybrid retrieval combining dense pgvector similarity, sparse BM25/tsvector, and RRF."""

from __future__ import annotations

import logging
import re
import time
import uuid
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Chunk, Document
from app.retrieval.embedder import BaseEmbedder, get_embedder

logger = logging.getLogger(__name__)

RetrievalMode = Literal["naive", "hybrid", "hybrid_rerank"]
TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(slots=True)
class MetadataFilter:
    """Optional metadata & tenant ownership constraints applied to retrieval queries."""

    doc_id: uuid.UUID | None = None
    doc_ids: list[uuid.UUID] | None = None
    page_number: int | None = None
    section_heading: str | None = None
    user_id: uuid.UUID | None = None
    include_shared: bool = True


@dataclass(slots=True)
class RetrievedChunk:
    """Unified chunk representation flowing through retrieval, reranking, and generation."""

    chunk_id: str
    document_id: str
    doc_name: str
    page_number: int
    section_heading: str | None
    content: str
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None


class BaseReranker(Protocol):
    """Protocol for cross-encoder rerankers."""

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        """Return relevance scores in [0, 1] for each (query, text) pair."""
        ...


def tokenize_bm25(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for BM25 lexical matching."""
    return TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    sparse_results: list[RetrievedChunk],
    k: int = 60,
    top_k: int = 15,
) -> list[RetrievedChunk]:
    """
    Merge two ranked lists via Reciprocal Rank Fusion:
        RRF(d) = sum_i 1 / (k + rank_i(d))
    Ranks are 1-indexed. Preserves scores and ranks from both retrievers.
    """
    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item.chunk_id
        scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank))
        if cid not in fused:
            fused[cid] = RetrievedChunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                doc_name=item.doc_name,
                page_number=item.page_number,
                section_heading=item.section_heading,
                content=item.content,
                dense_score=item.dense_score,
                dense_rank=rank,
            )
        else:
            fused[cid].dense_score = item.dense_score
            fused[cid].dense_rank = rank

    for rank, item in enumerate(sparse_results, start=1):
        cid = item.chunk_id
        scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank))
        if cid not in fused:
            fused[cid] = RetrievedChunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                doc_name=item.doc_name,
                page_number=item.page_number,
                section_heading=item.section_heading,
                content=item.content,
                sparse_score=item.sparse_score,
                sparse_rank=rank,
            )
        else:
            fused[cid].sparse_score = item.sparse_score
            fused[cid].sparse_rank = rank

    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    merged: list[RetrievedChunk] = []
    for cid in ranked_ids:
        entry = fused[cid]
        entry.rrf_score = round(scores[cid], 6)
        merged.append(entry)
    return merged


def _build_filter_conditions(filters: MetadataFilter | None) -> list:
    if filters is None:
        return []
    conds = []
    if filters.user_id is not None:
        if filters.include_shared:
            conds.append(or_(Document.user_id == filters.user_id, Document.user_id.is_(None)))
        else:
            conds.append(Document.user_id == filters.user_id)
    if filters.doc_ids:
        conds.append(Chunk.document_id.in_(filters.doc_ids))
    elif filters.doc_id is not None:
        conds.append(Chunk.document_id == filters.doc_id)
    if filters.page_number is not None:
        conds.append(Chunk.page_number == filters.page_number)
    if filters.section_heading:
        escaped = (
            filters.section_heading.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        conds.append(Chunk.section_heading.ilike(f"%{escaped}%", escape="\\"))
    return conds


async def search_dense_pg(
    db: AsyncSession,
    query_embedding: list[float],
    top_k: int = 20,
    filters: MetadataFilter | None = None,
) -> list[RetrievedChunk]:
    """Top-k cosine similarity search using pgvector."""
    distance_expr = Chunk.embedding.cosine_distance(query_embedding)
    similarity_expr = (1.0 - distance_expr).label("dense_score")

    stmt = (
        select(Chunk, Document.filename, similarity_expr)
        .join(Document, Chunk.document_id == Document.id)
        .order_by(distance_expr.asc())
        .limit(top_k)
    )
    conds = _build_filter_conditions(filters)
    if conds:
        stmt = stmt.where(and_(*conds))

    result = await db.execute(stmt)
    rows = result.all()

    return [
        RetrievedChunk(
            chunk_id=str(chunk.id),
            document_id=str(chunk.document_id),
            doc_name=filename,
            page_number=chunk.page_number,
            section_heading=chunk.section_heading,
            content=chunk.content,
            dense_score=round(float(score), 6),
            dense_rank=idx,
        )
        for idx, (chunk, filename, score) in enumerate(rows, start=1)
    ]


async def search_sparse_pg(
    db: AsyncSession,
    query: str,
    top_k: int = 20,
    filters: MetadataFilter | None = None,
) -> list[RetrievedChunk]:
    """Top-k lexical search using PostgreSQL tsvector GIN index and ts_rank_cd."""
    # OR-join terms so multi-word natural language questions still match partial keywords
    tokens = tokenize_bm25(query)
    if not tokens:
        return []

    or_query_str = " | ".join(tokens[:20])
    tsquery = func.to_tsquery("english", or_query_str)
    rank_expr = func.ts_rank_cd(Chunk.tsv, tsquery).label("sparse_score")

    conds = [Chunk.tsv.op("@@")(tsquery), *_build_filter_conditions(filters)]
    stmt = (
        select(Chunk, Document.filename, rank_expr)
        .join(Document, Chunk.document_id == Document.id)
        .where(and_(*conds))
        .order_by(rank_expr.desc())
        .limit(top_k)
    )

    result = await db.execute(stmt)
    rows = result.all()

    return [
        RetrievedChunk(
            chunk_id=str(chunk.id),
            document_id=str(chunk.document_id),
            doc_name=filename,
            page_number=chunk.page_number,
            section_heading=chunk.section_heading,
            content=chunk.content,
            sparse_score=round(float(score), 6),
            sparse_rank=idx,
        )
        for idx, (chunk, filename, score) in enumerate(rows, start=1)
    ]


class InMemoryHybridIndex:
    """
    Fast in-memory Dense (Cosine) + Sparse (BM25Okapi) + RRF retrieval engine.
    Used by the offline evaluation harness and deterministic unit tests without needing Postgres.
    """

    def __init__(self, embedder: BaseEmbedder) -> None:
        self.embedder = embedder
        self.chunks: list[RetrievedChunk] = []
        self._embeddings: np.ndarray | None = None
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: list[RetrievedChunk]) -> None:
        """Index chunk embeddings and build BM25Okapi corpus."""
        self.chunks = chunks
        if not chunks:
            self._embeddings = None
            self._bm25 = None
            return

        vecs = self.embedder.embed_texts([c.content for c in chunks])
        mat = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._embeddings = mat / norms

        tokenized_corpus = [
            tokenize_bm25(f"{c.section_heading or ''} {c.content}") for c in chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def _matches_filter(self, chunk: RetrievedChunk, filters: MetadataFilter | None) -> bool:
        if filters is None:
            return True
        if filters.doc_ids:
            allowed_ids = {str(d) for d in filters.doc_ids}
            if chunk.document_id not in allowed_ids:
                return False
        elif filters.doc_id is not None and chunk.document_id != str(filters.doc_id):
            return False
        if filters.page_number is not None and chunk.page_number != filters.page_number:
            return False
        if filters.section_heading and (
            not chunk.section_heading
            or filters.section_heading.lower() not in chunk.section_heading.lower()
        ):
            return False
        return True

    def search_dense(
        self,
        query_vec: list[float],
        top_k: int = 20,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        if self._embeddings is None or not self.chunks:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        sims = self._embeddings @ q

        indices = np.argsort(-sims)
        results: list[RetrievedChunk] = []
        for idx in indices:
            base = self.chunks[int(idx)]
            if not self._matches_filter(base, filters):
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    document_id=base.document_id,
                    doc_name=base.doc_name,
                    page_number=base.page_number,
                    section_heading=base.section_heading,
                    content=base.content,
                    dense_score=round(float(sims[int(idx)]), 6),
                    dense_rank=len(results) + 1,
                )
            )
            if len(results) >= top_k:
                break
        return results

    def search_sparse(
        self,
        query: str,
        top_k: int = 20,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        if self._bm25 is None or not self.chunks:
            return []
        tokens = tokenize_bm25(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        indices = np.argsort(-scores)

        results: list[RetrievedChunk] = []
        for idx in indices:
            sc = float(scores[int(idx)])
            if sc <= 0:
                continue
            base = self.chunks[int(idx)]
            if not self._matches_filter(base, filters):
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    document_id=base.document_id,
                    doc_name=base.doc_name,
                    page_number=base.page_number,
                    section_heading=base.section_heading,
                    content=base.content,
                    sparse_score=round(sc, 6),
                    sparse_rank=len(results) + 1,
                )
            )
            if len(results) >= top_k:
                break
        return results

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        filters: MetadataFilter | None = None,
        reranker: BaseReranker | None = None,
        rerank_threshold: float | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        """Execute retrieval (+ optional reranking) in memory with stage latencies."""
        settings = get_settings()
        threshold = (
            settings.rerank_score_threshold if rerank_threshold is None else rerank_threshold
        )

        t_emb0 = time.perf_counter()
        q_vec = self.embedder.embed_query(query)
        embed_ms = round((time.perf_counter() - t_emb0) * 1000, 2)

        t_ret0 = time.perf_counter()
        if mode == "naive":
            candidates = self.search_dense(q_vec, top_k=top_k, filters=filters)
            retrieve_ms = round((time.perf_counter() - t_ret0) * 1000, 2)
            return candidates, {"embed_ms": embed_ms, "retrieve_ms": retrieve_ms, "rerank_ms": 0.0}

        dense = self.search_dense(q_vec, top_k=settings.retrieval_top_k_dense, filters=filters)
        sparse = self.search_sparse(query, top_k=settings.retrieval_top_k_sparse, filters=filters)
        fused_limit = settings.rerank_candidates if mode == "hybrid_rerank" else top_k
        candidates = reciprocal_rank_fusion(dense, sparse, k=settings.rrf_k, top_k=fused_limit)
        retrieve_ms = round((time.perf_counter() - t_ret0) * 1000, 2)

        if mode == "hybrid" or reranker is None or not candidates:
            return candidates[:top_k], {
                "embed_ms": embed_ms,
                "retrieve_ms": retrieve_ms,
                "rerank_ms": 0.0,
            }

        t_rr0 = time.perf_counter()
        scores = reranker.score_pairs(query, [c.content for c in candidates])
        for c, sc in zip(candidates, scores, strict=True):
            c.rerank_score = round(float(sc), 6)

        candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        rerank_ms = round((time.perf_counter() - t_rr0) * 1000, 2)
        filtered = [c for c in candidates if (c.rerank_score or 0.0) >= threshold][:top_k]

        return filtered, {
            "embed_ms": embed_ms,
            "retrieve_ms": retrieve_ms,
            "rerank_ms": rerank_ms,
        }


_SUMMARY_HINTS = ("summary", "summarize", "summarise", "overview", "tldr", "tl;dr", "main points")


async def _fetch_leading_chunks_pg(
    db: AsyncSession,
    top_k: int,
    filters: MetadataFilter | None = None,
) -> list[RetrievedChunk]:
    """Return leading ordered chunks for broad summary queries when lexical matches are empty."""
    stmt = (
        select(Chunk, Document.filename)
        .join(Document, Chunk.document_id == Document.id)
        .order_by(Chunk.page_number.asc(), Chunk.chunk_index.asc())
        .limit(top_k)
    )
    conds = _build_filter_conditions(filters)
    if conds:
        stmt = stmt.where(and_(*conds))
    rows = (await db.execute(stmt)).all()
    return [
        RetrievedChunk(
            chunk_id=str(chunk.id),
            document_id=str(chunk.document_id),
            doc_name=filename,
            page_number=chunk.page_number,
            section_heading=chunk.section_heading,
            content=chunk.content,
            sparse_score=0.5,
            sparse_rank=idx,
        )
        for idx, (chunk, filename) in enumerate(rows, start=1)
    ]


async def retrieve_from_postgres(
    db: AsyncSession,
    query: str,
    mode: RetrievalMode = "hybrid_rerank",
    top_k: int | None = None,
    filters: MetadataFilter | None = None,
    embedder: BaseEmbedder | None = None,
    reranker: BaseReranker | None = None,
) -> tuple[list[RetrievedChunk], dict[str, float]]:
    """
    Production PostgreSQL retrieval pipeline:
    - naive: pgvector cosine top-k (falls back to tsvector if embedding API unavailable)
    - hybrid: Top-20 pgvector + Top-20 tsvector GIN -> RRF(k=60)
    - hybrid_rerank: Top-15 RRF -> Cross-Encoder reranker -> filter above threshold -> top-k
    """
    settings = get_settings()
    final_k = top_k or settings.final_top_k
    active_embedder = embedder or get_embedder()

    t_emb0 = time.perf_counter()
    query_vec: list[float] | None = None
    try:
        query_vec = active_embedder.embed_query(query)
    except Exception as exc:
        logger.warning(
            "Query embedding unavailable (%s); falling back to PostgreSQL full-text search.",
            exc,
        )
    embed_ms = round((time.perf_counter() - t_emb0) * 1000, 2)

    t_ret0 = time.perf_counter()
    if query_vec is None:
        sparse = await search_sparse_pg(db, query, top_k=final_k, filters=filters)
        if not sparse and any(hint in query.lower() for hint in _SUMMARY_HINTS):
            sparse = await _fetch_leading_chunks_pg(db, top_k=final_k, filters=filters)
        retrieve_ms = round((time.perf_counter() - t_ret0) * 1000, 2)
        return sparse[:final_k], {
            "embed_ms": embed_ms,
            "retrieve_ms": retrieve_ms,
            "rerank_ms": 0.0,
        }

    if mode == "naive":
        chunks = await search_dense_pg(db, query_vec, top_k=final_k, filters=filters)
        retrieve_ms = round((time.perf_counter() - t_ret0) * 1000, 2)
        return chunks, {"embed_ms": embed_ms, "retrieve_ms": retrieve_ms, "rerank_ms": 0.0}

    dense = await search_dense_pg(
        db, query_vec, top_k=settings.retrieval_top_k_dense, filters=filters
    )
    sparse = await search_sparse_pg(
        db, query, top_k=settings.retrieval_top_k_sparse, filters=filters
    )
    fused_limit = settings.rerank_candidates if mode == "hybrid_rerank" else final_k
    candidates = reciprocal_rank_fusion(dense, sparse, k=settings.rrf_k, top_k=fused_limit)
    retrieve_ms = round((time.perf_counter() - t_ret0) * 1000, 2)

    if mode == "hybrid" or not candidates:
        return candidates[:final_k], {
            "embed_ms": embed_ms,
            "retrieve_ms": retrieve_ms,
            "rerank_ms": 0.0,
        }

    if reranker is None:
        from app.retrieval.reranker import get_reranker

        reranker = get_reranker()

    t_rr0 = time.perf_counter()
    scores = reranker.score_pairs(query, [c.content for c in candidates])
    for chunk, sc in zip(candidates, scores, strict=True):
        chunk.rerank_score = round(float(sc), 6)

    candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
    rerank_ms = round((time.perf_counter() - t_rr0) * 1000, 2)

    filtered = [
        c for c in candidates if (c.rerank_score or 0.0) >= settings.rerank_score_threshold
    ][:final_k]

    return filtered, {
        "embed_ms": embed_ms,
        "retrieve_ms": retrieve_ms,
        "rerank_ms": rerank_ms,
    }
