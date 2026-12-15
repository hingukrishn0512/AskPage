"""Unit tests for Milestone 3: Hybrid search (Dense + BM25 + RRF) and Cross-Encoder reranking."""

from __future__ import annotations

import numpy as np

from app.retrieval.hybrid_search import (
    InMemoryHybridIndex,
    MetadataFilter,
    RetrievedChunk,
    reciprocal_rank_fusion,
    tokenize_bm25,
)


class MockDeterministicEmbedder:
    """Deterministic keyword-projection embedder for unit tests (no model download)."""

    VOCAB = [
        "hybrid",
        "vector",
        "bm25",
        "rrf",
        "rerank",
        "pgvector",
        "hnsw",
        "latency",
        "citation",
        "abstain",
        "chunk",
        "postgres",
    ]

    def _encode_one(self, text: str) -> list[float]:
        tokens = set(tokenize_bm25(text))
        vec = np.array([1.0 if term in tokens else 0.0 for term in self.VOCAB], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0:
            vec[0] = 1e-6
            norm = np.linalg.norm(vec)
        return (vec / norm).tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class MockCrossEncoder:
    """Deterministic reranker scoring overlap between query and chunk."""

    def __init__(self, fixed_low_score: float | None = None) -> None:
        self.fixed_low_score = fixed_low_score

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        if self.fixed_low_score is not None:
            return [self.fixed_low_score for _ in texts]
        q_tokens = set(tokenize_bm25(query))
        scores: list[float] = []
        for txt in texts:
            t_tokens = set(tokenize_bm25(txt))
            overlap = len(q_tokens & t_tokens) / max(1, len(q_tokens))
            scores.append(round(min(0.99, overlap), 4))
        return scores


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="c1",
            document_id="11111111-1111-1111-1111-111111111111",
            doc_name="rag_design.pdf",
            page_number=1,
            section_heading="Hybrid Search",
            content="Reciprocal Rank Fusion RRF combines pgvector dense cosine similarity with BM25 sparse rankings using k=60.",
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="11111111-1111-1111-1111-111111111111",
            doc_name="rag_design.pdf",
            page_number=2,
            section_heading="Reranking & Abstention",
            content="Cross-encoder reranking filters low-confidence chunks below threshold so the generator can abstain cleanly.",
        ),
        RetrievedChunk(
            chunk_id="c3",
            document_id="22222222-2222-2222-2222-222222222222",
            doc_name="postgres_tuning.md",
            page_number=4,
            section_heading="HNSW Indexing",
            content="PostgreSQL pgvector uses HNSW vector_cosine_ops indexes alongside GIN tsvector for sub-10ms latency.",
        ),
    ]


def test_reciprocal_rank_fusion_merges_and_ranks():
    dense = [
        RetrievedChunk("c1", "d1", "a.pdf", 1, "S1", "text 1", dense_score=0.91),
        RetrievedChunk("c2", "d1", "a.pdf", 2, "S2", "text 2", dense_score=0.80),
    ]
    sparse = [
        RetrievedChunk("c2", "d1", "a.pdf", 2, "S2", "text 2", sparse_score=4.5),
        RetrievedChunk("c3", "d2", "b.pdf", 1, "S3", "text 3", sparse_score=3.2),
    ]

    fused = reciprocal_rank_fusion(dense, sparse, k=60, top_k=5)
    # c2 appears rank 2 in dense (1/62) + rank 1 in sparse (1/61) -> highest combined RRF!
    assert fused[0].chunk_id == "c2"
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    expected_c2 = round((1.0 / 62) + (1.0 / 61), 6)
    assert fused[0].rrf_score == expected_c2


def test_inmemory_hybrid_modes_and_filters():
    idx = InMemoryHybridIndex(embedder=MockDeterministicEmbedder())
    idx.build(_sample_chunks())

    # Naive dense search
    naive_res, timings = idx.retrieve("How does RRF combine pgvector and BM25?", mode="naive", top_k=2)
    assert len(naive_res) == 2
    assert naive_res[0].chunk_id == "c1"
    assert timings["rerank_ms"] == 0.0

    # Hybrid + rerank
    reranked, timings_rr = idx.retrieve(
        "Cross-encoder reranking abstain threshold",
        mode="hybrid_rerank",
        top_k=2,
        reranker=MockCrossEncoder(),
        rerank_threshold=0.25,
    )
    assert len(reranked) >= 1
    assert reranked[0].chunk_id == "c2"
    assert (reranked[0].rerank_score or 0.0) >= 0.25

    # Metadata filter restricting to page 4
    filtered_res, _ = idx.retrieve(
        "pgvector latency",
        mode="hybrid",
        top_k=5,
        filters=MetadataFilter(page_number=4),
    )
    assert len(filtered_res) == 1
    assert filtered_res[0].chunk_id == "c3"

    # Multi-document filter (doc_ids list)
    import uuid

    multi_res, _ = idx.retrieve(
        "pgvector",
        mode="hybrid",
        top_k=5,
        filters=MetadataFilter(doc_ids=[uuid.UUID("22222222-2222-2222-2222-222222222222")]),
    )
    assert len(multi_res) == 1
    assert multi_res[0].doc_name == "postgres_tuning.md"


def test_reranker_threshold_abstention_returns_empty():
    idx = InMemoryHybridIndex(embedder=MockDeterministicEmbedder())
    idx.build(_sample_chunks())

    low_reranker = MockCrossEncoder(fixed_low_score=0.05)
    res, _ = idx.retrieve(
        "What is the capital of Mars?",
        mode="hybrid_rerank",
        top_k=5,
        reranker=low_reranker,
        rerank_threshold=0.25,
    )
    assert res == []
