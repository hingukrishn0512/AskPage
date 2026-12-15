"""Tests for Milestone 4 & 6: Grounded generation, abstention, SSE streaming, and FastAPI routes."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from httpx import ASGITransport, AsyncClient

from app.auth.security import get_current_user
from app.db.database import get_db
from app.generation.llm_client import LLMConfigurationError, LLMResult, StreamTokenEvent
from app.generation.prompts import ABSTENTION_TEXT
from app.generation.rag_pipeline import (
    QueryRequest,
    map_citations_to_chunks,
    run_rag_query,
    stream_rag_query,
)
from app.ingestion.service import IngestResult
from app.main import app
from app.retrieval.hybrid_search import RetrievedChunk


class MockLLM:
    """Deterministic mocked LLM client for pytest."""

    provider = "groq"
    model = "llama-3.3-70b-versatile"

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.called = False

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        self.called = True
        return LLMResult(
            text=self.response_text,
            tokens_in=140,
            tokens_out=32,
            ttft_ms=42.5,
            total_ms=85.0,
            provider=self.provider,
            model=self.model,
        )

    async def stream(
        self, system_prompt: str, user_prompt: str
    ) -> AsyncIterator[StreamTokenEvent]:
        self.called = True
        words = self.response_text.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield StreamTokenEvent(delta=word + suffix)
        yield StreamTokenEvent(
            done=True,
            tokens_in=140,
            tokens_out=len(words),
            ttft_ms=18.0,
            total_ms=65.0,
        )


def _mock_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="chunk-101",
            document_id="doc-1",
            doc_name="hybrid_architecture.pdf",
            page_number=3,
            section_heading="RRF Fusion",
            content="Reciprocal Rank Fusion uses k=60 to merge top-20 dense and top-20 sparse candidates.",
            dense_score=0.88,
            sparse_score=3.4,
            rrf_score=0.0325,
            rerank_score=0.91,
        )
    ]


def test_map_citations_to_chunks_matches_inline_tags():
    chunks = _mock_chunks()
    ans = "RRF merges dense and sparse candidates using k=60 [hybrid_architecture.pdf, p.3]."
    cits = map_citations_to_chunks(ans, chunks)
    assert len(cits) == 1
    assert cits[0].chunk_id == "chunk-101"
    assert cits[0].doc_name == "hybrid_architecture.pdf"
    assert cits[0].page == 3
    assert cits[0].rerank_score == 0.91

    ans_cjk = "RRF merges candidates【hybrid_architecture.pdf, p.3】."
    cits_cjk = map_citations_to_chunks(ans_cjk, chunks)
    assert len(cits_cjk) == 1
    assert cits_cjk[0].chunk_id == "chunk-101"


async def test_rag_pipeline_abstains_immediately_without_calling_llm():
    llm = MockLLM(response_text="Should never be called")
    req = QueryRequest(query="What is the salary of the CEO?", mode="hybrid_rerank")
    res = await run_rag_query(
        db=AsyncMock(),
        req=req,
        llm_client=llm,
        retrieved_override=([], {"embed_ms": 5.0, "retrieve_ms": 12.0, "rerank_ms": 8.0}),
    )
    assert res.abstained is True
    assert ABSTENTION_TEXT in res.answer
    assert res.citations == []
    assert llm.called is False


async def test_rag_pipeline_returns_citations_and_telemetry():
    llm = MockLLM(
        response_text="RRF merges dense and sparse candidates with k=60 [hybrid_architecture.pdf, p.3]."
    )
    req = QueryRequest(query="What constant k does RRF use?", mode="hybrid_rerank")
    res = await run_rag_query(
        db=AsyncMock(),
        req=req,
        llm_client=llm,
        retrieved_override=(
            _mock_chunks(),
            {"embed_ms": 4.2, "retrieve_ms": 9.1, "rerank_ms": 15.3},
        ),
    )
    assert res.abstained is False
    assert llm.called is True
    assert len(res.citations) == 1
    assert res.citations[0].page == 3
    assert res.telemetry["embed_ms"] == 4.2
    assert res.telemetry["rerank_ms"] == 15.3
    assert res.telemetry["tokens_in"] == 140


async def test_stream_rag_query_emits_clean_error_event_when_unconfigured():
    class UnconfiguredLLM:
        provider = "groq"
        model = "llama-3.3-70b-versatile"

        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
            raise LLMConfigurationError("Missing key")

        async def stream(self, system_prompt: str, user_prompt: str):
            raise LLMConfigurationError("API key for LLM_PROVIDER='groq' is not configured.")
            yield  # pragma: no cover

    req = QueryRequest(query="What is RRF k?", mode="hybrid_rerank")
    events = []
    async for chunk in stream_rag_query(
        db=AsyncMock(),
        req=req,
        llm_client=UnconfiguredLLM(),
        retrieved_override=(
            _mock_chunks(),
            {"embed_ms": 2.0, "retrieve_ms": 5.0, "rerank_ms": 9.0},
        ),
    ):
        events.append(chunk)

    joined = "".join(events)
    assert "event: meta" in joined
    assert "event: error" in joined
    assert "not configured" in joined
    assert "event: done" in joined


async def test_api_ingest_list_query_stream_and_metrics():
    doc_uuid = uuid.uuid4()
    user_uuid = uuid.uuid4()
    fake_user = SimpleNamespace(
        id=user_uuid,
        full_name="Krishn Hingu",
        email="krishn@example.com",
        role="user",
        is_active=True,
        created_at=datetime.now(UTC),
    )

    async def _fake_db():
        db = AsyncMock()
        db.add = MagicMock()
        yield db

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[get_current_user] = lambda: fake_user

    ingest_res = IngestResult(
        document_id=doc_uuid,
        filename="architecture.md",
        file_hash="a" * 64,
        content_type="md",
        page_count=2,
        chunk_count=4,
        deduplicated=False,
        ingest_ms=22.4,
    )
    fake_doc = SimpleNamespace(
        id=doc_uuid,
        user_id=user_uuid,
        filename="architecture.md",
        file_hash="a" * 64,
        content_type="md",
        page_count=2,
        chunk_count=4,
        created_at=datetime.now(UTC),
    )

    mock_llm = MockLLM("The engine uses k=60 [hybrid_architecture.pdf, p.3].")
    retrieved = (_mock_chunks(), {"embed_ms": 3.0, "retrieve_ms": 7.0, "rerank_ms": 11.0})

    try:
        with (
            patch("app.api.routes.ingest_bytes", new=AsyncMock(return_value=ingest_res)),
            patch("app.api.routes.list_documents", new=AsyncMock(return_value=[fake_doc])),
            patch("app.api.routes.count_corpus", new=AsyncMock(return_value=(1, 4))),
            patch("app.generation.rag_pipeline.get_llm_client", return_value=mock_llm),
            patch(
                "app.generation.rag_pipeline.retrieve_from_postgres",
                new=AsyncMock(return_value=retrieved),
            ),
        ):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Ingest
                resp_ing = await client.post(
                    "/api/v1/ingest",
                    files={"file": ("architecture.md", b"# Test\n\nContent", "text/markdown")},
                )
                assert resp_ing.status_code == 201
                assert resp_ing.json()["chunk_count"] == 4

                # 2. List documents
                resp_docs = await client.get("/api/v1/documents")
                assert resp_docs.status_code == 200
                assert len(resp_docs.json()) == 1
                assert resp_docs.json()[0]["filename"] == "architecture.md"

                # 3. Standard JSON query
                resp_q = await client.post(
                    "/api/v1/query",
                    json={"query": "What k constant is used?", "mode": "hybrid_rerank"},
                )
                assert resp_q.status_code == 200
                q_data = resp_q.json()
                assert q_data["abstained"] is False
                assert len(q_data["citations"]) == 1

                # 4. SSE streaming query
                resp_sse = await client.post(
                    "/api/v1/query/stream",
                    json={"query": "What k constant is used?", "mode": "hybrid_rerank"},
                )
                assert resp_sse.status_code == 200
                body = resp_sse.text
                assert "event: meta" in body
                assert "event: token" in body
                assert "event: citations" in body
                assert "event: telemetry" in body
                assert "event: done" in body

                # Parse telemetry event line
                for block in body.split("\n\n"):
                    if block.startswith("event: telemetry"):
                        data_line = block.split("data: ", 1)[1]
                        telem = json.loads(data_line)
                        assert telem["citation_count"] == 1

                # 5. Metrics
                resp_m = await client.get("/api/v1/metrics")
                assert resp_m.status_code == 200
                m_data = resp_m.json()
                assert m_data["total_queries"] >= 2
                assert m_data["corpus"]["documents"] == 1
    finally:
        app.dependency_overrides.clear()


def test_followup_context_and_prompt_history():
    from app.generation.prompts import build_user_prompt
    from app.generation.rag_pipeline import ConversationTurn, _build_retrieval_query

    history = [
        ConversationTurn(role="user", content="What is the lunch limit in the travel policy?"),
        ConversationTurn(role="assistant", content="The lunch limit is $25 USD."),
    ]
    # Explicit new topic stays clean (no cross-encoder topic pollution)
    standalone = _build_retrieval_query("What about Form W-9?", history)
    assert standalone == "What about Form W-9?"

    # Pronoun follow-up gets prior topic context for retrieval
    enriched = _build_retrieval_query("Does it apply internationally?", history)
    assert "lunch limit" in enriched
    assert "internationally" in enriched

    prompt = build_user_prompt("What about Form W-9?", _mock_chunks(), history)
    assert "CONVERSATION CONTEXT" in prompt
    assert "lunch limit" in prompt


async def test_async_ingest_job_lifecycle_and_ownership():
    from app.ingestion.jobs import get_ingest_job_store

    user_a = uuid.uuid4()
    user_b = uuid.uuid4()
    fake_user_a = SimpleNamespace(
        id=user_a,
        full_name="User A",
        email="a@example.com",
        role="user",
        is_active=True,
        created_at=datetime.now(UTC),
    )
    fake_user_b = SimpleNamespace(
        id=user_b,
        full_name="User B",
        email="b@example.com",
        role="user",
        is_active=True,
        created_at=datetime.now(UTC),
    )

    async def _fake_db():
        db = AsyncMock()
        yield db

    ingest_res = IngestResult(
        document_id=uuid.uuid4(),
        filename="notes.md",
        file_hash="b" * 64,
        content_type="md",
        page_count=1,
        chunk_count=2,
        deduplicated=False,
        ingest_ms=15.0,
    )

    async def _fast_bg_job(job_id: str, **_kwargs):
        get_ingest_job_store().update_job(
            job_id,
            status="done",
            progress_pct=100,
            message="Ready",
            result={"document_id": str(ingest_res.document_id), "chunk_count": 2},
        )

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[get_current_user] = lambda: fake_user_a
    try:
        with (
            patch("app.api.routes.count_corpus", new=AsyncMock(return_value=(1, 2))),
            patch("app.api.routes.run_background_ingest_job", side_effect=_fast_bg_job),
        ):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                q_resp = await client.post(
                    "/api/v1/ingest/async",
                    files={"file": ("notes.md", b"# Hello\n\nWorld", "text/markdown")},
                )
                assert q_resp.status_code == 202
                job_id = q_resp.json()["job_id"]

                status_resp = await client.get(f"/api/v1/ingest/jobs/{job_id}")
                assert status_resp.status_code == 200
                assert status_resp.json()["status"] == "done"

                # Another user cannot poll this job
                app.dependency_overrides[get_current_user] = lambda: fake_user_b
                forbidden_resp = await client.get(f"/api/v1/ingest/jobs/{job_id}")
                assert forbidden_resp.status_code == 403
    finally:
        app.dependency_overrides.clear()


async def test_sample_onboarding_and_doc_quota():
    fake_user = SimpleNamespace(
        id=uuid.uuid4(),
        full_name="Onboard User",
        email="onboard@example.com",
        role="user",
        is_active=True,
        created_at=datetime.now(UTC),
    )

    async def _fake_db():
        yield AsyncMock()

    sample_res = IngestResult(
        document_id=uuid.uuid4(),
        filename="AskPage_Sample_Travel_Policy.md",
        file_hash="c" * 64,
        content_type="md",
        page_count=3,
        chunk_count=6,
        deduplicated=False,
        ingest_ms=19.2,
    )

    app.dependency_overrides[get_db] = _fake_db
    app.dependency_overrides[get_current_user] = lambda: fake_user
    try:
        with (
            patch("app.api.routes.count_corpus", new=AsyncMock(return_value=(0, 0))),
            patch("app.api.routes.ingest_bytes", new=AsyncMock(return_value=sample_res)),
        ):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                ok_resp = await client.post("/api/v1/documents/sample")
                assert ok_resp.status_code == 201
                assert ok_resp.json()["filename"] == "AskPage_Sample_Travel_Policy.md"

        # Exceeding document quota blocks upload cleanly with 400
        with patch("app.api.routes.count_corpus", new=AsyncMock(return_value=(25, 100))):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                full_resp = await client.post("/api/v1/documents/sample")
                assert full_resp.status_code == 400
                assert "Document limit reached" in full_resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_shared_query_rate_limiter_blocks_bursts():
    import pytest
    from fastapi import HTTPException

    from app.auth.rate_limit import enforce_rate_limit, reset_rate_limits
    from app.config import get_settings

    settings = get_settings()
    prev_env = settings.app_env
    settings.app_env = "development"
    reset_rate_limits()
    try:
        for _ in range(3):
            enforce_rate_limit("query:u1", max_attempts=3, window_sec=60.0)
        with pytest.raises(HTTPException) as exc:
            enforce_rate_limit("query:u1", max_attempts=3, window_sec=60.0)
        assert exc.value.status_code == 429
    finally:
        reset_rate_limits()
        settings.app_env = prev_env
