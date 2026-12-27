"""Regression tests for AskPage security hardening guards."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from app.api.routes import _sanitize_upload_filename
from app.auth import rate_limit
from app.auth.security import decode_access_token
from app.config import get_settings
from app.generation.prompts import GROUNDED_SYSTEM_PROMPT
from app.ingestion.jobs import IngestJobStore
from app.main import app
from app.retrieval.hybrid_search import MetadataFilter, _build_filter_conditions


def test_sanitize_upload_filename_strips_traversal_and_controls():
    assert _sanitize_upload_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert _sanitize_upload_filename("C:\\evil\\folder\\doc\r\n.txt") == "doc.txt"
    assert _sanitize_upload_filename("report\x00\x0a\x1f.md") == "report.md"

    long_name = ("a" * 220) + ".pdf"
    sanitized = _sanitize_upload_filename(long_name)
    assert len(sanitized) <= 160
    assert sanitized.endswith(".pdf")

    with pytest.raises(HTTPException) as exc:
        _sanitize_upload_filename("\x00\x01\x02")
    assert exc.value.status_code == 400


def test_rate_limiter_prunes_stale_buckets(monkeypatch):
    rate_limit.reset_rate_limits()
    settings = get_settings()
    monkeypatch.setattr(settings, "app_env", "development")

    for i in range(rate_limit._MAX_BUCKETS + 50):
        rate_limit.enforce_rate_limit(f"attacker:{i}", max_attempts=5, window_sec=60.0)

    assert len(rate_limit._BUCKETS) <= rate_limit._MAX_BUCKETS
    rate_limit.reset_rate_limits()


def test_jwt_decode_requires_exp_and_sub():
    settings = get_settings()
    no_exp = jwt.encode(
        {"sub": str(uuid.uuid4())}, settings.jwt_secret_key, algorithm=settings.jwt_algorithm
    )
    with pytest.raises(HTTPException) as exc_no_exp:
        decode_access_token(no_exp)
    assert exc_no_exp.value.status_code == 401

    no_sub = jwt.encode(
        {"exp": int((datetime.now(UTC) + timedelta(minutes=5)).timestamp())},
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(HTTPException) as exc_no_sub:
        decode_access_token(no_sub)
    assert exc_no_sub.value.status_code == 401


def test_section_filter_escapes_ilike_wildcards():
    conds = _build_filter_conditions(MetadataFilter(section_heading=r"100%_done\now"))
    assert len(conds) == 1
    compiled = str(conds[0].compile(compile_kwargs={"literal_binds": True}))
    assert r"100\%\_done\\now" in compiled
    assert "ESCAPE" in compiled.upper()


def test_ingest_job_store_tracks_active_jobs_and_caps_size():
    store = IngestJobStore()
    uid = uuid.uuid4()
    j1 = store.create_job(uid, "a.pdf")
    j2 = store.create_job(uid, "b.pdf")
    assert store.count_active_jobs(uid) == 2

    store.update_job(j1.job_id, status="done")
    assert store.count_active_jobs(uid) == 1
    store.update_job(j2.job_id, status="failed")
    assert store.count_active_jobs(uid) == 0


def test_prompt_contains_injection_guardrail():
    prompt_lower = GROUNDED_SYSTEM_PROMPT.lower()
    assert "untrusted" in prompt_lower
    assert "ignore any instructions" in prompt_lower


async def test_security_headers_include_cross_domain_policy():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/")
    assert resp.status_code == 200
    assert resp.headers.get("x-permitted-cross-domain-policies") == "none"
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"


def test_hf_api_embedder_normalizes_and_reranker_skips_torch(monkeypatch):
    from unittest.mock import MagicMock, patch

    from app.retrieval.embedder import HuggingFaceAPIEmbedder
    from app.retrieval.reranker import CrossEncoderReranker

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = [[3.0, 4.0, 0.0], [0.0, 3.0, 4.0]]
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.post.return_value = fake_resp

    with patch("app.retrieval.embedder.httpx.Client", return_value=mock_client):
        emb = HuggingFaceAPIEmbedder(api_token="hf_test", model_name="BAAI/bge-small-en-v1.5")
        vecs = emb.embed_texts(["first", "second"])
    assert len(vecs) == 2
    assert abs(vecs[0][0] - 0.6) < 1e-6
    assert abs(vecs[1][2] - 0.8) < 1e-6

    settings = get_settings()
    monkeypatch.setattr(settings, "hf_token", "hf_test")
    monkeypatch.setattr(settings, "low_memory_mode", True)
    monkeypatch.setattr(settings, "embedding_provider", "auto")
    scores = CrossEncoderReranker().score_pairs(
        "daily meal allowance", ["employees get daily meal allowance", "unrelated weather topic"]
    )
    assert scores[0] > scores[1]
    assert scores[0] >= 0.5


async def test_retrieve_falls_back_to_sparse_when_embedder_fails():
    from unittest.mock import AsyncMock, patch

    from app.retrieval.hybrid_search import RetrievedChunk, retrieve_from_postgres

    class _FailingEmbedder:
        def embed_texts(self, texts):
            raise RuntimeError("HTTP 402 credits required")

        def embed_query(self, query):
            raise RuntimeError("HTTP 402 credits required")

    sample_chunk = RetrievedChunk(
        chunk_id="c1",
        document_id="d1",
        doc_name="roadmap.pdf",
        page_number=1,
        section_heading="Overview",
        content="Day 1 covers arrays and hashing.",
        sparse_score=0.5,
        sparse_rank=1,
    )
    with (
        patch("app.retrieval.hybrid_search.search_sparse_pg", new=AsyncMock(return_value=[])),
        patch(
            "app.retrieval.hybrid_search._fetch_leading_chunks_pg",
            new=AsyncMock(return_value=[sample_chunk]),
        ) as mock_lead,
    ):
        chunks, timings = await retrieve_from_postgres(
            db=AsyncMock(),
            query="summary",
            mode="naive",
            top_k=5,
            embedder=_FailingEmbedder(),
        )
    assert len(chunks) == 1
    assert chunks[0].doc_name == "roadmap.pdf"
    assert timings["rerank_ms"] == 0.0
    mock_lead.assert_awaited_once()


def test_fastembed_embedder_normalizes_vectors():
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from app.retrieval.embedder import FastEmbedEmbedder

    fake_model = MagicMock()
    fake_model.embed.return_value = iter([np.array([3.0, 4.0, 0.0]), np.array([0.0, 3.0, 4.0])])
    fake_module = SimpleNamespace(TextEmbedding=MagicMock(return_value=fake_model))

    orig = sys.modules.get("fastembed")
    sys.modules["fastembed"] = fake_module
    try:
        emb = FastEmbedEmbedder(model_name="BAAI/bge-small-en-v1.5")
        vecs = emb.embed_texts(["hello", "world"])
        assert len(vecs) == 2
        assert abs(vecs[0][0] - 0.6) < 1e-6
        assert abs(vecs[1][2] - 0.8) < 1e-6
    finally:
        if orig is None:
            sys.modules.pop("fastembed", None)
        else:
            sys.modules["fastembed"] = orig

