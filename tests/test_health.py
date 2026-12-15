"""Milestone 1 smoke tests for configuration, ORM schema, and /health endpoint."""

from unittest.mock import AsyncMock, patch

from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.db.database import normalize_asyncpg_url
from app.db.models import Chunk, Document
from app.main import app


def test_normalize_asyncpg_neon_url():
    """Verify Neon Postgres URI params translate cleanly for asyncpg."""
    url, args = normalize_asyncpg_url(
        "postgresql://user:pass@ep-demo-pooler.us-west-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
    )
    assert url == "postgresql+asyncpg://user:pass@ep-demo-pooler.us-west-2.aws.neon.tech/neondb"
    assert args == {"ssl": "require"}


def test_settings_defaults():
    """Verify Pydantic BaseSettings loads expected defaults cleanly."""
    s = Settings(_env_file=None)
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.embedding_dim == 384
    assert s.rrf_k == 60
    assert s.langfuse_enabled is False


def test_orm_schema_definitions():
    """Verify Document and Chunk SQLAlchemy models define required columns and indexes."""
    doc_cols = set(Document.__table__.columns.keys())
    assert {"id", "filename", "file_hash", "content_type", "page_count", "chunk_count"}.issubset(
        doc_cols
    )

    chunk_cols = set(Chunk.__table__.columns.keys())
    assert {
        "id",
        "document_id",
        "chunk_index",
        "content",
        "token_count",
        "page_number",
        "section_heading",
        "embedding",
        "tsv",
    }.issubset(chunk_cols)

    index_names = {idx.name for idx in Chunk.__table__.indexes}
    assert "ix_chunks_embedding_hnsw" in index_names
    assert "ix_chunks_tsv_gin" in index_names


async def test_health_endpoint_ok():
    """Verify /health returns 200 OK when Postgres and pgvector are healthy."""
    mock_db = {"connected": True, "pgvector_enabled": True, "pgvector_version": "0.7.4"}
    with patch("app.main.check_db_health", new=AsyncMock(return_value=mock_db)):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"]["pgvector_enabled"] is True


async def test_health_endpoint_degraded_when_db_down():
    """Verify /health returns 503 degraded when database is unreachable."""
    mock_db = {"connected": False, "pgvector_enabled": False, "error": "connection refused"}
    with patch("app.main.check_db_health", new=AsyncMock(return_value=mock_db)):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["database"]["connected"] is False


async def test_frontend_static_assets_served():
    """Verify frontend SPA files are mounted and served cleanly at /."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp_html = await client.get("/")
        resp_css = await client.get("/styles.css")
        resp_js = await client.get("/app.js")
        resp_cfg = await client.get("/config.js")

    assert resp_html.status_code == 200
    assert "Evaluated Hybrid RAG" in resp_html.text
    assert resp_css.status_code == 200
    assert resp_js.status_code == 200
    assert resp_cfg.status_code == 200
    assert resp_html.headers.get("x-content-type-options") == "nosniff"
    assert resp_html.headers.get("x-frame-options") == "DENY"


def test_cors_origin_list_normalizes_trailing_slashes():
    s = Settings(_env_file=None, cors_origins="https://askpage.vercel.app/, http://localhost:8000 ")
    assert s.cors_origin_list == ["https://askpage.vercel.app", "http://localhost:8000"]

