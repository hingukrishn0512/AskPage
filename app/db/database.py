"""Async SQLAlchemy engine, session factory, and pgvector initialization."""

import logging
from collections.abc import AsyncGenerator
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings
from app.db.models import Base

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def normalize_asyncpg_url(raw_url: str) -> tuple[str, dict]:
    """
    Normalize standard Postgres URLs (including Neon sslmode/channel_binding params)
    into SQLAlchemy asyncpg-compatible URL + connect_args.
    """
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+asyncpg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+asyncpg://" + url[len("postgresql://") :]

    parsed = urlparse(url)
    query = parse_qs(parsed.query, keep_blank_values=True)
    connect_args: dict[str, object] = {}

    sslmode_vals = query.pop("sslmode", [])
    query.pop("channel_binding", None)
    ssl_vals = query.pop("ssl", [])

    if (sslmode_vals and sslmode_vals[0] in {"require", "verify-ca", "verify-full"}) or (
        ssl_vals and ssl_vals[0].lower() in {"true", "require", "1"}
    ):
        connect_args["ssl"] = "require"

    clean_query = urlencode(
        [(k, v) for k, vals in query.items() for v in vals], doseq=True
    )
    clean_url = urlunparse(parsed._replace(query=clean_query))
    return clean_url, connect_args


def get_engine() -> AsyncEngine:
    """Create or return the singleton async SQLAlchemy engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        clean_url, connect_args = normalize_asyncpg_url(settings.database_url)
        _engine = create_async_engine(
            clean_url,
            connect_args=connect_args,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_pre_ping=True,
            echo=False,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Create or return the singleton async_sessionmaker."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
    return _session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding a scoped AsyncSession."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        yield session


TSVECTOR_TRIGGER_STATEMENTS = (
    """
    CREATE OR REPLACE FUNCTION chunks_tsv_trigger() RETURNS trigger AS $$
    BEGIN
        NEW.tsv := to_tsvector(
            'english',
            COALESCE(NEW.section_heading, '') || ' ' || COALESCE(NEW.content, '')
        );
        RETURN NEW;
    END
    $$ LANGUAGE plpgsql;
    """,
    "DROP TRIGGER IF EXISTS trg_chunks_tsv_update ON chunks;",
    """
    CREATE TRIGGER trg_chunks_tsv_update
        BEFORE INSERT OR UPDATE OF content, section_heading
        ON chunks
        FOR EACH ROW
        EXECUTE FUNCTION chunks_tsv_trigger();
    """,
)


SCHEMA_MIGRATION_STATEMENTS = (
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS auth_provider VARCHAR(24) NOT NULL DEFAULT 'local';",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS google_sub VARCHAR(128);",
    "CREATE UNIQUE INDEX IF NOT EXISTS ix_users_google_sub ON users (google_sub) WHERE google_sub IS NOT NULL;",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS email_verified BOOLEAN NOT NULL DEFAULT FALSE;",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS avatar_color VARCHAR(24) NOT NULL DEFAULT '#d9531e';",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS avatar_icon VARCHAR(24) NOT NULL DEFAULT 'initials';",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS avatar_image TEXT;",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS user_id UUID REFERENCES users(id) ON DELETE CASCADE;",
    "CREATE INDEX IF NOT EXISTS ix_documents_user_id ON documents (user_id);",
    "DROP INDEX IF EXISTS ix_documents_file_hash;",
    "CREATE INDEX IF NOT EXISTS ix_documents_file_hash ON documents (file_hash);",
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_owner_hash
        ON documents (COALESCE(user_id, '00000000-0000-0000-0000-000000000000'::uuid), file_hash);
    """,
)


async def init_db() -> None:
    """Enable pgvector extension, create tables, run idempotent migrations, and install trigger."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.run_sync(Base.metadata.create_all)
        for stmt in SCHEMA_MIGRATION_STATEMENTS:
            await conn.execute(text(stmt))
        for stmt in TSVECTOR_TRIGGER_STATEMENTS:
            await conn.execute(text(stmt))
    logger.info("Database initialized (pgvector enabled, schema, migrations, and trigger verified).")


async def dispose_db() -> None:
    """Dispose the SQLAlchemy connection pool cleanly on shutdown."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("Database connection pool disposed.")


async def check_db_health() -> dict[str, object]:
    """Verify PostgreSQL connectivity and pgvector availability."""
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            ext_result = await conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
            pgvector_version = ext_result.scalar_one_or_none()
        return {
            "connected": True,
            "pgvector_enabled": pgvector_version is not None,
            "pgvector_version": pgvector_version,
        }
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return {
            "connected": False,
            "pgvector_enabled": False,
            "error": str(exc),
        }
