"""Application configuration via Pydantic BaseSettings."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized typed configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "AskPage — Evaluated Hybrid RAG & Citation Engine"
    app_version: str = "0.1.0"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"

    # PostgreSQL + pgvector
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/hybrid_rag"
    db_pool_size: int = 10
    db_max_overflow: int = 20

    # Embeddings & Reranking
    embedding_provider: Literal["auto", "fastembed", "local", "hf_api"] = "auto"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 16
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embedding_device: str = "cpu"
    enable_model_warmup: bool = False
    enable_local_reranker: bool = True
    low_memory_mode: bool = False
    torch_num_threads: int = 1
    hf_token: str | None = None
    hf_embeddings_url: str = (
        "https://router.huggingface.co/hf-inference/models/BAAI/bge-small-en-v1.5/pipeline/feature-extraction"
    )

    # Ingestion & Chunking
    chunk_target_tokens: int = 450
    chunk_overlap_tokens: int = 60
    max_upload_mb: int = 25
    max_docs_per_user: int = 25

    # Rate Limiting (Per User)
    query_rate_limit_per_min: int = 30
    ingest_rate_limit_per_hour: int = 20

    # Retrieval & Reranking
    retrieval_top_k_dense: int = 20
    retrieval_top_k_sparse: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 15
    final_top_k: int = 5
    rerank_score_threshold: float = 0.25

    # LLM Provider Abstraction
    llm_provider: Literal["groq", "gemini", "claude"] = "groq"
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    llm_timeout_seconds: float = 30.0

    # Provider API Keys
    groq_api_key: str | None = None
    gemini_api_key: str | None = None
    anthropic_api_key: str | None = None

    # Observability (Langfuse - optional, graceful no-op if unset)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Authentication & Authorization
    jwt_secret_key: str = "dev-insecure-secret-change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440
    google_client_id: str | None = None
    allow_password_signup_with_google: bool = False
    cors_origins: str = (
        "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5173,http://localhost:5173"
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Return normalized list of configured CORS origins (without trailing slashes)."""
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    @property
    def langfuse_enabled(self) -> bool:
        """Return True when both Langfuse keys are configured."""
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
