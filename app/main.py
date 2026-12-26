"""FastAPI application entrypoint, lifespan management, CORS, and healthcheck."""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from app.api.auth_routes import router as auth_v1_router
from app.api.routes import router as api_v1_router
from app.config import get_settings
from app.db.database import check_db_health, dispose_db, init_db

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Healthcheck schema reporting API and database readiness."""

    status: str
    app_name: str
    version: str
    environment: str
    database: dict[str, object]


def _warmup_models_sync() -> None:
    """Warm embedding and reranker models off the event loop."""
    from app.retrieval.embedder import get_embedder
    from app.retrieval.reranker import get_reranker

    get_embedder().embed_query("warmup")
    get_reranker().score_pairs("warmup", ["warmup context"])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema on startup, warm models asynchronously, and dispose pool on shutdown."""
    logger.info("Starting %s v%s (%s)", settings.app_name, settings.app_version, settings.app_env)
    if settings.app_env == "production" and (
        settings.jwt_secret_key
        in {
            "dev-insecure-secret-change-me-in-production",
            "change-this-in-production-to-a-long-random-secret",
        }
        or len(settings.jwt_secret_key) < 32
    ):
        raise RuntimeError(
            "Unsafe JWT_SECRET_KEY in production. Set a random secret of at least 32 characters."
        )

    warmup_task: asyncio.Task | None = None
    if settings.app_env != "test":
        try:
            await init_db()
        except Exception as exc:
            logger.error("Database initialization failed during startup: %s", exc)
            if settings.app_env == "production":
                raise

        if settings.enable_model_warmup:
            async def _bg_warmup() -> None:
                try:
                    await asyncio.to_thread(_warmup_models_sync)
                    logger.info("Embedding and Cross-Encoder models warmed up.")
                except Exception as exc:
                    logger.warning("Model warmup skipped: %s", exc)

            warmup_task = asyncio.create_task(_bg_warmup())
        else:
            logger.info("Model warmup disabled (lazy load on first request to save RAM).")

    yield

    if warmup_task and not warmup_task.done():
        warmup_task.cancel()
    await dispose_db()
    logger.info("Shutdown complete.")


_is_prod = settings.app_env == "production"
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Production-grade Evaluated Hybrid RAG & Citation Engine with pgvector, "
        "BM25/tsvector RRF, Cross-Encoder Reranking, Observability, and Automated Evaluation."
    ),
    docs_url=None if _is_prod else "/docs",
    redoc_url=None if _is_prod else "/redoc",
    openapi_url=None if _is_prod else "/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attach baseline OWASP HTTP security headers and prevent caching of private API routes."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Permitted-Cross-Domain-Policies", "none")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if not request.url.path.startswith(("/docs", "/redoc", "/openapi.json")):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' https://accounts.google.com; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://accounts.google.com; "
            "font-src 'self' https://fonts.gstatic.com data:; "
            "img-src 'self' data: blob: https://*.googleusercontent.com; "
            "connect-src 'self' https://accounts.google.com; "
            "frame-src https://accounts.google.com; "
            "object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
        )
    if request.headers.get("x-forwarded-proto") == "https":
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )
    if request.url.path.startswith("/api/v1/") and request.url.path != "/api/v1/benchmarks":
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.exception_handler(SQLAlchemyError)
@app.exception_handler(OSError)
async def handle_transient_db_error(_request: Request, exc: Exception):
    """Return structured JSON instead of plain-text 500 on transient database/DNS blips."""
    logger.warning("Transient backend/database error: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Database connection temporarily unavailable. Please try again."},
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def healthcheck():
    """Return service status along with PostgreSQL + pgvector connectivity details."""
    db_status = await check_db_health()
    is_healthy = bool(db_status.get("connected") and db_status.get("pgvector_enabled"))
    payload = HealthResponse(
        status="ok" if is_healthy else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        database=db_status,
    )
    code = status.HTTP_200_OK if is_healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=payload.model_dump())


app.include_router(auth_v1_router, prefix="/api/v1")
app.include_router(api_v1_router, prefix="/api/v1")

# Mount frontend directory when index.html is present (registered after API routes)
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if (frontend_dir / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
