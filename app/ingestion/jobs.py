"""User-scoped background ingestion job tracker for large PDFs & multi-file uploads."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field

from app.db.database import get_session_factory
from app.ingestion.service import ingest_bytes

logger = logging.getLogger(__name__)

_JOB_TTL_SECONDS = 3600.0
_MAX_JOBS = 500
_ACTIVE_STATUSES = {"queued", "parsing", "embedding", "indexing"}


@dataclass(slots=True)
class IngestJob:
    """Tracks live progress and final result of an asynchronous ingestion job."""

    job_id: str
    user_id: str
    filename: str
    status: str = "queued"
    progress_pct: int = 5
    message: str = "Queued for indexing..."
    result: dict | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)

    def to_public_dict(self) -> dict:
        """Serialize job fields safe for client status polling."""
        raw = asdict(self)
        raw.pop("created_at", None)
        raw.pop("updated_at", None)
        return raw


class IngestJobStore:
    """Thread-safe in-memory job registry scoped by user_id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, IngestJob] = {}

    def _prune_expired(self, now: float) -> None:
        expired = [
            jid for jid, job in self._jobs.items() if (now - job.updated_at) > _JOB_TTL_SECONDS
        ]
        for jid in expired:
            del self._jobs[jid]
        if len(self._jobs) >= _MAX_JOBS:
            by_oldest = sorted(self._jobs.items(), key=lambda item: item[1].updated_at)
            for jid, _ in by_oldest[: len(self._jobs) - _MAX_JOBS + 1]:
                self._jobs.pop(jid, None)

    def count_active_jobs(self, user_id: uuid.UUID) -> int:
        uid = str(user_id)
        with self._lock:
            self._prune_expired(time.monotonic())
            return sum(
                1 for job in self._jobs.values() if job.user_id == uid and job.status in _ACTIVE_STATUSES
            )

    def create_job(self, user_id: uuid.UUID, filename: str) -> IngestJob:
        now = time.monotonic()
        job = IngestJob(
            job_id=uuid.uuid4().hex,
            user_id=str(user_id),
            filename=filename,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._prune_expired(now)
            self._jobs[job.job_id] = job
        return job

    def update_job(self, job_id: str, **updates) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            for key, val in updates.items():
                if hasattr(job, key):
                    setattr(job, key, val)
            job.updated_at = time.monotonic()

    def get_job(self, job_id: str) -> IngestJob | None:
        with self._lock:
            self._prune_expired(time.monotonic())
            return self._jobs.get(job_id)


_job_store: IngestJobStore | None = None


def get_ingest_job_store() -> IngestJobStore:
    """Return process-wide IngestJobStore singleton."""
    global _job_store
    if _job_store is None:
        _job_store = IngestJobStore()
    return _job_store


async def run_background_ingest_job(
    job_id: str,
    user_id: uuid.UUID,
    filename: str,
    data: bytes,
    session_factory=None,
) -> None:
    """Execute document ingestion in a fresh DB session and update live job progress."""
    store = get_ingest_job_store()
    factory = session_factory or get_session_factory()

    def _on_progress(stage: str, pct: int, msg: str) -> None:
        store.update_job(job_id, status=stage, progress_pct=pct, message=msg)

    try:
        async with factory() as db:
            res = await ingest_bytes(
                db=db,
                filename=filename,
                data=data,
                user_id=user_id,
                progress_cb=_on_progress,
            )
        store.update_job(
            job_id,
            status="done",
            progress_pct=100,
            message="Ready to ask questions!",
            result={
                "document_id": str(res.document_id),
                "filename": res.filename,
                "file_hash": res.file_hash,
                "content_type": res.content_type,
                "page_count": res.page_count,
                "chunk_count": res.chunk_count,
                "deduplicated": res.deduplicated,
                "ingest_ms": res.ingest_ms,
            },
        )
    except ValueError as exc:
        store.update_job(
            job_id,
            status="failed",
            progress_pct=100,
            message=str(exc),
            error=str(exc),
        )
    except Exception as exc:
        logger.exception("Background ingest job %s failed for '%s': %s", job_id, filename, exc)
        msg = "Document indexing failed unexpectedly. Please check the file and try again."
        store.update_job(job_id, status="failed", progress_pct=100, message=msg, error=msg)
