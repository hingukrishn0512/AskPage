"""FastAPI v1 endpoints: ingestion, documents, RAG query (JSON + SSE), history, benchmarks & metrics."""

from __future__ import annotations

import asyncio
import inspect
import json
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.rate_limit import enforce_rate_limit
from app.auth.security import get_current_user
from app.config import get_settings
from app.db.database import get_db, get_session_factory
from app.db.models import QueryHistory, User
from app.generation.llm_client import LLMConfigurationError
from app.generation.rag_pipeline import (
    QueryRequest,
    QueryResponse,
    run_rag_query,
    stream_rag_query,
)
from app.ingestion.jobs import get_ingest_job_store, run_background_ingest_job
from app.ingestion.parser import detect_content_type
from app.ingestion.service import (
    count_corpus,
    delete_document,
    ingest_bytes,
    list_documents,
)
from app.observability.telemetry import get_metrics_store, summarize_telemetry_dicts

router = APIRouter(tags=["RAG API v1"])
_BACKGROUND_TASKS: set[asyncio.Task] = set()

_SAMPLE_POLICY_DOC = b"""# Northwind Remote & Travel Expense Policy (2026)

<!-- page: 1 -->
## 1. Daily Meals & Per Diem Allowances

Full-time employees traveling on approved company business may expense daily meals up to **$65 USD per day** within the United States and **$80 USD equivalent** internationally.

- **Lunch Limit:** Single-meal business lunches are capped at **$25 USD per person**, including tax and gratuity.
- **Receipts Required:** Itemized receipts are mandatory for any meal expense above **$15 USD**.
- **Alcohol & Entertainment:** Alcoholic beverages are not reimbursable under standard travel budgets unless pre-approved in writing by a Department VP for a client dinner.

<!-- page: 2 -->
## 2. Contractor Forms & Tax Compliance (Form W-9)

Before Finance can release payment to any US-based independent contractor, speaker, or vendor, a completed and signed **Form W-9** must be uploaded to the vendor portal at least **5 business days** prior to the first invoice due date.

- **Form W-9 Rule:** Invoices submitted without a verified Form W-9 on file are automatically placed on compliance hold until the tax form is received.
- **Foreign Vendors:** Non-US contractors must submit Form W-8BEN or W-8BEN-E instead of Form W-9.

<!-- page: 3 -->
## 3. Lodging, Flights & Non-Reimbursable Items

- **Hotel Cap:** Standard nightly lodging is reimbursed up to **$240/night** (before taxes) in tier-1 metro areas and **$180/night** elsewhere.
- **Flights:** Economy class must be booked at least **14 days** in advance for domestic trips.
- **Non-Reimbursable Purchases:** Personal leisure gear, spa services, traffic fines, airline lounge memberships, and vacation extensions are strictly excluded from reimbursement.
"""


async def _enforce_doc_quota(db: AsyncSession, user_id: uuid.UUID, max_docs: int) -> None:
    """Prevent unbounded document uploads per account."""
    try:
        doc_count, _ = await count_corpus(db, user_id=user_id, include_shared=False)
    except Exception:
        return
    if isinstance(doc_count, int) and doc_count >= max_docs:
        raise HTTPException(
            status_code=400,
            detail=f"Document limit reached ({max_docs} files). Please delete an old file before uploading a new one.",
        )


def _sanitize_upload_filename(filename: str) -> str:
    """Strip directory traversal components, control characters, and enforce length cap."""
    base = filename.replace("\\", "/").split("/")[-1]
    cleaned = "".join(ch for ch in base if ord(ch) >= 32 and ord(ch) != 127).strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    if len(cleaned) > 160:
        stem = Path(cleaned).stem[:140]
        suffix = Path(cleaned).suffix[:16]
        cleaned = f"{stem}{suffix}"
    return cleaned


def _validate_upload_bytes(filename: str | None, raw: bytes, max_mb: int) -> str:
    """Validate upload filename, size, extension, and PDF header before queuing."""
    if not filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    safe_name = _sanitize_upload_filename(filename)
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > max_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {max_mb} MB limit.")
    try:
        ctype = detect_content_type(safe_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if ctype == "pdf" and b"%PDF" not in raw[:1024]:
        raise HTTPException(status_code=400, detail="Invalid PDF file: missing %PDF signature.")
    return safe_name


class IngestResponse(BaseModel):
    """Response returned after document upload & indexing."""

    document_id: str
    filename: str
    file_hash: str
    content_type: str
    page_count: int
    chunk_count: int
    deduplicated: bool
    ingest_ms: float


class DocumentSummary(BaseModel):
    """Metadata summary for an indexed document."""

    document_id: str
    filename: str
    file_hash: str
    content_type: str
    page_count: int
    chunk_count: int
    is_shared: bool
    created_at: str


class HistoryItem(BaseModel):
    """Saved per-user query history record."""

    id: str
    query: str
    mode: str
    answer: str
    abstained: bool
    citations: list[dict]
    telemetry: dict
    created_at: str


def _load_latest_benchmark() -> dict | None:
    eval_json = (
        Path(__file__).resolve().parent.parent.parent / "evals" / "results" / "latest_benchmark.json"
    )
    if not eval_json.exists():
        return None
    try:
        return json.loads(eval_json.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/benchmarks")
async def get_public_benchmarks():
    """Publicly expose the latest saved ablation benchmark table and live registered user count."""
    active_users: int | None = None
    settings = get_settings()
    if settings.app_env != "test":
        try:
            factory = get_session_factory()
            async with factory() as db:
                active_users = int(
                    (await db.execute(select(func.count(User.id)))).scalar_one()
                )
        except Exception:
            active_users = None
    return {
        "latest_benchmark": _load_latest_benchmark(),
        "active_users": active_users,
    }


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_document(
    file: Annotated[UploadFile, File(...)],
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Upload and index a PDF, Markdown, or text document under the authenticated user's account."""
    settings = get_settings()
    enforce_rate_limit(
        f"ingest:{current_user.id}",
        max_attempts=settings.ingest_rate_limit_per_hour,
        window_sec=3600.0,
        detail="Hourly upload limit reached. Please wait before uploading more files.",
    )
    raw = await file.read()
    filename = _validate_upload_bytes(file.filename, raw, settings.max_upload_mb)
    await _enforce_doc_quota(db, current_user.id, settings.max_docs_per_user)

    try:
        res = await ingest_bytes(
            db=db, filename=filename, data=raw, user_id=current_user.id
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        document_id=str(res.document_id),
        filename=res.filename,
        file_hash=res.file_hash,
        content_type=res.content_type,
        page_count=res.page_count,
        chunk_count=res.chunk_count,
        deduplicated=res.deduplicated,
        ingest_ms=res.ingest_ms,
    )


@router.post("/ingest/async", status_code=status.HTTP_202_ACCEPTED)
async def ingest_document_async(
    file: Annotated[UploadFile, File(...)],
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Queue a document for background indexing and return a job_id for progress polling."""
    settings = get_settings()
    enforce_rate_limit(
        f"ingest:{current_user.id}",
        max_attempts=settings.ingest_rate_limit_per_hour,
        window_sec=3600.0,
        detail="Hourly upload limit reached. Please wait before uploading more files.",
    )
    raw = await file.read()
    filename = _validate_upload_bytes(file.filename, raw, settings.max_upload_mb)
    await _enforce_doc_quota(db, current_user.id, settings.max_docs_per_user)

    store = get_ingest_job_store()
    if store.count_active_jobs(current_user.id) >= 3:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many files indexing simultaneously. Please wait for current uploads to finish.",
        )
    job = store.create_job(user_id=current_user.id, filename=filename)
    task = asyncio.create_task(
        run_background_ingest_job(
            job_id=job.job_id,
            user_id=current_user.id,
            filename=filename,
            data=raw,
        )
    )
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return job.to_public_dict()


@router.get("/ingest/jobs/{job_id}")
async def get_ingest_job_status(
    job_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Poll live progress of an asynchronous document indexing job owned by current_user."""
    job = get_ingest_job_store().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Ingestion job not found or expired.")
    if job.user_id != str(current_user.id) and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Not authorized to view this job.")
    return job.to_public_dict()


@router.post("/documents/sample", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def load_sample_document(
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Index a built-in 3-page sample policy document into the user's private vault."""
    settings = get_settings()
    enforce_rate_limit(
        f"ingest:{current_user.id}",
        max_attempts=settings.ingest_rate_limit_per_hour,
        window_sec=3600.0,
        detail="Hourly upload limit reached. Please wait before uploading more files.",
    )
    await _enforce_doc_quota(db, current_user.id, settings.max_docs_per_user)
    res = await ingest_bytes(
        db=db,
        filename="AskPage_Sample_Travel_Policy.md",
        data=_SAMPLE_POLICY_DOC,
        user_id=current_user.id,
    )
    return IngestResponse(
        document_id=str(res.document_id),
        filename=res.filename,
        file_hash=res.file_hash,
        content_type=res.content_type,
        page_count=res.page_count,
        chunk_count=res.chunk_count,
        deduplicated=res.deduplicated,
        ingest_ms=res.ingest_ms,
    )


@router.get("/documents", response_model=list[DocumentSummary])
async def get_documents(
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    include_shared: Annotated[bool, Query()] = True,
):
    """List documents owned by the authenticated user (plus optional shared demo corpus)."""
    docs = await list_documents(db, user_id=current_user.id, include_shared=include_shared)
    return [
        DocumentSummary(
            document_id=str(d.id),
            filename=d.filename,
            file_hash=d.file_hash,
            content_type=d.content_type,
            page_count=d.page_count,
            chunk_count=d.chunk_count,
            is_shared=(d.user_id is None),
            created_at=d.created_at.isoformat(),
        )
        for d in docs
    ]


@router.delete("/documents/{document_id}")
async def remove_document(
    document_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Delete an indexed document after verifying ownership authorization."""
    try:
        deleted = await delete_document(
            db,
            document_id,
            user_id=current_user.id,
            is_admin=(current_user.role == "admin"),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "deleted", "document_id": str(document_id)}


@router.post("/query", response_model=QueryResponse)
async def query_rag(
    req: QueryRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Run user-scoped retrieval (+ reranking) and return grounded answer, citations & history."""
    settings = get_settings()
    enforce_rate_limit(
        f"query:{current_user.id}",
        max_attempts=settings.query_rate_limit_per_min,
        window_sec=60.0,
        detail="Too many questions in a short burst. Please wait a few seconds and try again.",
    )
    try:
        return await run_rag_query(db=db, req=req, user_id=current_user.id)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/query/stream")
async def query_rag_stream(
    req: QueryRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Stream user-scoped grounded tokens via SSE followed by citations, telemetry & history persistence."""
    settings = get_settings()
    enforce_rate_limit(
        f"query:{current_user.id}",
        max_attempts=settings.query_rate_limit_per_min,
        window_sec=60.0,
        detail="Too many questions in a short burst. Please wait a few seconds and try again.",
    )
    return StreamingResponse(
        stream_rag_query(db=db, req=req, user_id=current_user.id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history", response_model=list[HistoryItem])
async def get_user_history(
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
):
    """Return the authenticated user's saved query history ordered newest first."""
    stmt = (
        select(QueryHistory)
        .where(QueryHistory.user_id == current_user.id)
        .order_by(QueryHistory.created_at.desc())
        .limit(limit)
    )
    rows = (await db.execute(stmt)).scalars().all()
    return [
        HistoryItem(
            id=str(r.id),
            query=r.query,
            mode=r.mode,
            answer=r.answer,
            abstained=r.abstained,
            citations=r.citations_json or [],
            telemetry=r.telemetry_json or {},
            created_at=r.created_at.isoformat(),
        )
        for r in rows
    ]


@router.delete("/history/{history_id}")
async def delete_history_item(
    history_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Delete one saved history record belonging to the authenticated user."""
    stmt = select(QueryHistory).where(QueryHistory.id == history_id)
    item = (await db.execute(stmt)).scalar_one_or_none()
    if item is None:
        raise HTTPException(status_code=404, detail="History record not found.")
    if item.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Not authorized to delete this record.")
    await db.delete(item)
    await db.commit()
    return {"status": "deleted", "id": str(history_id)}


@router.delete("/history")
async def clear_user_history(
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Clear all saved query history for the authenticated user."""
    await db.execute(delete(QueryHistory).where(QueryHistory.user_id == current_user.id))
    await db.commit()
    get_metrics_store().clear_user(str(current_user.id))
    return {"status": "cleared"}


@router.get("/metrics")
async def get_metrics(
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Return user-scoped live telemetry summary, corpus counts, and ablation benchmark report."""
    summary: dict | None = None
    try:
        stmt = (
            select(QueryHistory)
            .where(QueryHistory.user_id == current_user.id)
            .order_by(QueryHistory.created_at.desc())
            .limit(500)
        )
        res = await db.execute(stmt)
        scalars_obj = res.scalars()
        if inspect.iscoroutine(scalars_obj):
            scalars_obj.close()
        else:
            rows = scalars_obj.all()
            if isinstance(rows, list):
                telemetry_rows = [
                    r.telemetry_json for r in rows if isinstance(r.telemetry_json, dict)
                ]
                summary = summarize_telemetry_dicts(telemetry_rows)
    except Exception:
        summary = None

    if summary is None:
        summary = get_metrics_store().summary(user_id=str(current_user.id))

    try:
        doc_count, chunk_count = await count_corpus(
            db, user_id=current_user.id, include_shared=False
        )
        summary["corpus"] = {"documents": doc_count, "chunks": chunk_count}
    except Exception:
        summary["corpus"] = {"documents": None, "chunks": None}

    summary["latest_benchmark"] = _load_latest_benchmark()
    return summary
