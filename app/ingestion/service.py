"""Document ingestion service orchestrating per-user deduplication, parsing, chunking, and indexing."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import func, insert, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Chunk, Document
from app.ingestion.chunker import ChunkPayload, chunk_document
from app.ingestion.parser import compute_file_hash, parse_document
from app.retrieval.embedder import BaseEmbedder, get_embedder

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestResult:
    """Result summary returned by document ingestion."""

    document_id: uuid.UUID
    filename: str
    file_hash: str
    content_type: str
    page_count: int
    chunk_count: int
    deduplicated: bool
    ingest_ms: float


async def ingest_bytes(
    db: AsyncSession,
    filename: str,
    data: bytes,
    user_id: uuid.UUID | None = None,
    embedder: BaseEmbedder | None = None,
    metadata: dict | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> IngestResult:
    """
    Ingest a PDF, Markdown, or text file scoped to user_id:
    1. Check SHA-256 hash within the user's scope to prevent duplicate re-indexing.
    2. Parse document keeping page numbers and section headings.
    3. Split into overlapping token-bounded chunks.
    4. Batch-embed chunks and persist Document + Chunk rows.
    """
    t0 = time.perf_counter()
    settings = get_settings()
    file_hash = compute_file_hash(data)

    owner_filter = Document.user_id == user_id if user_id is not None else Document.user_id.is_(None)
    existing_stmt = select(Document).where(owner_filter, Document.file_hash == file_hash)
    existing_res = await db.execute(existing_stmt)
    existing_doc = existing_res.scalar_one_or_none()
    if existing_doc is not None:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info("Duplicate upload skipped for '%s' (hash=%s)", filename, file_hash[:12])
        return IngestResult(
            document_id=existing_doc.id,
            filename=existing_doc.filename,
            file_hash=existing_doc.file_hash,
            content_type=existing_doc.content_type,
            page_count=existing_doc.page_count,
            chunk_count=existing_doc.chunk_count,
            deduplicated=True,
            ingest_ms=elapsed_ms,
        )

    # Close the read transaction before heavy CPU parsing/embedding so Neon
    # does not terminate the connection with idle-in-transaction timeout.
    await db.rollback()

    if progress_cb:
        progress_cb("parsing", 15, f"Reading pages from '{filename}'...")

    def _prepare_chunks() -> tuple:
        parsed_doc = parse_document(filename, data)
        payloads: list[ChunkPayload] = chunk_document(
            parsed_doc,
            target_tokens=settings.chunk_target_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        return parsed_doc, payloads

    parsed, chunk_payloads = await asyncio.to_thread(_prepare_chunks)
    if not chunk_payloads:
        raise ValueError(f"Document '{filename}' produced zero chunks after parsing.")

    active_embedder = embedder or get_embedder()
    texts = [c.content for c in chunk_payloads]
    if progress_cb and len(texts) > 64:
        embeddings: list[list[float]] = []
        batch_len = 64
        total_chunks = len(texts)
        for start in range(0, total_chunks, batch_len):
            batch_texts = texts[start : start + batch_len]
            batch_vecs = await asyncio.to_thread(active_embedder.embed_texts, batch_texts)
            embeddings.extend(batch_vecs)
            pct = 30 + int((len(embeddings) / total_chunks) * 55)
            progress_cb(
                "embedding",
                min(pct, 85),
                f"Indexing sections ({len(embeddings)}/{total_chunks} chunks)...",
            )
    else:
        if progress_cb:
            progress_cb(
                "embedding",
                45,
                f"Indexing {len(chunk_payloads)} sections from '{parsed.filename}'...",
            )
        embeddings = await asyncio.to_thread(active_embedder.embed_texts, texts)
    if len(embeddings) != len(chunk_payloads):
        raise RuntimeError(
            f"Embedder returned {len(embeddings)} vectors for {len(chunk_payloads)} chunks."
        )

    if progress_cb:
        progress_cb("indexing", 90, "Saving searchable vectors to your private vault...")

    doc = Document(
        user_id=user_id,
        filename=parsed.filename,
        file_hash=parsed.file_hash,
        content_type=parsed.content_type,
        page_count=parsed.page_count,
        chunk_count=len(chunk_payloads),
        metadata_json=metadata or {},
    )
    db.add(doc)
    await db.flush()

    chunk_dicts = [
        {
            "id": uuid.uuid4(),
            "document_id": doc.id,
            "chunk_index": cp.chunk_index,
            "content": cp.content,
            "token_count": cp.token_count,
            "page_number": cp.page_number,
            "section_heading": cp.section_heading,
            "embedding": emb,
            "metadata_json": cp.metadata_json,
        }
        for cp, emb in zip(chunk_payloads, embeddings, strict=True)
    ]
    batch_size = 200
    for start in range(0, len(chunk_dicts), batch_size):
        await db.execute(insert(Chunk), chunk_dicts[start : start + batch_size])

    await db.commit()
    await db.refresh(doc)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    logger.info(
        "Ingested '%s' (user=%s): pages=%d, chunks=%d, time=%.2fms",
        doc.filename,
        str(user_id) if user_id else "shared",
        doc.page_count,
        doc.chunk_count,
        elapsed_ms,
    )

    return IngestResult(
        document_id=doc.id,
        filename=doc.filename,
        file_hash=doc.file_hash,
        content_type=doc.content_type,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        deduplicated=False,
        ingest_ms=elapsed_ms,
    )


async def list_documents(
    db: AsyncSession,
    user_id: uuid.UUID | None = None,
    include_shared: bool = True,
) -> list[Document]:
    """Return documents visible to user_id ordered newest first."""
    stmt = select(Document)
    if user_id is not None:
        if include_shared:
            stmt = stmt.where(or_(Document.user_id == user_id, Document.user_id.is_(None)))
        else:
            stmt = stmt.where(Document.user_id == user_id)
    stmt = stmt.order_by(Document.created_at.desc())
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def delete_document(
    db: AsyncSession,
    document_id: uuid.UUID,
    user_id: uuid.UUID | None = None,
    is_admin: bool = False,
) -> bool:
    """
    Delete a document and its chunks after enforcing ownership authorization.
    Raises PermissionError if user_id does not own the document (unless admin).
    """
    stmt = select(Document).where(Document.id == document_id)
    result = await db.execute(stmt)
    doc = result.scalar_one_or_none()
    if doc is None:
        return False

    if not is_admin and user_id is not None and doc.user_id != user_id:
        raise PermissionError("You do not have permission to delete this document.")

    await db.delete(doc)
    await db.commit()
    return True


async def count_corpus(
    db: AsyncSession,
    user_id: uuid.UUID | None = None,
    include_shared: bool = True,
) -> tuple[int, int]:
    """Return (document_count, chunk_count) visible to the user."""
    doc_stmt = select(func.count(Document.id))
    chunk_stmt = select(func.count(Chunk.id)).join(Document, Chunk.document_id == Document.id)

    if user_id is not None:
        cond = (
            or_(Document.user_id == user_id, Document.user_id.is_(None))
            if include_shared
            else (Document.user_id == user_id)
        )
        doc_stmt = doc_stmt.where(cond)
        chunk_stmt = chunk_stmt.where(cond)

    doc_cnt = (await db.execute(doc_stmt)).scalar_one()
    chunk_cnt = (await db.execute(chunk_stmt)).scalar_one()
    return int(doc_cnt or 0), int(chunk_cnt or 0)
