"""Unit tests for Milestone 2: PDF/MD/TXT parsing, structure-aware chunking, and SHA-256 deduplication."""

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pymupdf
import pytest

from app.ingestion.chunker import TokenCounter, chunk_document
from app.ingestion.parser import compute_file_hash, detect_content_type, parse_document
from app.ingestion.service import ingest_bytes


def _make_sample_pdf_bytes() -> bytes:
    """Create a real 2-page PDF in memory using PyMuPDF with wrapped text boxes."""
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_textbox(
        pymupdf.Rect(50, 50, 540, 750),
        "# Hybrid Retrieval Overview\n\n"
        "Reciprocal Rank Fusion merges dense vector similarity rankings with sparse BM25 lexical rankings. "
        "It uses a smoothing constant k=60 so top ranks dominate without single-retriever outliers overpowering results.",
        fontsize=11,
    )
    p2 = doc.new_page()
    p2.insert_textbox(
        pymupdf.Rect(50, 50, 540, 750),
        "## Cross-Encoder Reranking\n\n"
        "Cross-encoders jointly attend over the query and candidate chunk text. "
        "When the maximum reranker score falls below the relevance threshold, the engine must abstain.",
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_detect_content_type():
    assert detect_content_type("paper.PDF") == "pdf"
    assert detect_content_type("notes.md") == "md"
    assert detect_content_type("readme.markdown") == "md"
    assert detect_content_type("log.txt") == "txt"
    with pytest.raises(ValueError, match="Unsupported file extension"):
        detect_content_type("archive.zip")
    with pytest.raises(ValueError, match="%PDF signature"):
        parse_document("spoofed.pdf", b"MZ-not-actually-a-pdf-payload")


def test_parse_pdf_preserves_pages():
    pdf_bytes = _make_sample_pdf_bytes()
    parsed = parse_document("architecture.pdf", pdf_bytes)
    assert parsed.filename == "architecture.pdf"
    assert parsed.content_type == "pdf"
    assert parsed.page_count == 2
    assert len(parsed.pages) == 2
    assert parsed.pages[0].page_number == 1
    assert parsed.pages[1].page_number == 2
    assert "Reciprocal Rank Fusion" in parsed.pages[0].text
    assert "Cross-Encoder Reranking" in parsed.pages[1].text


def test_parse_markdown_with_page_markers_and_headings():
    md_text = (
        b"# System Architecture\n\nIntro section.\n\n"
        b"<!-- page: 2 -->\n"
        b"## Database Layer\n\nUses pgvector with HNSW cosine index."
    )
    parsed = parse_document("spec.md", md_text)
    assert parsed.content_type == "md"
    assert parsed.page_count == 2
    assert parsed.pages[0].headings == ["System Architecture"]
    assert parsed.pages[1].page_number == 2
    assert parsed.pages[1].headings == ["Database Layer"]


def test_compute_file_hash_deterministic():
    b = b"hello world"
    assert compute_file_hash(b) == compute_file_hash(b)
    assert len(compute_file_hash(b)) == 64


async def test_ingest_bytes_skips_duplicate_hash():
    existing_doc = SimpleNamespace(
        id=uuid.uuid4(),
        filename="architecture.pdf",
        file_hash=compute_file_hash(b"same content"),
        content_type="pdf",
        page_count=2,
        chunk_count=5,
    )
    fake_result = SimpleNamespace(scalar_one_or_none=lambda: existing_doc)
    mock_db = AsyncMock()
    mock_db.execute = AsyncMock(return_value=fake_result)

    mock_embedder = AsyncMock()
    res = await ingest_bytes(mock_db, "architecture.pdf", b"same content", embedder=mock_embedder)
    assert res.deduplicated is True
    assert res.document_id == existing_doc.id
    assert res.chunk_count == 5
    mock_db.add.assert_not_called()


def test_chunk_document_token_bounds_and_overlap():
    sentences = [
        f"Sentence number {i} discusses hybrid retrieval with pgvector HNSW indexes and BM25 lexical scoring."
        for i in range(45)
    ]
    md = (
        "# Retrieval Architecture\n\n"
        + " ".join(sentences[:25])
        + "\n\n## Reranking Stage\n\n"
        + " ".join(sentences[25:])
    ).encode("utf-8")

    parsed = parse_document("guide.md", md)
    chunks = chunk_document(parsed, target_tokens=150, overlap_tokens=30)

    assert len(chunks) >= 3
    counter = TokenCounter()
    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert ch.page_number == 1
        assert ch.token_count > 0
        assert counter.count(ch.content) <= 180

    headings = [c.section_heading for c in chunks]
    assert "Retrieval Architecture" in headings
    assert "Reranking Stage" in headings

    same_sec_pairs = [
        (chunks[i], chunks[i + 1])
        for i in range(len(chunks) - 1)
        if chunks[i].section_heading == chunks[i + 1].section_heading
    ]
    assert same_sec_pairs, "Expected multi-chunk section to test overlap"
    first, second = same_sec_pairs[0]
    first_tail_words = set(first.content.split()[-12:])
    second_head_words = set(second.content.split()[:25])
    assert len(first_tail_words & second_head_words) >= 3


def test_scanned_pdf_raises_friendly_message():
    doc = pymupdf.open()
    doc.new_page()  # Blank/image-only page with zero selectable text
    empty_pdf_bytes = doc.tobytes()
    doc.close()

    with pytest.raises(ValueError, match="scanned images with no selectable text"):
        parse_document("scanned_scan.pdf", empty_pdf_bytes)
