"""Structure-aware PDF, Markdown, and text document parser."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
MAX_PDF_PAGES = 500


@dataclass(slots=True)
class ParsedPage:
    """Extracted text content for a single logical or PDF page."""

    page_number: int
    text: str
    headings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ParsedDocument:
    """Structured extraction result for an uploaded document."""

    filename: str
    file_hash: str
    content_type: str
    page_count: int
    pages: list[ParsedPage]


def compute_file_hash(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def detect_content_type(filename: str) -> str:
    """Normalize supported document extensions to 'pdf', 'md', or 'txt'."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if ext == ".pdf":
        return "pdf"
    if ext in {".md", ".markdown"}:
        return "md"
    return "txt"


def _extract_headings(text: str) -> list[str]:
    return [m.group(2).strip() for m in HEADING_RE.finditer(text)]


def _parse_pdf_bytes(data: bytes) -> list[ParsedPage]:
    """Extract per-page markdown/text from PDF bytes using PyMuPDF + pymupdf4llm."""
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    pages: list[ParsedPage] = []

    try:
        if len(doc) > MAX_PDF_PAGES:
            raise ValueError(
                f"PDF exceeds maximum supported page limit ({MAX_PDF_PAGES} pages)."
            )
        # Use structure-aware pymupdf4llm for short/medium documents (<= 30 pages);
        # switch to native fitz page extraction for large books (500+ pages) to stay sub-second.
        if len(doc) <= 30:
            try:
                import pymupdf4llm

                md_pages = pymupdf4llm.to_markdown(doc, page_chunks=True, show_progress=False)
                for idx, page_dict in enumerate(md_pages):
                    meta = page_dict.get("metadata", {}) or {}
                    raw_page_num = meta.get("page", idx + 1)
                    # pymupdf4llm sometimes emits 0-based or 1-based depending on version;
                    # enforce deterministic 1-indexed page numbers matching idx + 1
                    page_num = idx + 1 if raw_page_num in (idx, idx + 1) else idx + 1
                    text = (page_dict.get("text") or "").strip()
                    if text:
                        pages.append(
                            ParsedPage(
                                page_number=page_num,
                                text=text,
                                headings=_extract_headings(text),
                            )
                        )
            except Exception as exc:
                logger.warning("pymupdf4llm extraction fallback to fitz plain text: %s", exc)
                pages.clear()

        if not pages:
            for idx in range(len(doc)):
                text = doc[idx].get_text("text").strip()
                if text:
                    pages.append(
                        ParsedPage(
                            page_number=idx + 1,
                            text=text,
                            headings=_extract_headings(text),
                        )
                    )
    finally:
        doc.close()

    return pages


def _parse_text_bytes(data: bytes) -> list[ParsedPage]:
    """Extract pages from UTF-8 Markdown or plain text (supporting form-feed/page markers)."""
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        return []

    # Support explicit page breaks (\f or <!-- page: N -->) if present
    page_marker_re = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)
    if "\f" in text:
        raw_pages = [p.strip() for p in text.split("\f") if p.strip()]
        return [
            ParsedPage(page_number=i + 1, text=p, headings=_extract_headings(p))
            for i, p in enumerate(raw_pages)
        ]

    if page_marker_re.search(text):
        parts = page_marker_re.split(text)
        pages: list[ParsedPage] = []
        # parts = [prefix, num1, body1, num2, body2, ...]
        if parts[0].strip():
            pages.append(
                ParsedPage(
                    page_number=1,
                    text=parts[0].strip(),
                    headings=_extract_headings(parts[0]),
                )
            )
        for i in range(1, len(parts) - 1, 2):
            p_num = int(parts[i])
            p_body = parts[i + 1].strip()
            if p_body:
                pages.append(
                    ParsedPage(
                        page_number=p_num,
                        text=p_body,
                        headings=_extract_headings(p_body),
                    )
                )
        return pages

    return [ParsedPage(page_number=1, text=text, headings=_extract_headings(text))]


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    """Parse raw uploaded bytes into a structured ParsedDocument with page numbers."""
    if not data:
        raise ValueError("Uploaded file is empty.")

    content_type = detect_content_type(filename)
    file_hash = compute_file_hash(data)

    if content_type == "pdf":
        if b"%PDF" not in data[:1024]:
            raise ValueError("Invalid PDF file: missing %PDF signature.")
        pages = _parse_pdf_bytes(data)
    else:
        pages = _parse_text_bytes(data)

    if not pages:
        if content_type == "pdf":
            raise ValueError(
                f"'{filename}' appears to contain scanned images with no selectable text "
                "(OCR is not supported yet). Please upload a text-based PDF, Markdown, or TXT file."
            )
        raise ValueError(f"No extractable text found in '{filename}'.")

    safe_name = re.sub(r"[\x00-\x1f\x7f]+", "_", Path(filename).name).strip() or "document"
    return ParsedDocument(
        filename=safe_name,
        file_hash=file_hash,
        content_type=content_type,
        page_count=max(p.page_number for p in pages),
        pages=pages,
    )
