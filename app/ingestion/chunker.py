"""Structure-aware and token-aware overlapping text chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.ingestion.parser import ParsedDocument

HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")


@dataclass(slots=True)
class ChunkPayload:
    """Single chunk prepared for embedding and PostgreSQL storage."""

    chunk_index: int
    content: str
    token_count: int
    page_number: int
    section_heading: str | None
    metadata_json: dict = field(default_factory=dict)


class TokenCounter:
    """Counts tokens using tiktoken cl100k_base with an offline word-piece fallback."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding = None
        try:
            import tiktoken

            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._encoding = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text, disallowed_special=()))
        return max(1, int(len(text.split()) * 1.3))


def _split_into_sections(page_text: str, active_heading: str | None) -> list[tuple[str | None, str]]:
    """Split a page's text into (section_heading, section_body) blocks."""
    sections: list[tuple[str | None, str]] = []
    current_heading = active_heading
    buffer: list[str] = []

    for line in page_text.splitlines():
        match = HEADING_LINE_RE.match(line.strip())
        if match:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_heading, body))
                buffer.clear()
            current_heading = match.group(2).strip()
            buffer.append(line.strip())
        else:
            buffer.append(line)

    trailing = "\n".join(buffer).strip()
    if trailing:
        sections.append((current_heading, trailing))

    return sections


def _split_atomic_units(text: str, counter: TokenCounter, max_tokens: int) -> list[str]:
    """Split text into paragraphs and sentences without breaking sentences unless oversized."""
    units: list[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    for para in paragraphs:
        if counter.count(para) <= max_tokens:
            units.append(para)
            continue

        # Preserve markdown tables or code fences intact if possible, else sentence split
        if para.startswith("```") or para.lstrip().startswith("|"):
            lines = [ln for ln in para.splitlines() if ln.strip()]
            units.extend(lines)
            continue

        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for sent in sentences:
            if counter.count(sent) <= max_tokens:
                units.append(sent)
            else:
                # Last resort word-window split for anomalously long run-on sentences
                words = sent.split()
                step = max(20, int(max_tokens * 0.7))
                for i in range(0, len(words), step):
                    units.append(" ".join(words[i : i + step]))

    return units


def chunk_document(
    parsed: ParsedDocument,
    target_tokens: int = 450,
    overlap_tokens: int = 60,
) -> list[ChunkPayload]:
    """
    Split a ParsedDocument into structure-preserving, token-bounded overlapping chunks.
    Maintains page numbers and the latest Markdown/PDF section heading across pages.
    """
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive.")
    if overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be >= 0 and < target_tokens.")

    counter = TokenCounter()
    chunks: list[ChunkPayload] = []
    running_heading: str | None = None
    chunk_idx = 0

    for page in parsed.pages:
        sections = _split_into_sections(page.text, running_heading)
        for heading, section_text in sections:
            if heading:
                running_heading = heading

            units = _split_atomic_units(section_text, counter, target_tokens)
            if not units:
                continue

            current_units: list[str] = []
            current_tokens = 0

            for unit in units:
                unit_tokens = counter.count(unit)
                if current_units and current_tokens + unit_tokens > target_tokens:
                    chunk_text = "\n\n".join(current_units).strip()
                    chunks.append(
                        ChunkPayload(
                            chunk_index=chunk_idx,
                            content=chunk_text,
                            token_count=counter.count(chunk_text),
                            page_number=page.page_number,
                            section_heading=heading,
                            metadata_json={
                                "filename": parsed.filename,
                                "content_type": parsed.content_type,
                                "page": page.page_number,
                                "section": heading,
                            },
                        )
                    )
                    chunk_idx += 1

                    # Retain trailing units up to overlap_tokens
                    overlap_units: list[str] = []
                    overlap_tok_sum = 0
                    for prev_unit in reversed(current_units):
                        prev_tok = counter.count(prev_unit)
                        if overlap_tok_sum + prev_tok <= overlap_tokens:
                            overlap_units.insert(0, prev_unit)
                            overlap_tok_sum += prev_tok
                        else:
                            break

                    current_units = overlap_units
                    current_tokens = overlap_tok_sum

                current_units.append(unit)
                current_tokens += unit_tokens

            if current_units:
                chunk_text = "\n\n".join(current_units).strip()
                chunks.append(
                    ChunkPayload(
                        chunk_index=chunk_idx,
                        content=chunk_text,
                        token_count=counter.count(chunk_text),
                        page_number=page.page_number,
                        section_heading=heading,
                        metadata_json={
                            "filename": parsed.filename,
                            "content_type": parsed.content_type,
                            "page": page.page_number,
                            "section": heading,
                        },
                    )
                )
                chunk_idx += 1

    return chunks
