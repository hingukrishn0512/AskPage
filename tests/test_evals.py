"""Tests for Milestone 5 evaluation harness, golden dataset integrity, and report formatting."""

import json
from pathlib import Path

from app.retrieval.hybrid_search import RetrievedChunk
from evals.run_eval import (
    EvalModeReport,
    _p95,
    _score_faithfulness,
    _synthesize_grounded_answer,
    format_markdown_report,
)

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "evals" / "golden_dataset.json"


def test_golden_dataset_schema_and_coverage():
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert len(data) >= 25
    categories = {q["category"] for q in data}
    assert {"answerable", "multi_hop", "unanswerable"}.issubset(categories)

    for q in data:
        assert q["question"]
        if q["should_abstain"]:
            assert q["expected_sources"] == []
        else:
            assert len(q["expected_sources"]) >= 1


def test_p95_and_faithfulness_helpers():
    assert _p95([10.0, 20.0, 30.0, 40.0, 100.0]) == 100.0
    assert _p95([]) == 0.0

    chunks = [
        RetrievedChunk(
            chunk_id="1",
            document_id="d1",
            doc_name="doc.md",
            page_number=1,
            section_heading="H1",
            content="AuroraDB uses HNSW m=24 and ef_construction=128 with RRF k=60.",
            rerank_score=0.92,
        )
    ]
    ans, abstained, cites = _synthesize_grounded_answer(
        "What HNSW parameters does AuroraDB use?", chunks, 0.25, "hybrid_rerank"
    )
    assert abstained is False
    assert cites == [("doc.md", 1)]
    assert _score_faithfulness(ans, abstained, chunks) >= 0.8


def test_format_markdown_report_contains_all_modes():
    reports = [
        EvalModeReport("naive", 0.72, 0.65, 0.85, 0.70, 0.60, 42.0, 21.0, 30),
        EvalModeReport("hybrid", 0.90, 0.84, 0.92, 0.86, 0.67, 48.0, 25.0, 30),
        EvalModeReport("hybrid_rerank", 0.95, 0.91, 0.98, 0.95, 0.97, 118.0, 62.0, 30),
    ]
    md = format_markdown_report(reports, doc_count=4, chunk_count=12, used_live_llm=False)
    assert "| `naive` |" in md
    assert "| `hybrid` |" in md
    assert "| `hybrid_rerank` |" in md
    assert "Recall@5" in md
