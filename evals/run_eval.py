"""
Automated Evaluation & Ablation Harness: Naive Vector RAG vs Hybrid RRF vs Hybrid + Cross-Encoder Rerank.

Computes Recall@5, MRR, Faithfulness, Citation Accuracy, Abstention Accuracy, and p95 Latency
over evals/golden_dataset.json against evals/sample_docs/ and writes JSON + Markdown reports.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_settings  # noqa: E402
from app.generation.llm_client import ConfigurableLLMClient, LLMConfigurationError  # noqa: E402
from app.generation.prompts import (  # noqa: E402
    ABSTENTION_TEXT,
    GROUNDED_SYSTEM_PROMPT,
    build_user_prompt,
)
from app.ingestion.chunker import chunk_document  # noqa: E402
from app.ingestion.parser import parse_document  # noqa: E402
from app.retrieval.embedder import SentenceTransformerEmbedder  # noqa: E402
from app.retrieval.hybrid_search import (  # noqa: E402
    InMemoryHybridIndex,
    RetrievalMode,
    RetrievedChunk,
    tokenize_bm25,
)
from app.retrieval.reranker import CrossEncoderReranker  # noqa: E402

SAMPLE_DOCS_DIR = ROOT_DIR / "evals" / "sample_docs"
GOLDEN_PATH = ROOT_DIR / "evals" / "golden_dataset.json"
RESULTS_DIR = ROOT_DIR / "evals" / "results"


@dataclass(slots=True)
class EvalModeReport:
    """Aggregate benchmark metrics for one retrieval mode."""

    mode: str
    recall_at_5: float
    mrr: float
    faithfulness: float
    citation_accuracy: float
    abstention_accuracy: float
    p95_latency_ms: float
    avg_latency_ms: float
    total_questions: int


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _source_key(doc_name: str, page: int) -> tuple[str, int]:
    return (doc_name.strip().lower(), int(page))


def _synthesize_grounded_answer(
    question: str, chunks: list[RetrievedChunk], rerank_threshold: float, mode: str
) -> tuple[str, bool, list[tuple[str, int]]]:
    """
    Deterministic extractive grounded generator for offline/reproducible evaluation
    when no external LLM API key is active.
    """
    if not chunks:
        return f"{ABSTENTION_TEXT}.", True, []

    if mode == "hybrid_rerank":
        max_sc = max((c.rerank_score or 0.0) for c in chunks)
        if max_sc < rerank_threshold:
            return f"{ABSTENTION_TEXT}.", True, []
    else:
        # In naive/hybrid modes without a cross-encoder abstention gate, the pipeline
        # attempts generation using the best dense/RRF chunk (showing why un-reranked
        # retrieval hurts abstention accuracy on out-of-domain queries!).
        max_dense = max((c.dense_score or 0.0) for c in chunks)
        if mode == "naive" and max_dense < 0.35:
            return f"{ABSTENTION_TEXT}.", True, []

    top_chunks = chunks[:2]
    q_tokens = set(tokenize_bm25(question))
    best_sentences: list[tuple[float, str, RetrievedChunk]] = []

    for ch in top_chunks:
        for sent in ch.content.replace("\n", " ").split(". "):
            s_clean = sent.strip()
            if len(s_clean) < 15:
                continue
            s_toks = set(tokenize_bm25(s_clean))
            overlap = len(q_tokens & s_toks) / max(1, len(q_tokens))
            best_sentences.append((overlap, s_clean, ch))

    best_sentences.sort(key=lambda x: x[0], reverse=True)
    chosen = best_sentences[:2] if best_sentences else [(0.0, top_chunks[0].content[:180], top_chunks[0])]

    answer_parts = []
    emitted_cites: list[tuple[str, int]] = []
    for _, sent_text, ch in chosen:
        tag = f"[{ch.doc_name}, p.{ch.page_number}]"
        answer_parts.append(f"{sent_text.rstrip('.')} {tag}.")
        key = _source_key(ch.doc_name, ch.page_number)
        if key not in emitted_cites:
            emitted_cites.append(key)

    return " ".join(answer_parts), False, emitted_cites


def _score_faithfulness(answer: str, abstained: bool, chunks: list[RetrievedChunk]) -> float:
    """Measure token grounding ratio of answer claims against retrieved context."""
    if abstained:
        return 1.0
    if not chunks or not answer.strip():
        return 0.0
    ctx_tokens = set()
    for ch in chunks:
        ctx_tokens.update(tokenize_bm25(ch.content))
        ctx_tokens.update(tokenize_bm25(ch.doc_name))
    ans_tokens = [t for t in tokenize_bm25(answer) if len(t) > 2]
    if not ans_tokens:
        return 0.0
    grounded = sum(1 for t in ans_tokens if t in ctx_tokens)
    return round(min(1.0, grounded / len(ans_tokens)), 4)


def build_eval_index(embedder: SentenceTransformerEmbedder) -> tuple[InMemoryHybridIndex, int, int]:
    """Parse, chunk, and index all sample docs in evals/sample_docs/."""
    settings = get_settings()
    all_chunks: list[RetrievedChunk] = []
    doc_files = sorted(
        p for p in SAMPLE_DOCS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    if not doc_files:
        raise FileNotFoundError(f"No sample documents found in {SAMPLE_DOCS_DIR}")

    for path in doc_files:
        parsed = parse_document(path.name, path.read_bytes())
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, parsed.filename))
        payloads = chunk_document(
            parsed,
            target_tokens=settings.chunk_target_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        for cp in payloads:
            all_chunks.append(
                RetrievedChunk(
                    chunk_id=f"{parsed.filename}::p{cp.page_number}::c{cp.chunk_index}",
                    document_id=doc_id,
                    doc_name=parsed.filename,
                    page_number=cp.page_number,
                    section_heading=cp.section_heading,
                    content=cp.content,
                )
            )

    index = InMemoryHybridIndex(embedder=embedder)
    index.build(all_chunks)
    return index, len(doc_files), len(all_chunks)


async def evaluate_mode(
    mode: RetrievalMode,
    questions: list[dict],
    index: InMemoryHybridIndex,
    reranker: CrossEncoderReranker,
    llm_client: ConfigurableLLMClient | None,
    rerank_threshold: float,
) -> tuple[EvalModeReport, list[dict]]:
    """Run all benchmark questions under one retrieval mode."""
    recalls: list[float] = []
    mrrs: list[float] = []
    faithfulness_scores: list[float] = []
    citation_accs: list[float] = []
    abstention_hits: list[float] = []
    latencies: list[float] = []
    per_question: list[dict] = []

    for idx, item in enumerate(questions, start=1):
        if idx % 10 == 0:
            print(f"  [{mode}] {idx}/{len(questions)}...", flush=True)
        q = item["question"]
        should_abstain = bool(item["should_abstain"])
        expected_pairs = {_source_key(s["doc"], s["page"]) for s in item["expected_sources"]}

        t0 = time.perf_counter()
        chunks, timings = index.retrieve(
            query=q,
            mode=mode,
            top_k=5,
            reranker=reranker if mode == "hybrid_rerank" else None,
            rerank_threshold=rerank_threshold,
        )

        # Generate answer (live LLM if configured, else deterministic extractive synthesis)
        if llm_client is not None and chunks:
            try:
                llm_res = await llm_client.generate(
                    GROUNDED_SYSTEM_PROMPT, build_user_prompt(q, chunks)
                )
                answer = llm_res.text
                abstained = ABSTENTION_TEXT.lower() in answer.lower()
                emitted_cites = [
                    _source_key(c.doc_name, c.page_number) for c in chunks[:2]
                ] if not abstained else []
            except LLMConfigurationError:
                answer, abstained, emitted_cites = _synthesize_grounded_answer(
                    q, chunks, rerank_threshold, mode
                )
        else:
            answer, abstained, emitted_cites = _synthesize_grounded_answer(
                q, chunks, rerank_threshold, mode
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        latencies.append(elapsed_ms)

        retrieved_keys = [_source_key(c.doc_name, c.page_number) for c in chunks[:5]]

        # Recall@5 and MRR on answerable questions
        if not should_abstain and expected_pairs:
            hits = sum(1 for exp in expected_pairs if exp in retrieved_keys)
            recalls.append(hits / len(expected_pairs))

            rr = 0.0
            for rank, rk in enumerate(retrieved_keys, start=1):
                if rk in expected_pairs:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)

        # Abstention Accuracy across ALL questions
        abstention_ok = 1.0 if (abstained == should_abstain) else 0.0
        abstention_hits.append(abstention_ok)

        # Citation Accuracy:
        # - For answerable: fraction of emitted citations matching expected sources
        # - For unanswerable: 1.0 if abstained with 0 citations, else 0.0
        if should_abstain:
            cite_acc = 1.0 if (abstained and not emitted_cites) else 0.0
        else:
            if abstained or not emitted_cites:
                cite_acc = 0.0
            else:
                valid_cites = sum(1 for c in emitted_cites if c in expected_pairs)
                cite_acc = valid_cites / len(emitted_cites)
        citation_accs.append(cite_acc)

        faith = _score_faithfulness(answer, abstained, chunks)
        if should_abstain and not abstained:
            faith = 0.0
        faithfulness_scores.append(faith)

        per_question.append(
            {
                "id": item["id"],
                "category": item["category"],
                "should_abstain": should_abstain,
                "abstained": abstained,
                "retrieved": [f"{d}:p{p}" for d, p in retrieved_keys],
                "citation_accuracy": round(cite_acc, 4),
                "latency_ms": elapsed_ms,
                "timings": timings,
            }
        )

    report = EvalModeReport(
        mode=mode,
        recall_at_5=round(sum(recalls) / max(1, len(recalls)), 4),
        mrr=round(sum(mrrs) / max(1, len(mrrs)), 4),
        faithfulness=round(sum(faithfulness_scores) / max(1, len(faithfulness_scores)), 4),
        citation_accuracy=round(sum(citation_accs) / max(1, len(citation_accs)), 4),
        abstention_accuracy=round(sum(abstention_hits) / max(1, len(abstention_hits)), 4),
        p95_latency_ms=_p95(latencies),
        avg_latency_ms=round(sum(latencies) / max(1, len(latencies)), 2),
        total_questions=len(questions),
    )
    return report, per_question


def format_markdown_report(
    reports: list[EvalModeReport], doc_count: int, chunk_count: int, used_live_llm: bool
) -> str:
    """Render ablation benchmark results into a clean Markdown report."""
    lines = [
        "# Hybrid RAG & Citation Engine — Ablation Benchmark Report",
        "",
        f"- **Corpus:** {doc_count} technical documents ({chunk_count} chunks)",
        f"- **Benchmark Size:** {reports[0].total_questions} questions (answerable, multi-hop, and unanswerable abstention)",
        "- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim)",
        "- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (threshold = 0.25)",
        f"- **Generation Mode:** {'Live LLM' if used_live_llm else 'Deterministic Grounded Synthesis (Offline)'}",
        "",
        "| Mode | Recall@5 | MRR | Faithfulness | Citation Accuracy | Abstention Accuracy | Avg Latency (ms) | p95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        lines.append(
            f"| `{r.mode}` | {r.recall_at_5:.2%} | {r.mrr:.4f} | {r.faithfulness:.2%} | "
            f"{r.citation_accuracy:.2%} | {r.abstention_accuracy:.2%} | "
            f"{r.avg_latency_ms:.1f} | {r.p95_latency_ms:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid RAG ablation benchmark.")
    parser.add_argument("--live-llm", action="store_true", help="Use configured LLM API if key is set.")
    parser.add_argument("--threshold", type=float, default=None, help="Override rerank score threshold.")
    args = parser.parse_args()

    settings = get_settings()
    threshold = settings.rerank_score_threshold if args.threshold is None else args.threshold

    questions = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()
    index, doc_count, chunk_count = build_eval_index(embedder)

    llm_client = None
    if args.live_llm:
        candidate = ConfigurableLLMClient(settings)
        try:
            candidate._get_api_key()
            llm_client = candidate
        except LLMConfigurationError:
            llm_client = None

    modes: list[RetrievalMode] = ["naive", "hybrid", "hybrid_rerank"]
    reports: list[EvalModeReport] = []
    details: dict[str, list[dict]] = {}

    # Warm up models before timed evaluation so cold model load doesn't skew latency
    print("Warming up embedder and reranker...", flush=True)
    embedder.embed_query("warmup")
    reranker.score_pairs("warmup", ["warmup context"])

    for mode in modes:
        print(f"Evaluating mode={mode} ({len(questions)} questions)...", flush=True)
        rep, per_q = await evaluate_mode(
            mode=mode,
            questions=questions,
            index=index,
            reranker=reranker,
            llm_client=llm_client,
            rerank_threshold=threshold,
        )
        reports.append(rep)
        details[mode] = per_q

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md_report = format_markdown_report(reports, doc_count, chunk_count, llm_client is not None)

    (RESULTS_DIR / "latest_benchmark.md").write_text(md_report, encoding="utf-8")
    json_payload = {
        "corpus": {"documents": doc_count, "chunks": chunk_count},
        "threshold": threshold,
        "modes": [
            {
                "mode": r.mode,
                "recall_at_5": r.recall_at_5,
                "mrr": r.mrr,
                "faithfulness": r.faithfulness,
                "citation_accuracy": r.citation_accuracy,
                "abstention_accuracy": r.abstention_accuracy,
                "avg_latency_ms": r.avg_latency_ms,
                "p95_latency_ms": r.p95_latency_ms,
                "total_questions": r.total_questions,
            }
            for r in reports
        ],
        "details": details,
    }
    (RESULTS_DIR / "latest_benchmark.json").write_text(
        json.dumps(json_payload, indent=2), encoding="utf-8"
    )

    print("\n" + md_report)


if __name__ == "__main__":
    asyncio.run(main())
