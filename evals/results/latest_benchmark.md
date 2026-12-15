# Hybrid RAG & Citation Engine — Ablation Benchmark Report

- **Corpus:** 12 technical documents (71 chunks)
- **Benchmark Size:** 72 questions (answerable, multi-hop, and unanswerable abstention)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim)
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (threshold = 0.25)
- **Generation Mode:** Deterministic Grounded Synthesis (Offline)

| Mode | Recall@5 | MRR | Faithfulness | Citation Accuracy | Abstention Accuracy | Avg Latency (ms) | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive` | 88.67% | 0.8383 | 69.44% | 47.92% | 69.44% | 99.9 | 128.1 |
| `hybrid` | 94.67% | 0.8907 | 69.44% | 48.61% | 69.44% | 100.3 | 124.6 |
| `hybrid_rerank` | 88.00% | 0.9500 | 88.89% | 76.39% | 88.89% | 3647.8 | 9766.4 |
