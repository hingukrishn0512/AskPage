# Evaluation & Reranking Methodology Specification

<!-- page: 1 -->
## 1. Cross-Encoder Reranking & Abstention Calibration

Bi-encoder embeddings (`BAAI/bge-small-en-v1.5`) encode queries and passages independently, sacrificing fine-grained cross-token attention for speed. To recover precision, top-15 RRF candidates are re-scored jointly by `cross-encoder/ms-marco-MiniLM-L-6-v2`. Raw cross-encoder logits are passed through a logistic sigmoid function $\sigma(z) = 1 / (1 + e^{-z})$ to map unbounded logits into `[0, 1]`.

Candidates below the deployment threshold `RERANK_SCORE_THRESHOLD = 0.25` are pruned. Crucially, if zero candidates exceed `0.25`, the pipeline short-circuits before LLM invocation and returns the mandatory abstention banner: `"Insufficient evidence in indexed documents"`. Skipping generation on empty/low-confidence sets saves 100% of LLM token costs and prevents hallucinated answers on out-of-domain prompts.

<!-- page: 2 -->
## 2. Structure-Aware Chunking Protocol

Documents are parsed preserving page numbers and Markdown section headings. The chunker targets `450` tokens (`cl100k_base`) with a `60`-token sliding overlap within section boundaries. Paragraphs and Markdown tables are kept atomic whenever they fit inside the 450-token budget, preventing broken clauses across chunk boundaries.
