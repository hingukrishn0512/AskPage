# Helios GPU Serving & Inference Engine Specification

<!-- page: 1 -->
## 1. PagedAttention & KV-Cache Scheduling

Helios hosts self-managed open-weight models using continuous iteration-level batching and PagedAttention memory virtualization. KV-cache physical blocks allocate in fixed `16-token` pages (`block_size = 16`), cutting internal GPU VRAM fragmentation below `4%` across mixed-length RAG prompts.

The scheduler enforces a soft admission watermark at `90%` KV-cache utilization (`gpu_memory_utilization = 0.90`). When cache occupancy reaches `95%`, low-priority decode sequences swap preempted KV blocks cleanly to pinned host RAM rather than crashing pods with `CUDA OutOfMemoryError`.

<!-- page: 2 -->
## 2. Speculative Decoding & Throughput Targets

For grounded summarization workloads with repetitive template prefixes and inline citation tags, Helios pairs target 70B models with a 1B draft head using `gamma = 4` speculative lookahead tokens (`--speculative-num-steps=4`), cutting median time-between-tokens (TBT) by `1.85x` without altering output token distribution.

Under `4-way` NVLink tensor parallelism (`--tensor-parallel-size=4`), production pods sustain `42 requests/sec` at `p95 TTFT < 320ms` for 2,048-token RAG contexts.

<!-- page: 3 -->
## 3. Weight Serving Precision & Calibration

Helios cluster nodes serve Llama-family weights in `FP8 E4M3` tensor-core precision calibrated on 512 WikiText + enterprise RAG prompts, keeping perplexity drift within `0.15%` relative to `BF16` weights while halving HBM footprint. Ephemeral request queues cap max batch waiting time at `25ms` before flushing partial micro-batches.


<!-- page: 4 -->
## 4. Canary Node & Fallback Inference Tiers

Small canary inference pools run unquantized `BF16` checkpoints strictly on single-GPU nodes (`--tensor-parallel-size=1`) for baseline accuracy audits at ~`9 requests/sec`, intentionally disabling speculative decoding (`gamma = 0`) to eliminate draft-model verification variance during perplexity regression runs.

<!-- page: 5 -->
## 5. Postmortem Notes: Host Swap Thrashing

Setting `gpu_memory_utilization` aggressively to `0.98` during long-context stress testing left insufficient headroom for variable-length CUDA graphs, forcing excessive CPU-GPU PCIe page swaps and tripling tail latency. Lowering the soft watermark back to `90%` and swap trigger to `95%` eliminated tail spikes completely.

<!-- page: 6 -->
## 6. Context Length & Admission Rejection Policy

Requests exceeding the `32,768` token context ceiling return HTTP `413 Payload Too Large` at the API edge prior to tokenizer allocation, preventing oversized document dumps from starving multi-tenant decode queues.
