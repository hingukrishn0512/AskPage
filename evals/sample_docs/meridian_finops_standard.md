# Meridian Cloud FinOps & Telemetry Standard

<!-- page: 1 -->
## 1. Per-Stage Latency & Cost Attribution

Every inference trace emits a structured JSON record tagged with a UUIDv4 `trace_id` and five timing buckets in milliseconds: `embed_ms`, `retrieve_ms`, `rerank_ms`, `llm_ttft_ms`, and `total_ms`. Traces are exported asynchronously to Langfuse when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured; otherwise the exporter operates as a zero-overhead no-op without throwing exceptions.

Cost attribution uses normalized per-1M-token rates: `$0.59` input / `$0.79` output for `llama-3.3-70b-versatile`, and `$0.15` input / `$0.60` output for `gemini-2.5-flash`. Finance reconciliation jobs aggregate daily spend per `cost_center_id` via Prometheus counter `meridian_llm_spend_usd_total`.

<!-- page: 2 -->
## 2. Data Retention & Privacy Controls

Prompt and chunk snippets stored in observability logs are retained for 30 days by default in encrypted cold storage. PII scrubber `vault-redact-v2` strips credit card numbers, Aadhaar identifiers, and bearer tokens before log persistence. Deletion requests via GDPR/DPDP endpoints purge both vector chunks and trace payloads within 24 hours.
