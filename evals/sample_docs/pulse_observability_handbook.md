# Pulse Observability & SLO Burn-Rate Handbook

<!-- page: 1 -->
## 1. OpenTelemetry Pipelines & Tail Sampling

Pulse ingests distributed spans from FastAPI endpoints, embedding workers, and LLM gateways using OpenTelemetry Collector pipelines over gRPC (`port 4317`). To control storage bills without losing anomaly visibility, tail-based sampling retains `10%` of healthy `2xx` requests, `100%` of requests with errors or abstentions, and `100%` of requests exceeding `2500ms` latency.

Before persisting payloads, the Collector redacts bearer tokens, authorization headers, email addresses, and raw credit card patterns using deterministic SHA-256 salted hashes (`pii_mask_mode = strict`).

<!-- page: 2 -->
## 2. Multi-Window Error Budget Burn Alerts

Service Level Objectives set availability at `99.9%` over rolling `30-day` windows (43.2 minutes allowed downtime). Rather than noisy static latency alerts, Pulse triggers PagerDuty SEV-1 pages using Google SRE multi-window burn rates:
- **Critical Fast Burn**: `14.4x` burn rate sustained over both `1 hour` and `5 minutes` (consumes 2% of monthly error budget in 1 hour).
- **Ticket Slow Burn**: `3.0x` burn rate sustained over `24 hours` and `2 hours` (fires Slack triage alert in `#rag-ops-triage`).

<!-- page: 3 -->
## 3. Grafana Loki Log Retention & Cardinality Caps

Structured JSON logs (carrying `embed_ms`, `retrieve_ms`, `rerank_ms`, `llm_ttft_ms`, and `total_ms`) ship to Grafana Loki with `90-day` hot index retention. High-cardinality fields such as `chunk_id`, `request_id`, and `user_id` must stay inside structured metadata or log bodies rather than Prometheus label dimensions to protect TSDB series limits (`max_active_series = 250000`).


<!-- page: 4 -->
## 4. Staging Telemetry Sampling & Debug Modes

Local and staging OpenTelemetry Collectors switch tail sampling from `10%` to `100%` of all `2xx` traces with an expedited `3-day` hot Loki retention window. PII hashing remains active across staging environments whenever anonymized production fixture replays run through synthetic pipelines.

<!-- page: 5 -->
## 5. Postmortem Notes: Label Explosion in Prometheus

During a Q2 release rollout, accidentally exposing raw `doc_id` UUID strings as Prometheus histogram labels pushed active TSDB series past `920,000` in under 15 minutes, triggering OOM restarts on scraper replicas. Moving UUID dimensions exclusively into structured Loki JSON metadata resolved series pressure permanently.

<!-- page: 6 -->
## 6. Cost-Efficiency Trace Retention Guidelines

Trace span attribute payloads truncate raw retrieved document snippets at `512 characters` prior to Collector export, reducing trace storage volume by `68%` while preserving retrieval rank, page number, and score attribution needed for offline debugging.
