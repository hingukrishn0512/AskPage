# Sentinel Inference Gateway Operations Runbook

<!-- page: 1 -->
## 1. Rate Limiting & Token-Bucket Quotas

The Sentinel Inference Gateway enforces multi-tenant protection at the edge using Redis Lua scripts implementing a sliding-window token-bucket algorithm. Free-tier workspaces are capped at `60` requests per minute and `120,000` input tokens per hour, while Enterprise workspaces default to `1,500` requests per minute with burst capacity of `300` concurrent SSE streams.

When a client exhausts its token bucket, Sentinel immediately returns HTTP `429 Too Many Requests` along with a `Retry-After` header computed from the remaining refill window and diagnostic header `X-Sentinel-Quota-State: depleted`.

<!-- page: 2 -->
## 2. Circuit Breakers & Provider Failover

Upstream LLM calls route across three provider pools: Groq (`llama-3.3-70b-versatile`), Gemini (`gemini-2.5-flash`), and Anthropic Claude (`claude-3-5-sonnet-latest`). Each upstream pool tracks a rolling 30-second error window. If HTTP `5xx` or timeout failures exceed `12%` across at least 20 requests, the circuit trips to `OPEN` state for 45 seconds and routes traffic automatically to the secondary provider pool.

Retries use jittered exponential backoff (`base = 500ms`, `max = 4000ms`, max 3 attempts) strictly for idempotent failures (`429`, `502`, `503`, `504`, and socket read timeouts). Client `400` validation errors never trigger retries.

<!-- page: 3 -->
## 3. Incident Escalation & On-Call SLAs

Severity-1 (SEV-1) incidents—defined as gateway availability dropping below `99.5%` over 5 minutes or `p95` Time-To-First-Token exceeding `2,500 ms`—page the primary SRE within 60 seconds via PagerDuty policy `PD-INF-CORE`. During rollback, engineers must run `sentinelctl rollback --target=previous-stable --drain-timeout=20s` before inspecting heap dumps.
