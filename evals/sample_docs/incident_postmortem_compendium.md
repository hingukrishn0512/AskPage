# Engineering Incident Postmortem Compendium

<!-- page: 1 -->
## 1. INC-302: Sentinel Token Bucket Burst Exhaustion

In January, an unannounced load test from an integration partner triggered HTTP `429` throttling across Sentinel Free-tier workspaces and raised upstream `503` retry storms. Postmortem remediation capped client SDK retry jitter ceilings and enforced clearer `X-Sentinel-Quota-State` monitoring alerts in Pulse.

<!-- page: 2 -->
## 2. INC-349: Chronos Lease Split-Brain Under GC Pause

A multi-second JVM/Python GC stall on a Chronos coordinator node briefly overlapped the Raft election window before stale leader fencing aborted duplicate indexing jobs. Following INC-349, operators audited `--lease-ttl-sec` margins against heartbeat timeouts and added automated dead-letter queue alerts on `dlq_jobs`.

<!-- page: 3 -->
## 3. INC-388: AuroraDB Spillover & PgBouncer Exhaustion

During heavy ingestion of dense financial PDFs, shared buffer pressure crossed 85% simultaneously across two tenant shards, triggering `auroradb_hnsw_spill_events_total` alerts while stale idle-in-transaction analytics sessions nearly exhausted PgBouncer client slots. Enforcing `SET LOCAL` statement timeouts prevented recurrence.

<!-- page: 4 -->
## 4. INC-405: Obsidian Key Rotation Skew

Edge verification gateways briefly rejected tokens for 18 seconds when a manual script pruned the secondary JWKS verification slot prior to full TTL expiry. Automation now blocks signing-key retirement until the full overlap grace period elapses and zero `AUTH_403_TENANT_SCOPE` or signature-mismatch anomalies appear in Pulse.

<!-- page: 5 -->
## 5. INC-431: Helios Speculative Decoding Prefix Mismatch

A template update in grounded citation prompts temporarily mismatched the compiled prefix cache in Helios draft heads, reducing speculative acceptance rates until draft model checkpoints were resynchronized with `gamma = 4` verifier passes.

<!-- page: 6 -->
## 6. Cross-Service Telemetry Tagging Standards

Every postmortem action item mandates end-to-end propagation of `request_id` from Sentinel through AuroraDB, Chronos, Obsidian auth middleware, and Helios workers, ensuring Pulse Loki logs reconstruct full latency waterfalls without inflating Prometheus cardinality budgets.
