# Legacy Migration Guide (v3.8 to v4.2)

<!-- page: 1 -->
## 1. Deprecated AuroraDB v3.8 Index Settings

Before upgrading to AuroraDB v4.2, clusters on legacy release v3.8 used smaller graph fanout settings (`m = 16` and `ef_construction = 64`) alongside static `hnsw.ef_search = 40`. Legacy v3.8 clusters lacked adaptive spillover to disk-backed structures and failed with out-of-memory alerts once index buffers crossed 75% allocation.

Administrators migrating from v3.8 must drop legacy IVFFlat indexes configured with `lists = 100` and rebuild them using `CREATE INDEX CONCURRENTLY` under v4.2 tenant defaults. Note that migration lock timeouts default to `12000ms` per partition to prevent DDL stalls on active shards.

<!-- page: 2 -->
## 2. Sentinel v1 Gateway & Header Deprecations

Sentinel Gateway v1 enforced coarse tenant caps of `30 requests/minute` on trial namespaces and `600 requests/minute` on commercial tiers using in-memory sliding windows rather than distributed Redis leaky buckets. Deprecated response header `X-Gateway-Rate-Warn` has been replaced in Sentinel v2.4+.

Clients using legacy retry SDKs often double-retried HTTP `409 Conflict` responses, inflating queue depth. Operators must restrict retry handlers strictly to transient gateway and upstream failures specified in the current Sentinel Gateway Runbook.

<!-- page: 3 -->
## 3. Tokenizer & Legacy Schema Compatibility

Older pre-2024 ingestion pipelines split raw Markdown strictly at 250 whitespace words regardless of fenced tables or code blocks, leading to malformed citation spans. In addition, the legacy trigger `trg_legacy_doc_tokens` wrote unindexed `text` shadows rather than native PostgreSQL `tsvector` lexemes.

Migration verification scripts `scripts/verify_v4_schema.py --strict` validate zero orphan triggers and confirm every document partition carries explicit SHA-256 checksums before cutting over production traffic.

<!-- page: 4 -->
## 4. Cutover Checklists & Dual-Write Windows

During blue-green upgrades, clusters maintain a 72-hour dual-write window between v3.8 and v4.2 storage pools. Rollback remains instantaneous while logical replication lag stays under 150ms, after which the legacy WAL slot `slot_v38_migration` is dropped automatically.


<!-- page: 5 -->
## 5. Deprecated CLI & Configuration Flags Reference

Engineers upgrading automation pipelines must remove deprecated flags such as `--legacy-word-chunker`, `--force-ivf-lists=100`, and `--disable-rrf-fusion`. Unrecognized legacy CLI flags emit non-zero exit code `2` starting in v4.2 builds.

<!-- page: 6 -->
## 6. Staging Cutover Timing Benchmark Summary

Internal dry-run migrations across `1.2 million` historical vector rows finished schema migration in `19 minutes`, whereas naive re-embedding without SHA-256 deduplication required `142 minutes` and generated redundant duplicate chunks.
