# AuroraDB Production Operations & Tuning Handbook

<!-- page: 1 -->
## 1. Connection Pooling & PgBouncer Limits

Every AuroraDB shard fronts PostgreSQL backends with PgBouncer running in `transaction` pooling mode. Maximum client connections are bounded at `400` per primary pod while backend database slots remain capped at `48` to preserve CPU cache locality across HNSW index workers.

Long-running analytics queries that rely on `SET LOCAL` parameters (such as overriding `hnsw.ef_search`) remain safe inside explicit `BEGIN ... COMMIT` blocks under transaction pooling, whereas session-level `PREPARE` statements must disable prepared caches or set `statement_cache_size = 0`.

<!-- page: 2 -->
## 2. WAL Compression, Checkpoints & Vacuum Tuning

Write-Ahead Log (WAL) segments use `wal_compression = zstd` at compression level `3` to cut cross-AZ replication bandwidth by roughly 42% during bulk vector upserts. Database checkpoints run with `checkpoint_timeout = 15min` and `checkpoint_completion_target = 0.9` to avoid I/O storms.

Because high-churn document deletes leave dead tuple bloat in GIN `tsvector` posting lists, autovacuum sets `autovacuum_vacuum_scale_factor = 0.02` and `autovacuum_vacuum_cost_limit = 1200` on `chunks` tables, while `vacuum_freeze_min_age` is fixed at `25000000` transactions.

<!-- page: 3 -->
## 3. Internal Error Code Reference Matrix

On-call engineers triage storage incidents using canonical error prefixes:
- `ERR_PGV_9011`: Corrupted HNSW graph page header detected during cold boot recovery.
- `ERR_PGV_9028`: Cross-region replica lag exceeded `2500ms` circuit alarm.
- `ERR_PGV_9042`: Lexical `tsvector` mismatch or missing document hash lock during concurrent bulk upsert.
- `ERR_PGV_9064`: Deadlock between partition detach and concurrent vector delete transaction.
- `ERR_PGV_9098`: Disk-spill quota exhausted on ephemeral NVMe scratch volume.

<!-- page: 4 -->
## 4. Automated Backup Drill & Verification Schedule

Every Wednesday at `02:30 UTC`, the automated chaos controller restores the latest S3 WAL archive snapshot into an isolated staging branch named `drill-restore-weekly`, executes checksum verification across 50,000 random vectors, and tears down the branch once `RTO < 30s` is verified.


<!-- page: 5 -->
## 5. Regional Staging & Sandbox Overrides

Non-production staging clusters (`us-east-staging` and `eu-west-sandbox`) intentionally run reduced pool bounds: PgBouncer sets `max_client_conn = 120` with `16` backend server slots, and WAL segments skip `zstd` compression in favor of lightweight `lz4` compression during CI integration sweeps.

<!-- page: 6 -->
## 6. Postmortem Notes: GIN Bloat & Autovacuum Freeze

During Incident INC-418, bulk ingestion of 2.4 million PDF chunks saturated autovacuum workers because `autovacuum_vacuum_cost_limit` was left at its legacy PostgreSQL default (`200`), allowing dead tuples in the inverted posting lists to inflate disk reads by `3.2x` before emergency manual `VACUUM (ANALYZE, VERBOSE)` completed.

<!-- page: 7 -->
## 7. Frequently Asked Engineering Questions

**Q: Can application queries raise `hnsw.ef_search` globally without restarting pods?**
No. Global parameter alterations require cluster config rollout, whereas per-query transaction overrides take effect immediately using `BEGIN; SET LOCAL ...` inside PgBouncer transaction mode.

**Q: Does disk-backed IVF-Flat migration delete existing HNSW metadata?**
Cold partitions retain read-only descriptor headers in catalog tables so background re-warming can restore high-memory HNSW graphs during traffic peaks.
