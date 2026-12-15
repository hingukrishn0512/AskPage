# AuroraDB Distributed Vector Storage Whitepaper

<!-- page: 1 -->
## 1. Storage Engine & HNSW Configuration

AuroraDB v4.2 uses a tiered PostgreSQL storage architecture built around `pgvector` with custom HNSW parameters for predictable tail latency. By default, every tenant shard configures HNSW indexes with `m = 24` bi-directional links per node and `ef_construction = 128`. At query time, `hnsw.ef_search` defaults to `80` and can be overridden per transaction via `SET LOCAL hnsw.ef_search = 160` for high-recall analytical sweeps.

Memory budgeting follows the 1.4x rule: an index storing 10 million 384-dimensional float32 vectors requires roughly 21.5 GB of shared buffers to avoid SSD page faults during graph traversal. When shared memory utilization crosses 85%, the AuroraDB background compactor emits telemetry metric `auroradb_hnsw_spill_events_total` and switches cold partitions to disk-backed IVF-Flat blocks.

<!-- page: 2 -->
## 2. Hybrid Lexical Integration & RRF Weighting

Dense embeddings struggle on exact part numbers, error codes, and SKU identifiers such as `ERR_PGV_9042` or `SKU-AX91-T2`. To guarantee exact-match recall alongside semantic retrieval, AuroraDB maintains a synchronized `tsvector` GIN index fed by a `BEFORE INSERT OR UPDATE` database trigger (`trg_chunks_tsv_update`).

Candidate lists from dense cosine traversal (top-20) and sparse `ts_rank_cd` lexical scoring (top-20) are fused using Reciprocal Rank Fusion (RRF) with smoothing constant `k = 60`. Internal benchmarks on 50,000 enterprise support tickets showed that pure dense search achieved 0.71 Recall@5 on queries containing error codes, whereas RRF raised Recall@5 to 0.94 with only +2.8 ms median retrieval overhead.

<!-- page: 3 -->
## 3. Replication, Failover & Backup Policy

AuroraDB deploys one synchronous standby replica per availability zone using PostgreSQL streaming replication with `synchronous_commit = remote_apply`. Automated write-ahead log (WAL) archiving ships compressed segments to S3 every 60 seconds or 16 MB, guaranteeing a Recovery Point Objective (RPO) of under 5 seconds and a Recovery Time Objective (RTO) below 30 seconds during single-zone failure.
