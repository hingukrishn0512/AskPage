# Chronos Distributed Scheduler Architecture

<!-- page: 1 -->
## 1. Coordinator Leases & Quorum Elections

Chronos orchestrates asynchronous indexing jobs, re-embedding backfills, and scheduled benchmark suites across multi-node worker pools. Leader election runs over an embedded 5-node Raft consensus group using a heartbeat interval of `500ms` and a leader lease TTL of `15 seconds` (`--lease-ttl-sec=15`).

If a coordinator node misses three consecutive heartbeats, followers start a randomized election between `1500ms` and `3000ms` so stale leaders fence themselves before dispatching duplicate indexing tasks.

<!-- page: 2 -->
## 2. Worker Queues, Backpressure & Graceful Drain

Workers poll PostgreSQL `SKIP LOCKED` priority lanes (`realtime`, `batch`, and `backfill`) with prefetch depth limited to `8` tasks per core. When deployment orchestration sends `SIGTERM`, workers enter graceful drain configured via flag `--drain-timeout-ms=4500`, completing in-flight document chunks while releasing queued jobs back to peer workers.

When global pending queue depth crosses `5,000` unstarted jobs, Chronos activates HTTP `503` backpressure on bulk backfill uploads while leaving `realtime` user queries completely unaffected.

<!-- page: 3 -->
## 3. Idempotency Keys & Dead-Letter Retention

Every enqueued ingestion task carries an idempotency token combining tenant UUID and document SHA-256 hash stored inside a deduplication cache with a `14-day` rolling window. Jobs failing all `5` exponential retry attempts (`2s`, `8s`, `32s`, `128s`, `512s`) transition into the Dead-Letter Queue (`dlq_jobs`), where payloads stay inspectable for `72 hours` before archival purge.


<!-- page: 4 -->
## 4. Regional Failover & Staging Pool Quotas

Staging task pools cap prefetch concurrency at `2` tasks per worker core and shorten the dead-letter inspection window to `12 hours` (`dlq_jobs_staging`). Unlike production clusters, sandbox coordinators skip quorum replication entirely and operate single-node SQLite state leases for rapid local CI smoke tests.

<!-- page: 5 -->
## 5. Postmortem Notes: Backpressure Cascade Prevention

In earlier scheduler iterations lacking HTTP `503` backpressure above `5,000` pending jobs, burst re-indexing backfills starved interactive user PDF uploads by up to `14 minutes`. Introducing dedicated priority queues isolated `realtime` document ingestion p99 latency under `1.8 seconds` even under 10x backfill load.

<!-- page: 6 -->
## 6. Priority Lane Weighting & Starvation Guards

The scheduler enforces weighted fair queuing across lanes: `realtime` receives `70%` worker slot share, `batch` receives `20%`, and `backfill` receives `10%`. Aging promotion raises untouched `backfill` jobs by one priority tier after waiting `4 hours` cleanly without preempting active user streams.
