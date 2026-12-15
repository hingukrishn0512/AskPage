# Cross-Platform Architecture & Engineering FAQ

<!-- page: 1 -->
## 1. Unified Request Lifecycle Across Services

Requests entering Sentinel Gateway pass JWT verification governed by Obsidian IAM before triggering AuroraDB hybrid vector lookups and optional Helios GPU rerank/generation calls. End-to-end SLA budgets allocate `150ms` for authentication and routing, `140ms` for hybrid storage lookups, and `1800ms` for streamed LLM synthesis.

<!-- page: 2 -->
## 2. Historical Capacity Planning Proposals (2024 Draft)

Earlier 2024 planning RFCs evaluated setting AuroraDB shard connection bounds at `600` client connections and `64` backend slots, alongside proposed Helios KV-cache allocations of `32-token` pages. Those draft RFC numbers were rejected prior to v4.2 release in favor of tighter tail-latency isolation documented in production runbooks.

<!-- page: 3 -->
## 3. Multi-Region Active-Active Replication Roadmap

Future multi-region topology proposals outline eventual active-active synchronization across US-East, EU-Central, and AP-South regions, aiming for regional failover caps under `45 seconds`. Until cross-continent logical conflict resolution graduates from R&D experiments, single-primary per workspace remains authoritative.

<!-- page: 4 -->
## 4. Shared Error Handling & Retry Guidelines

Client SDKs integrating with Chronos batch uploads, Sentinel streaming inference, and AuroraDB ingestion webhooks must avoid retrying non-idempotent HTTP `400 Bad Request` and `403 Forbidden` failures. Only transient network resets and HTTP `429`/`5xx` upstream congestion signals qualify for exponential backoff retries.

<!-- page: 5 -->
## 5. Sandbox Tiering Summary Matrix

Non-production environments share simplified defaults across services: Sentinel developer sandboxes cap throughput below production Enterprise tiers, Chronos staging pools skip multi-node Raft consensus, Pulse debug pipelines increase sampling rates temporarily, and AuroraDB test clusters substitute fast LZ4 WAL compression.

<!-- page: 6 -->
## 6. Glossary of Core Subsystems

- **AuroraDB**: Distributed PostgreSQL vector and lexical engine backing document chunks.
- **Sentinel**: Multi-provider LLM inference router enforcing token buckets and circuit breakers.
- **Chronos**: Raft-coordinated background task queue managing indexing backfills and retries.
- **Obsidian**: Zero-trust identity, JWT lifecycle, and SOC2 immutable auditing standard.
- **Pulse**: OpenTelemetry tail-sampling collector and SRE burn-rate alerting stack.
- **Helios**: PagedAttention GPU inference runtime supporting FP8 weights and speculative heads.
