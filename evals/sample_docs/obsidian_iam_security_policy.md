# Obsidian IAM & Zero-Trust Security Policy

<!-- page: 1 -->
## 1. Password Storage & Token Lifecycle

All user passwords in Obsidian-governed microservices must be salted and hashed with `bcrypt` using a minimum work factor of `12` in production (or `Argon2id` with `64 MiB` memory cost for interactive CLI vaults). Plaintext credentials must never enter structured logs or telemetry traces.

Access tokens use signed JWT payloads with asymmetric `EdDSA` (`Ed25519`) or `HS256` symmetric service keys rotated every `90 days` via dual-key overlap windows (`jwks_grace_period_hours = 48`). Short-lived access tokens expire after `15 minutes` for administrative scopes and `120 minutes` for standard workspace sessions.

<!-- page: 2 -->
## 2. Tenant Isolation & Role-Based Scopes

Database row ownership checks bind every `/documents` and `/query` handler directly to the verified `sub` UUID claim. Standard accounts (`role = user`) may read shared evaluation fixtures alongside their own uploaded documents, whereas `DELETE /documents/{id}` raises HTTP `403 Forbidden` against shared fixtures or peer-owned files.

Privileged administrative accounts (`role = secops_admin`) require hardware security key WebAuthn MFA and source-IP verification before reading audit tables.

<!-- page: 3 -->
## 3. Transport Encryption & Audit Immutability

Internal East-West service traffic requires mutual TLS (`mTLS 1.3`) pinned to ciphers `TLS_AES_256_GCM_SHA384` and `TLS_CHACHA20_POLY1305_SHA256`. Immutable audit logs stream asynchronously via write-once WORM buckets retained for `365 days` under SOC2 Type II compliance controls.


<!-- page: 4 -->
## 4. Developer Sandbox & Pre-Production Policy

Developer test sandboxes relax asymmetric token enforcement and accept short-lived development bearer keys expiring after `24 hours` with simplified HMAC signing. Production WORM log sinks and `365-day` archival retention do not apply to ephemeral feature-branch environments, which flush container logs after `7 days`.

<!-- page: 5 -->
## 5. Access Violation Codes & Telemetry Scrubbing

Authorization middleware records `AUTH_403_TENANT_SCOPE` whenever a valid JWT requests deletion or write actions against unowned document rows or seeded shared fixtures. Rejected attempts increment security counters while omitting token signatures, raw IPv6 addresses, and form passwords from disk logs.

<!-- page: 6 -->
## 6. Annual Key Rotation Runbook Notes

Automated key rotation generates candidate verification public keys 48 hours ahead of signing cutover, verifies zero stale verification errors across edge gateways, and retires deprecated public keys cleanly once every active `120-minute` workspace session expires naturally.
