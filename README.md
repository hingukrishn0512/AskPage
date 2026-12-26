# AskPage — Evaluated Hybrid RAG & Citation Engine

**AskPage** is a multi-tenant, production-grade document Q&A platform built with **FastAPI**, **PostgreSQL (`pgvector` + `tsvector`)**, **Cross-Encoder Reranking**, **Google Sign-In**, and **SSE streaming**. Upload PDF, Markdown, or text documents, ask questions and follow-ups in plain English, and receive grounded answers with clickable `[source, page]` proof—or an explicit abstention when evidence is missing.

---

## Key Features

- **3 Selectable Search Strategies (`naive`, `hybrid`, `hybrid_rerank`):**
  - `naive`: Dense cosine similarity (`BAAI/bge-small-en-v1.5`, 384-dim) via HNSW index in `pgvector`.
  - `hybrid`: Top-20 Dense (`pgvector`) + Top-20 Sparse (`tsvector` GIN / `BM25Okapi`) fused via Reciprocal Rank Fusion (`k=60`).
  - `hybrid_rerank` *(Default)*: Top-15 RRF candidates scored jointly by `cross-encoder/ms-marco-MiniLM-L-6-v2` with a `0.25` threshold abstention gate before calling the LLM.
- **Strict Grounding & Cost-Saving Abstention:** Short-circuits before calling the LLM if no retrieved chunks clear the confidence gate, preventing hallucinations and wasted tokens.
- **Multi-Turn Follow-Up Conversations:** Sends compact conversation context alongside pronoun-aware retrieval resolution (`app/generation/rag_pipeline.py`) with a scrollable Q&A thread and **Copy** / **New Chat** actions.
- **Non-Blocking Background PDF Ingestion:** Drag-and-drop multi-file uploads (`POST /api/v1/ingest/async`) with live batch progress polling, SHA-256 deduplication per user, and scanned-PDF detection.
- **Google Email Auth & Account Management:** Cryptographic Google Identity Services ID token verification (`app/auth/google.py`, `email_verified=True`, anti-pre-hijacking guard), themed **Signing You In** transition view, generic anti-enumeration login errors with Google Sign-In guidance, customizable profile avatars (colors, emblems, or cropped local photo upload), password rotation, `.json` vault export, and permanent cascading account deletion.
- **Security & Cost Guards:** Bounded per-user sliding-window rate limits (`app/auth/rate_limit.py`), private document quota (`MAX_DOCS_PER_USER`), concurrent upload job cap (`3` active per user), filename sanitization & `500`-page PDF cap, `ILIKE` wildcard escaping, indirect prompt-injection guardrails, strict OWASP HTTP headers (`CSP`, `X-Frame-Options`, `X-Content-Type-Options`, `X-Permitted-Cross-Domain-Policies`, `Cache-Control: no-store`), disabled `/docs` in production, strict JWT `sub`/`exp` checks, and fail-closed `JWT_SECRET_KEY` validation.
- **1-Click Sample Onboarding & Responsive Light/Dark UI:** Built-in 3-page sample travel policy (`POST /api/v1/documents/sample`), clickable starter prompts, Soft Warm Cream (Light) + Deep Graphite (Dark) themes, full-height hero across compact laptop viewports, and responsive CSS (`1024px`, `768px`, `480px`, short screens, and landscape).

---

## Architecture

```text
  Upload (PDF / MD / TXT, <= 25 MB) ──▶ Background Async Ingest (/api/v1/ingest/async)
                                              │  • SHA-256 deduplication per user
                                              │  • PyMuPDF / pymupdf4llm page parsing
                                              │  • 450-tok structure-aware chunks
                                              ▼
                       PostgreSQL + pgvector HNSW + tsvector GIN
                                              │
                 ┌────────────────────────────┴────────────────────────────┐
                 ▼                                                         ▼
       Dense Top-20 (pgvector)                                   Sparse Top-20 (tsvector)
                 └────────────────────────────┬────────────────────────────┘
                                              ▼
                              Reciprocal Rank Fusion (RRF, k=60)
                                              │
                                              ▼
                       Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)
                                              │
                        ┌─────────────────────┴─────────────────────┐
                        │ max_score < 0.25                          │ >= 0.25
                        ▼                                           ▼
           Short-Circuit Abstention                    Grounded LLM Client (Groq/Gemini/Claude)
     "Insufficient evidence in indexed docs"            SSE tokens + clickable [doc, p.N] proof
```

---

## Repository Structure

```text
├── app/
│   ├── main.py                 # FastAPI entrypoint, async warmup, CORS, OWASP CSP/headers
│   ├── config.py               # Pydantic BaseSettings (DB, LLM, quotas, Google Auth, CORS)
│   ├── auth/
│   │   ├── google.py           # RS256 Google ID token JWKS verification
│   │   ├── rate_limit.py       # Shared sliding-window rate limiter
│   │   └── security.py         # bcrypt hashing & JWT bearer guard
│   ├── db/
│   │   ├── database.py         # Async SQLAlchemy pool, pgvector, idempotent migrations
│   │   └── models.py           # User, Document, Chunk, QueryHistory ORM models
│   ├── ingestion/
│   │   ├── parser.py           # PDF/MD/TXT extraction + scanned-PDF check
│   │   ├── chunker.py          # Structure/token-aware overlapping chunker
│   │   ├── jobs.py             # In-memory background ingestion progress tracker
│   │   └── service.py          # Deduplication, batch embeddings & indexing
│   ├── retrieval/
│   │   ├── embedder.py         # BAAI/bge-small-en-v1.5 wrapper
│   │   ├── hybrid_search.py    # Dense + Sparse + RRF + user/doc metadata filters
│   │   └── reranker.py         # Cross-Encoder reranker with sigmoid calibration
│   ├── generation/
│   │   ├── llm_client.py       # Groq / Gemini / Claude client with retries & SSE
│   │   ├── prompts.py          # Grounded citation, conversation context & abstention prompts
│   │   └── rag_pipeline.py     # Retrieve -> Rerank -> Stream/Generate -> History & Telemetry
│   ├── observability/
│   │   └── telemetry.py        # Optional Langfuse tracing & user-scoped MetricsStore
│   └── api/
│       ├── auth_routes.py      # /auth/config, /register, /google, /login, /me, /export
│       └── routes.py           # /ingest, /ingest/async, /documents/sample, /query, /metrics
├── frontend/                   # Responsive SPA (Cream Light & Graphite Dark, Google Sign-In)
├── evals/                      # 72-question golden dataset, 12 sample docs & ablation runner
├── tests/                      # 49-test pytest suite (auth, Google JWT, security, ingestion, RRF, API)
├── Dockerfile                  # CPU PyTorch slim container (${PORT:-8000} + proxy headers)
├── docker-compose.yml          # Local FastAPI + pgvector setup
├── render.yaml                 # Render Docker Web Service Blueprint
├── vercel.json                 # Vercel static + runtime API URL injection config
├── requirements.txt
├── pyproject.toml
└── .env.example
```

---

## Ablation Benchmark Results (`evals/run_eval.py`)

Measured across **72 golden questions** over **12 technical documents** (71 structure-aware chunks) using `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` (threshold = `0.25`) on CPU:

| Mode | Recall@5 | MRR | Faithfulness | Citation Accuracy | Abstention Accuracy | Avg Latency (ms) | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive` | 88.67% | 0.8383 | 69.44% | 47.92% | 69.44% | 99.9 | 128.1 |
| `hybrid` | **94.67%** | 0.8907 | 69.44% | 48.61% | 69.44% | 100.3 | 124.6 |
| `hybrid_rerank` | 88.00% | **0.9500** | **88.89%** | **76.39%** | **88.89%** | 3647.8 | 9766.4 |

Full saved reports live in [evals/results/latest_benchmark.md](evals/results/latest_benchmark.md) and [evals/results/latest_benchmark.json](evals/results/latest_benchmark.json).

---

## Local Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
cp .env.example .env
# Fill in DATABASE_URL (PostgreSQL + pgvector), GROQ_API_KEY (or Gemini/Claude), and optional GOOGLE_CLIENT_ID
uvicorn app.main:app --reload --port 8000
```

Run linter, tests, and evaluation harness:
```bash
ruff check app tests evals
APP_ENV=test pytest -v
python evals/run_eval.py
```

---

## Production Deployment

### Single-Service on Render (Recommended)
FastAPI serves both the API and `frontend/` on the same origin:
1. Deploy this repo on **Render** using [render.yaml](render.yaml) / [Dockerfile](Dockerfile) (`healthCheckPath: /health`).
2. Set `APP_ENV=production`, `DATABASE_URL` (PostgreSQL + `pgvector`), `JWT_SECRET_KEY` (random, >= 32 chars), `GOOGLE_CLIENT_ID`, `LLM_PROVIDER` + API key (e.g. `GROQ_API_KEY`), and `CORS_ORIGINS=https://your-service.onrender.com`.
3. In **Google Cloud Console**, add `https://your-service.onrender.com` under **Authorized JavaScript origins** (plus `http://127.0.0.1:8000` and `http://localhost:8000` for local dev).
4. **Low-memory tuning (512 MB tier):** `Dockerfile` and `render.yaml` enable `ENABLE_MODEL_WARMUP=false`, `LOW_MEMORY_MODE=true`, `TORCH_NUM_THREADS=1`, `EMBEDDING_BATCH_SIZE=8`, and `MALLOC_ARENA_MAX=2` out of the box (using `torch.inference_mode()` and mutual embedder/reranker unloading).

### Optional Split Deployment (Render Backend + Vercel Frontend)
Import this repo in Vercel (`vercel.json` or `frontend/vercel.json`), set `ASKPAGE_API_URL=https://your-render-service.onrender.com`, and add your Vercel origin to `CORS_ORIGINS` and Google Cloud Console.
