# Real-Time Manufacturing Operations Copilot & Low-Latency Recommendation Engine

A production-ready, AI-powered manufacturing operations backend built on **async FastAPI**, **MySQL 8+ (TiDB Cloud)**, **Redis (Sorted Sets + Lua)**, **Qdrant (`BAAI/bge-small-en-v1.5`)**, **BM25**, and **Google Gemini** streaming RAG.

The system ingests high-frequency shop-floor telemetry events, correlates multi-sensor anomalies over sliding time windows, ranks 6,200+ corrective actions in **O(K)** via atomic Redis Lua scripts, retrieves Standard Operating Procedures (SOPs) using globally calibrated hybrid search (`0.6` dense / `0.4` BM25), and streams citation-enforced troubleshooting guidance with two-tier caching.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / Load Driver"] -->|"X-API-Key"| API["Async FastAPI (src/copilot/main.py)"]
    API -->|"1. 60s Sliding Window + O(K) Lua + L2 Cache"| Redis["Redis Cloud (ZSET + Hash + Lua)"]
    API -->|"2. Sync Incidents + Batched Telemetry"| MySQL["MySQL 8+ / TiDB (asyncmy + TLS)"]
    API -->|"3. Dense Search (bge-small-en-v1.5)"| Qdrant["Qdrant (384d Cosine)"]
    API -->|"4. Sparse Search (Lucene BM25)"| BM25["In-Memory BM25Okapi"]
    API -->|"5. Grounded Streaming RAG"| Gemini["Google Gemini API"]
```

### Core Engineering Components

| Component | Module | Key Capabilities |
|---|---|---|
| **Correlated Event Ingestion** | `src/copilot/ingestion/` | Single-round-trip Redis sliding-window (`60s`) rule evaluation across 12 fault signatures, synchronous MySQL incident writes, async background batched raw-event writer (`AsyncEventBatchWriter`) with graceful shutdown drain, and `asyncio.gather` concurrent enrichment. |
| **O(K) Multi-Signal Ranker** | `src/copilot/ranking/` | Fault-partitioned Redis Sorted Sets (`rank:mt:{machine_type}:fc:{fault_code}`, fallback `rank:fc:{fault_code}`) + atomic `RANK_OK_LUA` top-`M` filter/re-ranking script + short-TTL L1 `TTLCache`, paired with an `O(N)` Python/MySQL baseline (`strategy="baseline"`). |
| **Calibrated Hybrid Retrieval** | `src/copilot/retrieval/` | `BAAI/bge-small-en-v1.5` ONNX (`fastembed`) offloaded to a bounded `ThreadPoolExecutor` + Qdrant filtered search (`0.6` weight) fused with in-memory `BM25Okapi` using strictly positive Lucene IDF (`0.4` weight) and global `[0, 1]` score calibration (`bm25 / (bm25 + 6.0)`). |
| **Grounded Streaming Gemini RAG** | `src/copilot/agent/` | Concurrent context gather (`asyncio.gather` across retrieval, live telemetry state, and ranked actions), relevance abstention gate (`MIN_RELEVANCE_THRESHOLD=0.45`), SSE streaming (`gemini-3.5-flash-lite`), inline `[SOP-xxx]` citation verification, and resilient L1/L2 caching. |
| **Security & Observability** | `src/copilot/` | `APIKeyHeader` (`X-API-Key`) on `/api/v1/*` and `/metrics` with Swagger UI `Authorize` support, unauthenticated `/health` & `/ready` probes, `structlog` JSON logging, Prometheus metrics, and production `Dockerfile`. |

For full module-by-module methods and schema details, see [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md) and [docs/superpowers/specs/2026-12-25-manufacturing-copilot-design.md](docs/superpowers/specs/2026-12-25-manufacturing-copilot-design.md).

---

## Measured Benchmark & Load-Test Results

All benchmarks below were executed live against managed cloud services (**TiDB Cloud MySQL**, **Redis Cloud Free Tier**, **Qdrant v1.13.4 on Render**, and **Google Gemini API**) using the deterministic dataset (**50 machines**, **6,200 action candidates**, **216 SOPs / 648 chunks**, **60 eval queries**).

> **Environment Note:** Benchmarks ran from a local Windows workstation to cloud services in `ap-southeast-1` over public internet (~85–110 ms RTT per remote call). Deploying the provided [Dockerfile](Dockerfile) inside the same cloud region eliminates cross-internet RTT.

### 1. Correlated Event Ingestion (`benchmarks/bench_event_pipeline.py`)
- **Sequential mode:** `560.42 ms` p50 / `712.32 ms` p95
- **Concurrent (`asyncio.gather`) mode:** `484.13 ms` p50 / `586.70 ms` p95 (**13.61% p50 latency reduction**)

### 2. Multi-Signal Recommendation Ranker over 6,200 Candidates (`benchmarks/bench_ranker.py`)
- **In-memory Python O(N) baseline:** `2.883 ms` p50 / `4.506 ms` p95
- **Redis ZSET + Lua O(K) (network RTT, cache bypassed):** `90.024 ms` p50 / `178.457 ms` p95
- **L1-cached O(K):** **`0.063 ms` p50 / `0.226 ms` p95** (**45.76x** faster than O(N), **1.0 Recall@10** parity)

### 3. Hybrid Retrieval (`benchmarks/bench_retrieval.py`)
| Mode | Mean Top Score (Pos) | Neg Mean Score | Neg Abstention Rate | p50 Latency |
|---|---|---|---|---|
| **BM25 (Lucene IDF)** | `0.8737` | `0.2161` | `1.0` | `2.25 ms` |
| **Dense (`bge-small` Qdrant)** | `0.8593` | `0.4858` | `0.20` | `180.84 ms` |
| **Hybrid (`0.6 / 0.4` calibrated)** | **`0.8591`** | **`0.2915`** | **`1.0`** | `180.67 ms` |

### 4. Grounded RAG & Load Test (`benchmarks/bench_rag_cache.py`, `benchmarks/load_test.py`)
- **RAG Caching:** L1 memory cache **`0.057 ms` p50 / `0.076 ms` p95**; L2 Redis cache **`87.72 ms` p50 / `101.61 ms` p95**; cold Gemini `gemini-3.5-flash-lite` `4375.4 ms` p50 (`3/3` citation-verified).
- **HTTP Load Test (`POST /api/v1/events`, 24 concurrency):** `998` requests in `7.78s` → **`128.28 req/s`**, `0` errors (`116.51 ms` p50 / `463.91 ms` p95).

---

## API Reference

| Method & Endpoint | Auth | Description |
|---|---|---|
| `GET /health` | Open | Liveness probe |
| `GET /ready` | Open | Verifies live MySQL, Redis, Qdrant, and hydrated BM25 chunk count |
| `GET /metrics` | `X-API-Key` | Prometheus latency and cache/grounding counters |
| `POST /api/v1/events` | `X-API-Key` | Ingest telemetry event + sliding-window fault correlation (`mode=concurrent\|sequential`) |
| `POST /api/v1/events/batch` | `X-API-Key` | Concurrent batch event ingestion |
| `GET /api/v1/incidents/{machine_id}` | `X-API-Key` | Live Redis sensor state + recent MySQL correlated incidents |
| `POST /api/v1/recommendations` | `X-API-Key` | O(K) Redis Lua or O(N) baseline action ranking (`strategy=optimized\|baseline`) |
| `POST /api/v1/retrieval/search` | `X-API-Key` | Hybrid (`0.6/0.4`), dense, or BM25 SOP search |
| `POST /api/v1/copilot/query` | `X-API-Key` | Grounded SSE streaming (`stream=true`) or JSON (`stream=false`) Gemini RAG copilot |

---

## Quickstart & Setup

### Prerequisites
- Python **3.13+**
- Managed **MySQL 8+** (or TiDB Cloud Serverless), **Redis**, **Qdrant**, and a **Google Gemini API key**

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Configure Environment
Copy `.env.example` to `.env` and populate your service credentials:
```bash
cp .env.example .env
```
Key variables:
- `APP_API_KEY`: API secret checked against `X-API-Key`
- `DATABASE_URL`: `mysql+asyncmy://user:password@host:port/dbname` (`MYSQL_SSL=true` for TLS)
- `REDIS_URL`: `redis://...` or `rediss://...` (`REDIS_MAX_CONNECTIONS=20`)
- `QDRANT_URL` & `QDRANT_API_KEY`: Qdrant endpoint & secret
- `GEMINI_API_KEY` & `GEMINI_MODEL` (default `gemini-3.5-flash-lite`)

### 3. Migrate & Seed Cloud Stores
```bash
alembic upgrade head
python -m copilot.seed.seeder
```

### 4. Run the Server
```bash
python -m copilot.asgi
# Interactive Swagger UI: http://127.0.0.1:8000/docs
```

Or build and run with Docker:
```bash
docker build -t manufacturing-copilot .
docker run --env-file .env -p 8000:8000 manufacturing-copilot
```

---

## Testing & Benchmarks

```bash
# Unit & ASGI integration suite (26 tests)
pytest tests/ -v

# Linter
ruff check alembic src tests benchmarks

# Live cloud benchmarks
python -m benchmarks.bench_event_pipeline
python -m benchmarks.bench_ranker
python -m benchmarks.bench_retrieval
python -m benchmarks.bench_rag_cache
python -m benchmarks.load_test --base-url http://127.0.0.1:8000 --rps 200 --duration 10 --concurrency 24
```

---

## Project Structure

```text
├── alembic/                    # Async MySQL Alembic migrations
├── benchmarks/                 # Reproducible latency, relevance, and load-test scripts
├── docs/                       # Architecture documentation, design spec, and plan
├── src/copilot/
│   ├── agent/                  # Grounded Gemini RAG, [SOP-xxx] verifier, L1/L2 cache
│   ├── clients/                # Redis, Qdrant, and Gemini async client wrappers
│   ├── db/                     # SQLAlchemy 2.0 ORM models & TLS session factory
│   ├── ingestion/              # Sliding-window correlator & async batch MySQL writer
│   ├── ranking/                # Redis ZSET + Lua O(K) ranker & O(N) Python baseline
│   ├── retrieval/              # FastEmbed BGE-small, Lucene BM25, 0.6/0.4 calibrated fusion
│   ├── seed/                   # Deterministic 6.2K-candidate / 216-SOP generator & seeder
│   ├── asgi.py                 # Production & Windows-safe Uvicorn/Gunicorn entrypoint
│   ├── auth.py                 # X-API-Key & OpenAPI security scheme
│   ├── config.py               # Pydantic Settings
│   ├── logging_metrics.py      # structlog JSON & Prometheus histograms/counters
│   └── main.py                 # FastAPI lifespan, /health, /ready, /metrics
├── tests/                      # Unit and ASGI end-to-end tests
├── Dockerfile                  # Production image with pre-warmed BGE-small ONNX weights
└── pyproject.toml
```
