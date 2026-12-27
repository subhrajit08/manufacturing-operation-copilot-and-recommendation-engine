# Design Document: Real-Time Manufacturing Operations Copilot & Low-Latency Recommendation Engine

**Date:** 2026-12-25 (Updated 2026-12-27)  
**Status:** Approved for Implementation  
**Architecture:** Approach A — Async Modular Monolith (FastAPI) + Managed Cloud Data Plane

---

## 1. Intent & Why

Build a production-ready, AI-heavy **Real-Time Manufacturing Operations Copilot & Low-Latency Recommendation Engine** that ingests correlated shop-floor telemetry events, recommends optimal corrective actions from 6,000+ candidates in sub-2ms (server/in-region), retrieves relevant Standard Operating Procedures (SOPs) via hybrid dense+sparse search (`bge-small` + `BM25`), and streams citation-enforced troubleshooting guidance via **Gemini**.

All performance and relevance numbers are measured directly using reproducible benchmark and load-test scripts rather than hardcoded claims.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Async Correlated Event Pipeline:** Ingest real-time machine telemetry events via async FastAPI, correlate multi-sensor anomalies over sliding time windows in Redis, persist incidents synchronously and raw events via async batching to **MySQL**, and execute downstream enrichment concurrently (`asyncio.gather`) to minimize per-event latency.
- **O(N) → O(K) Multi-Signal Ranker:** Rank 6,000+ candidate corrective actions/spare parts using fault-partitioned Redis Sorted Sets (`ZSET`) and a single-round-trip server-side Lua script (plus optional hot-state L1 cache), alongside a preserved O(N) baseline path for apples-to-apples benchmarking.
- **Hybrid Retrieval (Dense + BM25, 0.6/0.4 Fusion):** Combine `BAAI/bge-small-en-v1.5` embeddings in Qdrant (weight `0.6`) with `BM25` lexical scoring (weight `0.4`) over manufacturing SOPs and OEM failure runbooks, with globally calibrated bounds for safe abstention and an evaluation script measuring relevance uplift vs. single-retriever baselines.
- **Grounded Streaming Gemini RAG Copilot:** Stream responses from Gemini (`google-genai`) enriched with live machine state and ranked recommendations, strict inline `[SOP-xxx]` citation enforcement, post-generation citation verification, abstention when retrieval confidence is below threshold, and two-tier (L1 in-process + L2 Redis) response caching.
- **Production Readiness & Reproducible Verification:** Include `X-API-Key` auth, `Dockerfile`, health/readiness probes, Prometheus `/metrics`, structured JSON logging, Alembic migrations for MySQL, a rich synthetic manufacturing dataset generator, and load/benchmark suites (targeting 200+ events/sec).

### Non-Goals
- Local-only toy storage (SQLite, fake-Redis, in-memory-only vector mocks) as the primary architecture.
- Multi-service microservices sprawl (Kafka/separate RPC worker clusters).
- Custom frontend UI (API + SSE streaming + OpenAPI docs + CLI benchmark/demo scripts are in scope).

### Anti-Goals
- Uncited or hallucinated troubleshooting advice when SOP context is missing or weak.
- Blocking synchronous I/O (`requests`, `pymysql`, synchronous embedding calls on the main event loop) inside async FastAPI handlers.
- Hardcoded or fabricated benchmark metrics.

---

## 3. Constraints & Decisions Confirmed

- **Runtime:** Python 3.13, FastAPI, Uvicorn/Gunicorn async workers.
- **External Services (via `.env`):**
  - **MySQL 8+** (`DATABASE_URL` with `mysql+asyncmy://...`, optional SSL): system of record for machines, correlated incidents, telemetry events, action candidate catalog (6,000+ rows), and SOP metadata/chunks.
  - **Redis** (`REDIS_URL`): sorted sets for O(K) multi-signal ranking, sliding-window correlation state, and L2 RAG response cache.
  - **Qdrant** (`QDRANT_URL`, `QDRANT_API_KEY`): 384-dim cosine vector store (`BAAI/bge-small-en-v1.5`) for SOP chunks.
  - **Gemini API** (`GEMINI_API_KEY`): grounded streaming generation.
- **API Authentication:** `X-API-Key` header checked against `APP_API_KEY` on all `/api/v1/*` and `/metrics` routes; `/health` and `/ready` remain unauthenticated for load balancers.
- **Event Persistence Mode:** Immediate write to Redis hot-state correlation window, synchronous MySQL write for detected correlated incidents, and async batched MySQL flush for raw telemetry events (flushed every 100ms or 50 events, plus graceful shutdown flush).
- **SOP Updates:** Seeded via idempotent CLI pipeline (`src/copilot/seed/`) for v1; single or multi-worker safe since BM25 corpus is hydrated from MySQL at startup.
- **Latency & Network Topology Note:** Public-internet RTT from a developer laptop to cloud-hosted Redis/MySQL/Qdrant adds 15–80ms per round trip. Production benchmarks targeting sub-2ms ranking and 50ms p95 at 200 events/sec assume FastAPI is co-located in the **same cloud region/VPC** as the data plane. Benchmark scripts report both end-to-end and isolated component timings.

---

## 4. Approaches Considered

### Approach A: Async Modular Monolith + Managed Cloud Data Plane *(Selected)*
Single async FastAPI application organized into strict domain modules (`ingestion`, `ranking`, `retrieval`, `agent`, `seed`) sharing async connection pools (`asyncmy`, `redis.asyncio`, `AsyncQdrantClient`) and in-process ONNX `bge-small-en-v1.5` embeddings (`fastembed`).
- **Pros:** Zero inter-service network hops between event correlation, ranking, and RAG; straightforward horizontal scaling behind a load balancer; dramatically easier to achieve <2ms ranker and <50ms p95 end-to-end event processing.
- **Cons:** Heavy embedding batches share CPU with the API worker (mitigated by bounded `ThreadPoolExecutor` offloading and fast ONNX inference).

### Approach B: Decoupled Stream-Worker Microservices *(Rejected)*
Separate FastAPI ingestion gateway, Redis Streams consumer workers, and a dedicated embedding/RAG service.
- **Pros:** Independent scaling of CPU-heavy embedding workers and ingestion API.
- **Cons:** Inter-service RPC overhead and queue handoffs add latency that works against low-latency single-event p95 targets and adds unnecessary ops complexity.

---

## 5. System Architecture & Module Design

### 5.1 Synthetic Manufacturing Dataset & Seeding (`src/copilot/seed/`)
Deterministic generator creating:
- **Equipment Fleet:** 50 industrial assets across 5 lines (CNC mills, injection molders, robotic welders, hydraulic presses, packaging conveyors) with baseline sensor thresholds.
- **Action/Part Candidate Catalog (6,000+ records):** Corrective actions, diagnostic procedures, parameter tuning presets, and spare part replacements with compatibility tags, fault affinities, urgency weight, historical fix rate, MTTR minutes, stock level, and unit cost.
- **SOP & Runbook Corpus (200+ documents / ~1,200 chunks):** Rich technical procedures with canonical IDs (`SOP-001` .. `SOP-200`), machine types, fault codes, step-by-step remediation, sensor diagnostics, and safety interlocks.
- **Evaluation Set:** 50+ labeled `(query, expected_sop_ids)` pairs (plus out-of-domain negative queries to verify abstention) and synthetic correlated anomaly event streams.
- **Idempotent Seeder:** Populates MySQL, Redis ZSET indexes + candidate hash metadata, Qdrant `manufacturing_sops` collection, and verifies readiness.

### 5.2 Correlated Event Ingestion & Ops State (`src/copilot/ingestion/`)
- **Endpoints:**
  - `POST /api/v1/events`: Ingest a telemetry event, update Redis sliding-window state (`60s` window per `machine_id`), evaluate multi-signal correlation rules (e.g., spindle temp > threshold AND vibration RMS spike → `BEARING_THERMAL_ANOMALY`), persist detected correlated incidents synchronously to MySQL, enqueue raw event into async batch writer, and concurrently (`asyncio.gather`) pre-fetch top-K recommendations when an anomaly fires.
  - `POST /api/v1/events/batch`: Bulk event ingestion.
  - `GET /api/v1/incidents/{machine_id}`: Current correlated state from Redis hot state + recent MySQL incidents.
- **Baseline Comparison Flag:** `mode=sequential|concurrent` (default `concurrent`) to measure per-event latency reduction in `bench_event_pipeline.py`.

### 5.3 Multi-Signal Recommendation Ranker (`src/copilot/ranking/`)
- **Goal:** Rank 6,000+ candidate actions for `(machine_id, machine_type, fault_code, context)` in **O(K)** rather than **O(N)**.
- **Engineering Call — Partitioned ZSETs + Lua O(K) Re-ranking:**
  - Pre-index composite Redis Sorted Sets partitioned by `(machine_type, fault_code)` and global fallback (`fault_code`) storing a baseline composite score (`urgency + fix_rate + mttr_efficiency`), plus candidate metadata hashes (`cand:{id}` or packed JSON/hash fields).
  - In a single atomic **Redis Lua script**, fetch top-`M` (`M = max(top_k * 3, 30)`) from the matching ZSET (`ZREVRANGE`), apply any runtime `context` constraints (`in_stock_only`, `max_cost`, `prefer_low_mttr` boost) over just those `M` candidates in `O(log N + M)` time, and return top-K with per-signal breakdown.
  - Short-TTL L1 in-process cache (`cachetools.TTLCache`) for hot `(machine_type, fault_code, context_hash)` bursts.
- **Baseline O(N) Mode:** Reads all 6,000+ candidates and computes weighted multi-signal scores across all `N` items in Python (`strategy=baseline`), allowing `bench_ranker.py` to measure speedup and verify `Recall@K >= 0.95` parity.
- **Endpoint:** `POST /api/v1/recommendations` (`strategy=optimized|baseline`, `top_k=10`).

### 5.4 Hybrid Retrieval (`src/copilot/retrieval/`)
- **Dense Retriever:** `BAAI/bge-small-en-v1.5` (384 dims) via `fastembed` (ONNX Runtime in bounded `ThreadPoolExecutor`) querying Qdrant `AsyncQdrantClient` with optional payload filters (`machine_type`, `fault_code`).
- **Sparse Retriever:** In-memory `BM25Okapi` hydrated from MySQL `sop_chunks` at startup for exact lexical matching on error codes, part numbers, and sensor tags.
- **Engineering Call — Globally Calibrated Fusion + Safe Abstention:**
  - Query-relative min-max normalization stretches noise to `1.0`. Instead, we calibrate scores onto a global `[0, 1]` scale:
    - `dense_cal = max(0.0, min(1.0, cosine_score))`
    - `bm25_cal = bm25_score / (bm25_score + BM25_SATURATION_K)` (e.g., `BM25_SATURATION_K = 6.0`)
  - Fuse top-`M` union (`M = max(top_k * 4, 24)`) with `0.6 * dense_cal + 0.4 * bm25_cal`.
  - This preserves true signal strength so the Abstention Gate (`MIN_RELEVANCE_THRESHOLD`) reliably rejects off-topic queries while lifting relevant hybrid queries toward `0.85–1.0`.
- **Endpoint:** `POST /api/v1/retrieval/search` (`mode=hybrid|dense|bm25`).

### 5.5 Grounded Streaming Gemini RAG Copilot (`src/copilot/agent/`)
- **Endpoint:** `POST /api/v1/copilot/query` (`stream=true|false`, SSE `text/event-stream`).
- **Two-Tier Cache:**
  - Normalized cache key from `(normalized_query, machine_id, fault_code, corpus_version)`.
  - **L1 Cache:** In-process async-safe TTL/LRU cache (`0.1ms–0.5ms` hit latency).
  - **L2 Cache:** Redis `GET/SETEX` shared across replicas.
- **AI Grounding Pipeline:**
  1. Concurrently fetch hybrid SOP chunks (`0.6/0.4`) + live machine telemetry state from Redis + top-K ranked corrective actions (`asyncio.gather`).
  2. **Abstention Gate:** If `top_fused_score < MIN_RELEVANCE_THRESHOLD` (or zero chunks), immediately stream a grounded abstention message without calling Gemini to hallucinate.
  3. **Gemini Streaming:** `google-genai` async streaming (`gemini-2.5-flash`) with structured manufacturing copilot system prompt enforcing inline `[SOP-xxx]` citations on every recommendation/spec.
  4. **Post-Stream Citation Verifier:** Extract `[SOP-xxx]` references, verify against retrieved chunk IDs, emit SSE `verification` frame with `citations`, `unverified_citations`, and `grounded: bool`. Only cache grounded responses.

### 5.6 Observability, Packaging & Benchmarks
- **Endpoints:** `/health`, `/ready` (pings MySQL, Redis, Qdrant), `/metrics` (Prometheus), `structlog` JSON logging with `request_id`.
- **Packaging:** Multi-stage `Dockerfile` pre-warming `BAAI/bge-small-en-v1.5` ONNX cache, `.env.example`, Alembic migrations (`alembic/`).
- **Benchmark & Eval Suite (`benchmarks/`):**
  1. `bench_event_pipeline.py` (sequential vs. concurrent correlated event ingestion)
  2. `bench_ranker.py` (O(N) vs. O(K) over 6,000+ candidates + Recall@K parity)
  3. `bench_retrieval.py` (BM25 vs. Dense vs. Hybrid `0.6/0.4` relevance & latency + abstention accuracy)
  4. `bench_rag_cache.py` (L1/L2 cache hit latency vs. Gemini cold TTFT & citation verification rate)
  5. `load_test.py` (async `httpx` load driver targeting 200+ events/sec reporting p50/p95/p99)
