# Real-Time Manufacturing Operations Copilot & Low-Latency Recommendation Engine — Complete Technical Documentation

This document records the exact implemented architecture, key classes/methods, algorithms, API surface, and measured benchmark results for the project.

---

## 1. System Overview & Cloud Stack

- **Pattern:** Async Modular Monolith (`src/copilot/`) behind FastAPI + Gunicorn/Uvicorn.
- **Managed Cloud Data Plane:**
  - **Relational Store:** MySQL 8+ compatible **TiDB Cloud Serverless** (`sqlalchemy[asyncio]` + `asyncmy` + `certifi` TLS + Alembic migrations).
  - **Low-Latency State, Ranker & L2 Cache:** **Redis Cloud** (`redis.asyncio` with bounded `BlockingConnectionPool`).
  - **Vector Store:** **Qdrant v1.13.4** on Render (`AsyncQdrantClient`, 384-dim Cosine index with payload indexes on `machine_type`, `fault_code`, `sop_id`).
  - **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim ONNX via `fastembed`, executed in a bounded `ThreadPoolExecutor` so the asyncio event loop never blocks).
  - **LLM Generation:** Google **Gemini** (`google-genai` async streaming SDK, `gemini-3.5-flash-lite` with pre-first-token retry on transient `429/5xx`).
  - **Observability & Auth:** `X-API-Key` (`APIKeyHeader`), `structlog` JSON logging, Prometheus `/metrics`, `/health`, `/ready`, and multi-worker `Dockerfile`.

```mermaid
flowchart LR
    Client["Client / Load Driver"] -->|"X-API-Key"| API["Async FastAPI (src/copilot/main.py)"]
    API -->|"1. Sliding Window + State"| Redis["Redis Cloud (ZSET + Lua + L2 Cache)"]
    API -->|"2. Incidents (sync) & Telemetry (batch)"| MySQL["TiDB Cloud MySQL (asyncmy + TLS)"]
    API -->|"3. Dense Search (bge-small)"| Qdrant["Qdrant (384d Cosine)"]
    API -->|"4. Sparse Search"| BM25["In-Memory BM25Okapi (hydrated from MySQL)"]
    API -->|"5. Grounded Streaming RAG"| Gemini["Google Gemini API"]
```

---

## 2. Data Model & Synthetic Dataset (`src/copilot/db/`, `src/copilot/seed/`)

### MySQL Tables (`alembic/versions/0001_initial_schema.py`, `src/copilot/db/models.py`)
1. `machines` — 50 shop-floor assets across 5 lines (`CNC_MILL`, `INJECTION_MOLDER`, `ROBOTIC_WELDER`, `HYDRAULIC_PRESS`, `PACKAGING_CONVEYOR`).
2. `telemetry_events` — High-volume raw sensor/alarm stream (`BigInteger` PK, indexed on `(machine_id, ts)` and `(machine_type, sensor)`).
3. `correlated_incidents` — Synchronous MySQL durability for multi-sensor fault incidents (`OPEN`, `CRITICAL`/`HIGH`/`MEDIUM`, `trigger_sensors` JSON).
4. `action_candidates` — **6,200** corrective actions, spare parts, parameter presets, LOTO steps, and preventive checks across 12 fault codes.
5. `sop_documents` & `sop_chunks` — **216** SOP documents (`SOP-001` .. `SOP-216`) split into **648** chunks containing OEM error codes (e.g., `ERR-402`), part numbers (e.g., `SKF-7208-BECBP`), remediation steps, and LOTO interlocks.

### Seeding (`src/copilot/seed/generator.py`, `src/copilot/seed/seeder.py`)
- `generate_dataset(seed=42, num_candidates=6200)`: Deterministic generator producing 50 machines, 6,200 candidates (~15% out-of-stock `stock=0` to exercise filtering), 216 SOPs / 648 chunks, and 60 evaluation queries (50 positive + 10 off-topic negatives).
- `seed_mysql`, `seed_redis`, `seed_qdrant`: Idempotent async seeders using MySQL `ON DUPLICATE KEY UPDATE`, Redis pipelined `ZADD` + `HSET`, and Qdrant deterministic UUIDv5 point IDs (`chunk_uuid`).

---

## 3. Core Engineering Modules & Key Methods

### Module A: Correlated Event Ingestion (`src/copilot/ingestion/`)
- **`evaluate_correlation_rules(machine_type, window_events)`** (`correlator.py`): Evaluates 12 declarative multi-sensor correlation rules (e.g., `spindle_temp_c > 85.0` AND `vibration_rms > 6.5` → `BEARING_THERMAL_ANOMALY`, `CRITICAL`).
- **`EventCorrelator.process_event(event, mode="concurrent")`** (`correlator.py`):
  1. Executes a single-round-trip Redis pipeline (`ZADD` + `ZREMRANGEBYSCORE` + `ZRANGE` + `EXPIRE` + `HSET` latest sensor state) over a 60s sliding window (`win:{machine_id}`, `state:{machine_id}`).
  2. Enqueues raw telemetry into **`AsyncEventBatchWriter`** (`batch_writer.py`), which flushes to MySQL in background batches (50 events / 100ms) and drains in-flight batches gracefully on `stop()` without dropping events.
  3. When a fault triggers, `mode="concurrent"` executes MySQL `CorrelatedIncident` insert, Redis `active_fault` update, and `OptimizedRedisRanker` top-5 lookup concurrently via `asyncio.gather` (vs. `mode="sequential"` for benchmarking).
- **`EventCorrelator.get_machine_state(machine_id)`**: Reads Redis hot state and recent MySQL incidents concurrently (`asyncio.gather`).

### Module B: O(N) → O(K) Multi-Signal Recommendation Ranker (`src/copilot/ranking/`)
- **Redis Keyspace:**
  - Partitioned Sorted Sets: `rank:mt:{machine_type}:fc:{fault_code}` and global fallback `rank:fc:{fault_code}` pre-scored by `compute_base_composite_score(urgency, fix_rate, mttr_min, stock)`.
  - Candidate hashes: `cand:{candidate_id}` storing `title`, `category`, `part_number`, `urgency`, `fix_rate`, `mttr_min`, `stock`, `cost`.
- **`RANK_OK_LUA`** (`lua_scripts.py`): Single-round-trip atomic Redis Lua script that:
  1. Fetches top-`M` (`M = max(top_k * 4, 40)`) IDs via `ZREVRANGE` on `(machine_type, fault_code)` with automatic fallback to `fault_code` (`O(log N + M)` instead of scanning all 6,200 candidates).
  2. Reads candidate attributes via `HMGET`, applies runtime filters (`in_stock_only`, `max_cost`), computes multi-signal score (`0.45*urgency + 0.35*fix_rate + 0.20*mttr_eff + stock_bonus` + optional `prefer_low_mttr` / `preferred_category` boosts), sorts in Lua, and returns top-`K` JSON payloads.
- **`OptimizedRedisRanker.rank(req)`** (`ranker.py`): Wraps `RANK_OK_LUA` behind a short-TTL L1 `TTLCache` (`15s`) for sub-millisecond hot-key hits.
- **`BaselinePythonRanker.rank(req, candidates)`** & **`rank_from_mysql(...)`** (`ranker.py`): Preserved `O(N)` full-scan baseline sharing the exact `score_candidate()` formula for parity and speedup benchmarking.

### Module C: Globally Calibrated Hybrid Retrieval (`src/copilot/retrieval/`)
- **`AsyncEmbedder`** (`embedder.py`): Loads `BAAI/bge-small-en-v1.5` (ONNX) in a 2-worker `ThreadPoolExecutor` (`warmup()`, `embed_query()`, `embed_documents()`).
- **`BM25ChunkIndex`** (`bm25_index.py`): Hydrated from MySQL `sop_chunks` at startup. Uses `tokenize_technical_text` (preserves compound OEM codes like `err-402` and `skf-7208-becbp` alongside split sub-tokens) and replaces standard Robertson–Sparck Jones IDF with strictly positive **Lucene BM25 IDF** (`log(1 + (N - df + 0.5) / (df + 0.5))`) so terms frequent in filtered subsets never collapse to zero weight.
- **`calibrate_and_fuse(...)`** (`hybrid.py`): Avoids per-query min-max normalization (which inflates irrelevant queries to `1.0`) by using global bounds:
  - `dense_cal = clamp(cosine_score, 0.0, 1.0)`
  - `bm25_cal = bm25_score / (bm25_score + 6.0)`
  - `fused_score = 0.6 * dense_cal + 0.4 * bm25_cal`
- **`HybridRetriever.search(req)`** (`hybrid.py`): Runs Qdrant dense search and BM25 search concurrently (`asyncio.gather`) over top-`max(top_k*4, 24)` candidates, merges, calibrates, and ranks top-`K`.

### Module D: Grounded Streaming Gemini RAG Copilot (`src/copilot/agent/`)
- **`TwoTierResponseCache`** (`cache.py`): Normalized SHA-256 cache key over `(corpus_version, top_k, normalized_query, machine_id, machine_type, fault_code)` backed by L1 `TTLCache` (`120s`) and L2 Redis (`900s`), degrading gracefully on `RedisError`.
- **`CopilotAgent.answer(req)` / `stream_sse(req)`** (`copilot.py`):
  1. Checks L1 → L2 cache (`use_cache=true`).
  2. Concurrently fetches `EventCorrelator.get_machine_state(machine_id)`, `HybridRetriever.search(...)`, and `OptimizedRedisRanker.rank(...)` via `asyncio.gather`.
  3. **Abstention Gate:** If `retrieval.top_score < 0.45` (`MIN_RELEVANCE_THRESHOLD`) or no chunks exist, immediately returns/streams `ABSTENTION_TEXT` without calling Gemini.
  4. **Grounded Gemini Streaming:** Streams `gemini-3.5-flash-lite` SSE frames (`context`, `token`, `verification`, `done`).
  5. **Citation Verifier (`verify_citations` in `citations.py`):** Extracts all `[SOP-xxx]` references (single or comma-separated brackets), checks every ID against the retrieved SOP set, sets `grounded = (len(unverified) == 0 and len(verified) > 0)`, and **withholds caching** whenever a response is ungrounded or abstained.

---

## 4. API Endpoints (`src/copilot/*/router.py`, `src/copilot/main.py`)

| Method & Path | Auth | Purpose |
|---|---|---|
| `GET /health` | Open | Liveness probe |
| `GET /ready` | Open | Verifies live MySQL, Redis, Qdrant collection, and hydrated BM25 chunk count |
| `GET /metrics` | `X-API-Key` | Prometheus histogram/counter exposition |
| `POST /api/v1/events` | `X-API-Key` | Single event ingestion + sliding-window correlation (`mode=concurrent\|sequential`) |
| `POST /api/v1/events/batch` | `X-API-Key` | Concurrent batch event ingestion |
| `GET /api/v1/incidents/{machine_id}` | `X-API-Key` | Live Redis sensor state + recent MySQL correlated incidents |
| `POST /api/v1/recommendations` | `X-API-Key` | O(K) Redis Lua or O(N) baseline action ranking |
| `POST /api/v1/retrieval/search` | `X-API-Key` | Hybrid (`0.6/0.4`), dense, or BM25 SOP retrieval |
| `POST /api/v1/copilot/query` | `X-API-Key` | Grounded streaming (`text/event-stream`) or JSON Gemini RAG copilot |

---

## 5. Measured Verification & Benchmark Results

- **Automated Test Suite (`pytest tests/ -v`):** **26 / 26** unit and ASGI integration tests passing; `ruff` linter clean (`0` errors).
- **Important Environment Context for Latency Benchmarks:** All live benchmarks below were executed from a local Windows machine connecting over public internet to cloud services in Singapore (`ap-southeast-1`: TiDB Cloud MySQL, Redis Cloud Free Tier with 30-max-connections, Qdrant v1.13.4 on Render Free Tier) and Google Gemini API. Public internet RTT (~85–110ms per round trip) is included in every remote call.

| Benchmark Script | Output File | Measured Numbers |
|---|---|---|
| `benchmarks/bench_event_pipeline.py` (30 iterations) | `benchmarks/results/event_pipeline.json` | Sequential: `560.415 ms` p50 / `712.315 ms` p95; Concurrent: `484.125 ms` p50 / `586.701 ms` p95 (**13.61% p50 reduction**) |
| `benchmarks/bench_ranker.py` (6,200 candidates, 100 iterations) | `benchmarks/results/ranker.json` | In-memory Python O(N): `2.883 ms` p50 / `4.506 ms` p95; Redis Lua O(K) over network (`use_cache=False`): `90.024 ms` p50 / `178.457 ms` p95; L1-cached O(K): `0.063 ms` p50 / `0.226 ms` p95 (**45.76x vs Python O(N)**); **Recall@10 vs O(N) = 1.0** |
| `benchmarks/bench_retrieval.py` (50 synthetic pos + 10 off-topic neg) | `benchmarks/results/retrieval.json` | **BM25:** `0.8737` pos score, `1.0` Recall@5/MRR@5, `1.0` neg abstention (`0.2161` neg score), `2.25 ms` p50.<br>**Dense (`bge-small`):** `0.8593` pos score, `1.0` Recall@5/MRR@5, `0.20` neg abstention (`0.4858` neg score), `180.843 ms` p50.<br>**Hybrid (`0.6/0.4`):** `0.8591` pos score, `1.0` Recall@5/MRR@5, `1.0` neg abstention (`0.2915` neg score), `180.672 ms` p50. |
| `benchmarks/bench_rag_cache.py` (3 cold + 50 L1 + 20 L2) | `benchmarks/results/rag_cache.json` | Cold Gemini (`gemini-3.5-flash-lite`): `4375.441 ms` p50 / `4761.158 ms` p95; Grounded citation rate: `1.0` (3/3); L2 Redis cache: `87.719 ms` p50 / `101.612 ms` p95; L1 memory cache: `0.057 ms` p50 / `0.076 ms` p95 |
| `benchmarks/load_test.py` (target 200 RPS, 24 concurrency) | `benchmarks/results/load_test.json` | `998` requests in `7.78s`; **128.28 RPS** achieved; `0` errors (`0.0%`); `116.508 ms` p50 / `463.909 ms` p95 / `2231.461 ms` p99 |

### Honest Limitations / Caveats (Important When Writing Resume Claims)
1. **In-Region vs. Cross-Internet Latency:** Redis Lua (`90ms`), Hybrid Qdrant (`180ms`), and Load Test (`128 RPS`, `116.5ms` p50) reflect home-to-Singapore public internet RTT and Redis Cloud Free Tier's 30-connection cap rather than co-located VPC deployment.
2. **Synthetic Evaluation Optimism:** In `bench_retrieval.py`, positive queries used `machine_type`/`fault_code` metadata filters and included exact error codes/subsystem titles from the synthetic corpus; negative queries were 10 out-of-domain questions rather than near-miss manufacturing queries. `bench_rag_cache.py` evaluated 3 cold Gemini queries.
3. **In-Memory Baseline Comparison:** `bench_ranker.py` compared L1/Redis O(K) against an already-loaded Python list scan (`2.88ms`) rather than a full MySQL query per request.
