# Real-Time Manufacturing Operations Copilot & Low-Latency Recommendation Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-ready, AI-heavy Manufacturing Operations Copilot and O(K) Recommendation Engine on async FastAPI, MySQL, Redis, Qdrant (`bge-small` + BM25), and Gemini with reproducible latency/relevance benchmarks and load tests.

**Architecture:** Approach A — Async Modular Monolith in FastAPI (`src/copilot/`) with domain modules (`ingestion`, `ranking`, `retrieval`, `agent`, `seed`) sharing async connection pools (`asyncmy`, `redis.asyncio`, `AsyncQdrantClient`) and in-process ONNX embeddings (`fastembed`). Raw telemetry flushes asynchronously in batches to MySQL while correlated incidents persist synchronously and Redis handles O(K) ranking, sliding windows, and L2 caching.

**Tech Stack:** Python 3.13, FastAPI, Uvicorn/Gunicorn, SQLAlchemy 2.0 + `asyncmy` + Alembic (MySQL 8+), `redis.asyncio` + Lua, `qdrant-client`, `fastembed` (`BAAI/bge-small-en-v1.5`), `rank-bm25`, `google-genai` (`gemini-2.5-flash`), `cachetools`, `structlog`, `prometheus-client`, `httpx`, `pytest` + `pytest-asyncio`.

**Spec:** [2026-12-25-manufacturing-copilot-design.md](file:///c:/Users/HP/OneDrive/Documents/copilot_manufacturing/docs/superpowers/specs/2026-12-25-manufacturing-copilot-design.md)

## Global Constraints

- **Python & Async Purity:** Python 3.13; no blocking network/DB calls inside FastAPI async handlers (CPU-bound `fastembed` runs in bounded `ThreadPoolExecutor`).
- **Backing Services (`.env`):** MySQL 8+ (`DATABASE_URL` with `mysql+asyncmy://...`), Redis (`REDIS_URL`), Qdrant (`QDRANT_URL`, `QDRANT_API_KEY`), Gemini (`GEMINI_API_KEY`, default `GEMINI_MODEL=gemini-2.5-flash`).
- **Authentication:** `X-API-Key` header verified against `APP_API_KEY` on all `/api/v1/*` and `/metrics` endpoints; `/health` and `/ready` are unauthenticated.
- **Persistence Split:** Telemetry writes immediately to Redis 60s sliding-window state; correlated incidents write synchronously to MySQL; raw telemetry flushes via async background batch writer (100ms / 50 events, plus graceful shutdown flush).
- **Hybrid Fusion & Calibration:** `0.6 * dense_cal + 0.4 * bm25_cal` with global bounds (`dense_cal = clamp(cos, 0, 1)`, `bm25_cal = bm25 / (bm25 + BM25_SATURATION_K)`), gated by `MIN_RELEVANCE_THRESHOLD` before calling Gemini.
- **Grounded Citations:** Gemini must emit `[SOP-xxx]` inline citations; post-stream verifier checks every citation against retrieved chunks and skips caching ungrounded responses.
- **Reproducible Metrics:** No hardcoded benchmark claims; all metrics are produced by scripts in `benchmarks/`.

## Review Focus

1. **Off-topic / gibberish RAG queries:** Globally calibrated fusion score stays below `MIN_RELEVANCE_THRESHOLD`, triggering immediate grounded abstention without calling Gemini. *(Pinned in Task 5 & Task 6)*
2. **Unknown `machine_id` or missing fault-partitioned Redis ZSET:** Ranker falls back to global `fault_code` ZSET or returns an empty ranked list cleanly without Lua `nil` errors. *(Pinned in Task 4)*
3. **Fabricated `[SOP-999]` citation in Gemini stream:** Post-stream citation verifier flags `grounded=False`, reports `unverified_citations`, and withholds caching. *(Pinned in Task 6)*
4. **Async batch raw-event writer on shutdown or transient MySQL failure:** Lifespan shutdown flushes remaining buffered events; DB write exceptions log structured errors without crashing event ingestion. *(Pinned in Task 3)*
5. **Missing or invalid `X-API-Key` on protected routes vs. open `/health`:** Protected endpoints return `401 Unauthorized` while `/health` returns `200 OK`. *(Pinned in Task 1 & Task 7)*

---

## File Structure

```text
pyproject.toml
.env.example
.gitignore
Dockerfile
alembic.ini
alembic/env.py
alembic/versions/0001_initial_schema.py
src/copilot/
  __init__.py
  config.py                 # Pydantic Settings + MySQL SSL parsing
  auth.py                   # X-API-Key FastAPI dependency
  logging_metrics.py        # structlog JSON config + Prometheus metrics
  main.py                   # FastAPI app factory, lifespan, /health, /ready, /metrics
  db/
    __init__.py
    session.py              # AsyncEngine, async_sessionmaker, get_db dependency
    models.py               # Machine, TelemetryEvent, CorrelatedIncident, ActionCandidate, SopDocument, SopChunk
  clients/
    __init__.py
    redis_client.py         # redis.asyncio pool lifecycle
    qdrant_client.py        # AsyncQdrantClient lifecycle
    gemini_client.py        # google-genai async client wrapper
  seed/
    __init__.py
    generator.py            # Deterministic dataset: 50 machines, 6K+ candidates, 200+ SOPs, 50+ eval queries
    seeder.py               # Idempotent CLI seeder (MySQL + Redis ZSET/Hash + Qdrant)
  ingestion/
    __init__.py
    schemas.py              # EventIn, BatchEventsIn, EventAck, IncidentOut
    correlator.py           # Redis 60s sliding-window multi-signal anomaly detector
    batch_writer.py         # Bounded async queue + 100ms/50-item MySQL batch flusher
    router.py               # /api/v1/events, /api/v1/events/batch, /api/v1/incidents/{machine_id}
  ranking/
    __init__.py
    schemas.py              # RankRequest, RankContext, RankedCandidate, RankResponse
    lua_scripts.py          # Atomic Redis Lua O(K) top-M fetch + dynamic filter/re-rank
    ranker.py               # OptimizedRedisRanker (L1+Lua) & BaselinePythonRanker (O(N))
    router.py               # /api/v1/recommendations
  retrieval/
    __init__.py
    schemas.py              # RetrievalRequest, RetrievedChunk, RetrievalResponse
    embedder.py             # ThreadPoolExecutor fastembed BAAI/bge-small-en-v1.5 wrapper
    bm25_index.py           # Tokenizer + BM25Okapi hydrated from MySQL
    hybrid.py               # 0.6/0.4 globally calibrated dense + BM25 fusion
    router.py               # /api/v1/retrieval/search
  agent/
    __init__.py
    schemas.py              # CopilotQueryRequest, CitationVerification, CopilotResponse
    cache.py                # Two-tier L1 TTLCache + L2 Redis response cache
    citations.py            # Regex extraction + verification against retrieved chunk IDs
    copilot.py              # Concurrent context gather -> abstention gate -> Gemini SSE -> verify -> cache
    router.py               # /api/v1/copilot/query
benchmarks/
  bench_event_pipeline.py
  bench_ranker.py
  bench_retrieval.py
  bench_rag_cache.py
  load_test.py
tests/
  unit/
  integration/
```

---

### Task 1: Project Scaffolding, Config, Auth, & Observability

**Files:**
- Create: `pyproject.toml`, `.env.example`, `.gitignore`, `src/copilot/__init__.py`, `src/copilot/config.py`, `src/copilot/auth.py`, `src/copilot/logging_metrics.py`
- Test: `tests/unit/test_config_and_auth.py`

**Interfaces:**
- Produces:
  - `Settings` (`src/copilot/config.py`): `get_settings() -> Settings` with `database_url`, `mysql_ssl`, `redis_url`, `qdrant_url`, `qdrant_api_key`, `gemini_api_key`, `gemini_model`, `app_api_key`, `bm25_saturation_k=6.0`, `min_relevance_threshold=0.45`, `dense_weight=0.6`, `bm25_weight=0.4`.
  - `check_api_key(x_api_key: str | None, expected_key: str) -> str` and FastAPI dependency `verify_api_key(x_api_key: str | None = Header(default=None), settings: Settings = Depends(get_settings)) -> str` (`src/copilot/auth.py`).
  - `configure_logging(level: str)` and Prometheus metrics `REQUEST_LATENCY`, `CACHE_HITS`, `EVENTS_INGESTED` (`src/copilot/logging_metrics.py`).

- [ ] **Step 1: Initialize git repo, `.gitignore`, `pyproject.toml`, and `.env.example`**

Configure Python `>=3.13`, all core runtime + dev (`pytest`, `pytest-asyncio`, `ruff`, `respx`) dependencies, and `.env.example` documenting `DATABASE_URL`, `MYSQL_SSL`, `REDIS_URL`, `QDRANT_URL`, `QDRANT_API_KEY`, `GEMINI_API_KEY`, `GEMINI_MODEL`, and `APP_API_KEY`. Run `pip install -e ".[dev]"` in a virtual environment (`.venv`).

- [ ] **Step 2: Write failing tests in `tests/unit/test_config_and_auth.py`**

```python
import pytest
from fastapi import HTTPException
from copilot.config import Settings
from copilot.auth import check_api_key

def test_settings_defaults_weights_sum_to_one():
    s = Settings(
        database_url="mysql+asyncmy://u:p@localhost:3306/db",
        redis_url="redis://localhost:6379/0",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="test",
        gemini_api_key="test",
        app_api_key="secret-key",
    )
    assert pytest.approx(s.dense_weight + s.bm25_weight) == 1.0
    assert s.gemini_model == "gemini-2.5-flash"

    with pytest.raises(HTTPException) as exc:
        check_api_key(x_api_key="wrong", expected_key="secret-key")
    assert exc.value.status_code == 401

def test_verify_api_key_accepts_valid():
    assert check_api_key(x_api_key="secret-key", expected_key="secret-key") == "secret-key"
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/unit/test_config_and_auth.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'copilot'`

- [ ] **Step 4: Implement `config.py`, `auth.py`, and `logging_metrics.py`**

Implement `Settings` (`pydantic_settings.BaseSettings`), `get_settings()` with `@lru_cache`, `verify_api_key` using `secrets.compare_digest`, `configure_logging` with `structlog` JSON processor, and Prometheus metrics registry objects.

- [ ] **Step 5: Run tests and commit**

Run: `.venv\Scripts\pytest tests/unit/test_config_and_auth.py -v`
Expected: PASS (3 passed)

```bash
git add pyproject.toml .env.example .gitignore src/copilot/__init__.py src/copilot/config.py src/copilot/auth.py src/copilot/logging_metrics.py tests/unit/test_config_and_auth.py
git commit -m "chore: scaffold project config, api-key auth, and observability"
```

---

### Task 2: MySQL ORM Schema, Alembic Migrations & Synthetic Dataset Generator + Seeder

**Files:**
- Create: `alembic.ini`, `alembic/env.py`, `alembic/versions/0001_initial_schema.py`, `src/copilot/db/__init__.py`, `src/copilot/db/session.py`, `src/copilot/db/models.py`, `src/copilot/clients/__init__.py`, `src/copilot/clients/redis_client.py`, `src/copilot/clients/qdrant_client.py`, `src/copilot/clients/gemini_client.py`, `src/copilot/seed/__init__.py`, `src/copilot/seed/generator.py`, `src/copilot/seed/seeder.py`
- Test: `tests/unit/test_seed_generator.py`

**Interfaces:**
- Consumes: `get_settings()` (`src/copilot/config.py`)
- Produces:
  - `Base`, `Machine`, `TelemetryEvent`, `CorrelatedIncident`, `ActionCandidate`, `SopDocument`, `SopChunk` (`src/copilot/db/models.py`)
  - `create_engine_and_sessionmaker(settings: Settings) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]` (`src/copilot/db/session.py`)
  - `generate_dataset(seed: int = 42, num_candidates: int = 6200) -> SyntheticDataset` (`src/copilot/seed/generator.py`)
  - `seed_all(dataset: SyntheticDataset, ...)` (`src/copilot/seed/seeder.py`)

- [ ] **Step 1: Write failing tests in `tests/unit/test_seed_generator.py`**

```python
from copilot.seed.generator import generate_dataset

def test_generator_is_deterministic_and_meets_scale():
    ds1 = generate_dataset(seed=42, num_candidates=6200)
    ds2 = generate_dataset(seed=42, num_candidates=6200)
    assert len(ds1.machines) == 50
    assert len(ds1.candidates) >= 6200
    assert len(ds1.sops) >= 200
    assert len(ds1.sop_chunks) >= 600
    assert len(ds1.eval_queries) >= 50
    assert any(q.is_negative for q in ds1.eval_queries)
    assert ds1.candidates[0].candidate_id == ds2.candidates[0].candidate_id
    assert ds1.sops[0].sop_id.startswith("SOP-")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/unit/test_seed_generator.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement MySQL ORM models, async engine/SSL support, Alembic migration, client wrappers, synthetic generator, and idempotent CLI seeder**

Include `mysql_ssl` SSL context handling in `session.py`, MySQL InnoDB tables with proper composite indexes in `models.py` + `0001_initial_schema.py`, deterministic manufacturing domain entities in `generator.py` (5 machine types, 12 fault codes, 6,200+ candidates with urgency/fix_rate/mttr/stock/cost, 200+ multi-chunk SOPs with error codes & part numbers, and 50+ labeled positive + 10 negative eval queries), and batch upserts into MySQL, Redis ZSETs (`rank:mt:{machine_type}:fc:{fault_code}` + `rank:fc:{fault_code}` + `cand:{id}` hashes), and Qdrant `manufacturing_sops` in `seeder.py`.

- [ ] **Step 4: Run tests and commit**

Run: `.venv\Scripts\pytest tests/unit/test_seed_generator.py -v`
Expected: PASS

```bash
git add alembic.ini alembic/ src/copilot/db/ src/copilot/clients/ src/copilot/seed/ tests/unit/test_seed_generator.py
git commit -m "feat: add MySQL ORM schema, client lifecycles, and 6K+ synthetic dataset seeder"
```

---

### Task 3: Correlated Event Ingestion & Async Batch Persistence

**Files:**
- Create: `src/copilot/ingestion/__init__.py`, `src/copilot/ingestion/schemas.py`, `src/copilot/ingestion/correlator.py`, `src/copilot/ingestion/batch_writer.py`, `src/copilot/ingestion/router.py`
- Test: `tests/unit/test_ingestion.py`

**Interfaces:**
- Consumes: `AsyncSession`, `Redis`, `OptimizedRedisRanker` (injected callable/protocol)
- Produces:
  - `EventIn`, `EventAck`, `IncidentOut` (`src/copilot/ingestion/schemas.py`)
  - `EventCorrelator.process_event(event: EventIn) -> CorrelationResult` (`src/copilot/ingestion/correlator.py`)
  - `AsyncEventBatchWriter.enqueue(event: EventIn)` and `async def flush()` / `stop()` (`src/copilot/ingestion/batch_writer.py`)
  - `router` (`src/copilot/ingestion/router.py`)

- [ ] **Step 1: Write failing tests in `tests/unit/test_ingestion.py`**

```python
import asyncio
import pytest
from datetime import datetime, timezone
from copilot.ingestion.schemas import EventIn
from copilot.ingestion.correlator import evaluate_correlation_rules
from copilot.ingestion.batch_writer import AsyncEventBatchWriter

def test_multi_signal_correlation_triggers_bearing_thermal_anomaly():
    window_events = [
        {"sensor": "spindle_temp_c", "value": 92.5},
        {"sensor": "vibration_rms", "value": 8.4},
    ]
    fault = evaluate_correlation_rules(machine_type="CNC_MILL", window_events=window_events)
    assert fault is not None
    assert fault.fault_code == "BEARING_THERMAL_ANOMALY"
    assert fault.severity == "CRITICAL"

@pytest.mark.asyncio
async def test_batch_writer_flushes_on_shutdown_and_survives_db_error():
    batches = []
    async def flaky_flush(items):
        batches.append(len(items))
        if len(batches) == 1:
            raise RuntimeError("transient mysql timeout")
    writer = AsyncEventBatchWriter(flush_fn=flaky_flush, max_batch_size=2, flush_interval_s=0.05)
    await writer.start()
    evt = EventIn(machine_id="M-001", machine_type="CNC_MILL", sensor="spindle_temp_c", value=90.0, ts=datetime.now(timezone.utc))
    await writer.enqueue(evt)
    await writer.enqueue(evt)
    await asyncio.sleep(0.1)
    await writer.enqueue(evt)
    await writer.stop()
    assert sum(batches) >= 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/unit/test_ingestion.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `schemas.py`, `correlator.py`, `batch_writer.py`, and `router.py`**

Implement Redis `ZADD`+`ZREMRANGEBYSCORE` 60s sliding-window correlation, synchronous MySQL `CorrelatedIncident` insert when an anomaly triggers, `AsyncEventBatchWriter` with bounded `asyncio.Queue`, background flush loop + graceful `stop()` drain, and concurrent `asyncio.gather` pipeline (plus `mode=sequential|concurrent` query param for benchmarking).

- [ ] **Step 4: Run tests and commit**

Run: `.venv\Scripts\pytest tests/unit/test_ingestion.py -v`
Expected: PASS

```bash
git add src/copilot/ingestion/ tests/unit/test_ingestion.py
git commit -m "feat: add correlated event ingestion, Redis sliding windows, and async MySQL batch writer"
```

---

### Task 4: O(N) → O(K) Redis Multi-Signal Recommendation Ranker

**Files:**
- Create: `src/copilot/ranking/__init__.py`, `src/copilot/ranking/schemas.py`, `src/copilot/ranking/lua_scripts.py`, `src/copilot/ranking/ranker.py`, `src/copilot/ranking/router.py`
- Test: `tests/unit/test_ranker.py`

**Interfaces:**
- Consumes: `Redis`, `ActionCandidate` rows (for baseline / hydration)
- Produces:
  - `RankRequest`, `RankContext`, `RankedCandidate`, `RankResponse` (`src/copilot/ranking/schemas.py`)
  - `OptimizedRedisRanker.rank(req: RankRequest) -> RankResponse` and `BaselinePythonRanker.rank(req: RankRequest, candidates: list[dict]) -> RankResponse` (`src/copilot/ranking/ranker.py`)
  - `router` (`src/copilot/ranking/router.py`)

- [ ] **Step 1: Write failing tests in `tests/unit/test_ranker.py`**

```python
import pytest
from copilot.ranking.schemas import RankRequest, RankContext
from copilot.ranking.ranker import BaselinePythonRanker, score_candidate, OptimizedRedisRanker

def test_baseline_ranker_respects_context_filters_and_order():
    candidates = [
        {"candidate_id": "A1", "machine_type": "CNC_MILL", "fault_code": "BEARING_THERMAL_ANOMALY", "urgency": 0.9, "fix_rate": 0.95, "mttr_min": 15, "stock": 5, "cost": 120.0},
        {"candidate_id": "A2", "machine_type": "CNC_MILL", "fault_code": "BEARING_THERMAL_ANOMALY", "urgency": 0.95, "fix_rate": 0.98, "mttr_min": 10, "stock": 0, "cost": 50.0},
    ]
    req = RankRequest(machine_id="M-001", machine_type="CNC_MILL", fault_code="BEARING_THERMAL_ANOMALY", top_k=5, context=RankContext(in_stock_only=True))
    res = BaselinePythonRanker().rank(req, candidates)
    assert [c.candidate_id for c in res.items] == ["A1"]

@pytest.mark.asyncio
async def test_optimized_ranker_handles_missing_zset_and_falls_back_gracefully():
    class EmptyRedis:
        def register_script(self, script):
            async def run(keys, args):
                return []
            return run
    ranker = OptimizedRedisRanker(redis_client=EmptyRedis())
    req = RankRequest(machine_id="UNKNOWN-999", machine_type="LASER_CUTTER", fault_code="UNKNOWN_FAULT", top_k=5)
    res = await ranker.rank(req)
    assert res.items == []
    assert res.strategy == "optimized"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/unit/test_ranker.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `schemas.py`, `lua_scripts.py`, `ranker.py`, and `router.py`**

Implement shared `score_candidate()` formula, atomic Redis Lua script (`ZREVRANGE` top-M on `rank:mt:{machine_type}:fc:{fault_code}`, falling back to `rank:fc:{fault_code}`, reading `cand:{id}` hashes and filtering/re-scoring in O(log N + M)), L1 `TTLCache` (configurable bypass via `use_cache=False` for Redis-level benchmarks), and `POST /api/v1/recommendations`.

- [ ] **Step 4: Run tests and commit**

Run: `.venv\Scripts\pytest tests/unit/test_ranker.py -v`
Expected: PASS

```bash
git add src/copilot/ranking/ tests/unit/test_ranker.py
git commit -m "feat: add O(K) Redis ZSET/Lua multi-signal ranker and O(N) baseline"
```

---

### Task 5: Hybrid Retrieval (`Qdrant/bge-small` + `BM25Okapi`, `0.6/0.4` Calibrated Fusion)

**Files:**
- Create: `src/copilot/retrieval/__init__.py`, `src/copilot/retrieval/schemas.py`, `src/copilot/retrieval/embedder.py`, `src/copilot/retrieval/bm25_index.py`, `src/copilot/retrieval/hybrid.py`, `src/copilot/retrieval/router.py`
- Test: `tests/unit/test_retrieval.py`

**Interfaces:**
- Consumes: `AsyncQdrantClient`, `SopChunk` records from MySQL, `Settings`
- Produces:
  - `RetrievalRequest`, `RetrievedChunk`, `RetrievalResponse` (`src/copilot/retrieval/schemas.py`)
  - `AsyncEmbedder.embed_query(text: str) -> list[float]` and `embed_documents(texts: list[str]) -> list[list[float]]` (`src/copilot/retrieval/embedder.py`)
  - `BM25ChunkIndex.search(query: str, top_k: int, machine_type: str | None = None) -> list[tuple[str, float]]` (`src/copilot/retrieval/bm25_index.py`)
  - `HybridRetriever.search(req: RetrievalRequest) -> RetrievalResponse` (`src/copilot/retrieval/hybrid.py`)
  - `router` (`src/copilot/retrieval/router.py`)

- [ ] **Step 1: Write failing tests in `tests/unit/test_retrieval.py`**

```python
import pytest
from copilot.retrieval.bm25_index import BM25ChunkIndex
from copilot.retrieval.hybrid import calibrate_and_fuse

def test_bm25_matches_exact_error_code_over_generic_text():
    chunks = [
        {"chunk_id": "SOP-001#0", "sop_id": "SOP-001", "title": "Spindle Cooling", "machine_type": "CNC_MILL", "fault_code": "ERR-402", "text": "Reset ERR-402 thermal trip relay and inspect coolant pump SKF-7208."},
        {"chunk_id": "SOP-002#0", "sop_id": "SOP-002", "title": "General Safety", "machine_type": "CNC_MILL", "fault_code": "GEN-001", "text": "Wear safety glasses and inspect general machine guards before startup."},
    ]
    idx = BM25ChunkIndex.from_chunks(chunks)
    hits = idx.search("ERR-402 SKF-7208", top_k=2)
    assert hits[0][0] == "SOP-001#0"

def test_calibrated_fusion_rejects_low_noise_and_rewards_dual_match():
    fused_strong = calibrate_and_fuse(dense_score=0.88, bm25_score=9.0, dense_weight=0.6, bm25_weight=0.4, bm25_sat_k=6.0)
    fused_noise = calibrate_and_fuse(dense_score=0.18, bm25_score=0.2, dense_weight=0.6, bm25_weight=0.4, bm25_sat_k=6.0)
    assert 0.75 <= fused_strong <= 1.0
    assert fused_noise < 0.20
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/unit/test_retrieval.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `schemas.py`, `embedder.py`, `bm25_index.py`, `hybrid.py`, and `router.py`**

Implement `fastembed.TextEmbedding("BAAI/bge-small-en-v1.5")` wrapped in a bounded `ThreadPoolExecutor`, deterministic alphanumeric/code-preserving tokenizer for `BM25Okapi`, globally calibrated `0.6/0.4` fusion over top-M union supporting `mode=hybrid|dense|bm25`, and `POST /api/v1/retrieval/search`.

- [ ] **Step 4: Run tests and commit**

Run: `.venv\Scripts\pytest tests/unit/test_retrieval.py -v`
Expected: PASS

```bash
git add src/copilot/retrieval/ tests/unit/test_retrieval.py
git commit -m "feat: add calibrated hybrid retrieval with bge-small Qdrant and BM25 fusion"
```

---

### Task 6: Grounded Streaming Gemini RAG Copilot & Two-Tier Cache

**Files:**
- Create: `src/copilot/agent/__init__.py`, `src/copilot/agent/schemas.py`, `src/copilot/agent/cache.py`, `src/copilot/agent/citations.py`, `src/copilot/agent/copilot.py`, `src/copilot/agent/router.py`
- Test: `tests/unit/test_agent.py`

**Interfaces:**
- Consumes: `HybridRetriever`, `OptimizedRedisRanker`, `EventCorrelator` state, `GeminiClient`, `Redis`
- Produces:
  - `CopilotQueryRequest`, `CitationVerification`, `CopilotResponse` (`src/copilot/agent/schemas.py`)
  - `TwoTierResponseCache.get(key: str)` / `set(key: str, value: dict)` and `build_cache_key(...) -> str` (`src/copilot/agent/cache.py`)
  - `verify_citations(text: str, allowed_sop_ids: set[str]) -> CitationVerification` (`src/copilot/agent/citations.py`)
  - `CopilotAgent.answer(req: CopilotQueryRequest)` & `stream_answer(req: CopilotQueryRequest)` (`src/copilot/agent/copilot.py`)
  - `router` (`src/copilot/agent/router.py`)

- [ ] **Step 1: Write failing tests in `tests/unit/test_agent.py`**

```python
import pytest
from copilot.agent.citations import verify_citations
from copilot.agent.cache import build_cache_key, TwoTierResponseCache
from copilot.agent.copilot import CopilotAgent
from copilot.agent.schemas import CopilotQueryRequest

def test_citation_verifier_flags_fabricated_sop_ids():
    v = verify_citations("Check coolant valve [SOP-001] and replace [SOP-999].", allowed_sop_ids={"SOP-001", "SOP-002"})
    assert v.grounded is False
    assert v.verified_citations == ["SOP-001"]
    assert v.unverified_citations == ["SOP-999"]

@pytest.mark.asyncio
async def test_abstention_gate_blocks_gemini_call_on_irrelevant_query():
    gemini_called = False
    async def fail_if_called(*args, **kwargs):
        nonlocal gemini_called
        gemini_called = True
        yield "should not run"
    class WeakRetriever:
        async def search(self, req):
            from copilot.retrieval.schemas import RetrievalResponse, RetrievedChunk
            return RetrievalResponse(mode="hybrid", top_score=0.12, latency_ms=1.0, chunks=[
                RetrievedChunk(chunk_id="SOP-001#0", sop_id="SOP-001", title="T", text="...", dense_score=0.15, bm25_score=0.05, fused_score=0.12)
            ])
    agent = CopilotAgent(retriever=WeakRetriever(), ranker=None, gemini_stream_fn=fail_if_called, cache=None, min_relevance_threshold=0.45)
    res = await agent.answer(CopilotQueryRequest(query="what is the weather in Tokyo", stream=False))
    assert gemini_called is False
    assert res.abstained is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/unit/test_agent.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `schemas.py`, `cache.py`, `citations.py`, `copilot.py`, and `router.py`**

Implement normalized cache key builder, L1 `TTLCache` + L2 Redis `GET/SETEX` cache, regex `[SOP-XXX]` citation extractor/verifier, concurrent context gathering (`asyncio.gather` over `HybridRetriever`, Redis machine hot state, and `OptimizedRedisRanker`), abstention gate, `google-genai` async streaming (`gemini-2.5-flash`) with SSE frames (`token`, `context`, `verification`, `done`), and conditional cache write only when `grounded=True` and `abstained=False`.

- [ ] **Step 4: Run tests and commit**

Run: `.venv\Scripts\pytest tests/unit/test_agent.py -v`
Expected: PASS

```bash
git add src/copilot/agent/ tests/unit/test_agent.py
git commit -m "feat: add grounded streaming Gemini RAG copilot with citation verifier and L1/L2 cache"
```

---

### Task 7: FastAPI Assembly, Docker Packaging, Live Integration & Benchmark/Load-Test Suite

**Files:**
- Create: `src/copilot/main.py`, `Dockerfile`, `benchmarks/bench_event_pipeline.py`, `benchmarks/bench_ranker.py`, `benchmarks/bench_retrieval.py`, `benchmarks/bench_rag_cache.py`, `benchmarks/load_test.py`, `tests/integration/test_api_e2e.py`

**Interfaces:**
- Consumes: all module routers, `Settings`, DB/Redis/Qdrant/Gemini clients, `AsyncEventBatchWriter`, `BM25ChunkIndex`, `AsyncEmbedder`
- Produces: `app` (`src/copilot/main.py`), reproducible benchmark reports (JSON + console tables)

- [ ] **Step 1: Write failing API/auth & health integration test in `tests/integration/test_api_e2e.py`**

Test `/health` returns `200` without `X-API-Key`, `/api/v1/recommendations` returns `401` without valid `X-API-Key`, and full end-to-end event -> rank -> retrieval -> copilot flow succeeds with mocked or live services.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\pytest tests/integration/test_api_e2e.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'copilot.main'`

- [ ] **Step 3: Implement `src/copilot/main.py`, `Dockerfile`, and `benchmarks/*`**

Wire FastAPI lifespan (init MySQL pool, Redis, Qdrant, hydrate `BM25ChunkIndex` from MySQL, pre-warm `bge-small` ONNX model, start `AsyncEventBatchWriter`, flush cleanly on shutdown), register routers under `verify_api_key` dependency, expose `/health`, `/ready`, `/metrics`, build multi-stage `Dockerfile`, and write the 5 benchmark/load-test scripts.

- [ ] **Step 4: Run full unit suite + integration tests, then seed & run live benchmarks against `.env` services**

Run: `.venv\Scripts\pytest tests/ -v`
Run: `python -m copilot.seed.seeder` (requires user's `.env` keys)
Run: `python benchmarks/bench_event_pipeline.py && python benchmarks/bench_ranker.py && python benchmarks/bench_retrieval.py && python benchmarks/bench_rag_cache.py && python benchmarks/load_test.py`

- [ ] **Step 5: Commit**

```bash
git add src/copilot/main.py Dockerfile benchmarks/ tests/integration/
git commit -m "feat: assemble FastAPI production app, Dockerfile, and benchmark/load-test suite"
```
