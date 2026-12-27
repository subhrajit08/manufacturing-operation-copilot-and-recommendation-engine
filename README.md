# Real-Time Manufacturing Operations Copilot & Low-Latency Recommendation Engine

Production-ready async FastAPI backend combining correlated telemetry ingestion, O(K) multi-signal Redis ranking over 6,200+ candidate actions, calibrated `BAAI/bge-small-en-v1.5` + `BM25Okapi` hybrid retrieval (`0.6/0.4` fusion), and a grounded streaming **Gemini** RAG copilot with inline `[SOP-xxx]` citation verification and L1/L2 caching.

## Architecture

- **Ingestion & Correlation (`src/copilot/ingestion/`):** Redis 60s sliding-window multi-sensor correlation, synchronous MySQL `CorrelatedIncident` writes, and async batched raw telemetry persistence (`AsyncEventBatchWriter`).
- **O(K) Multi-Signal Ranker (`src/copilot/ranking/`):** Fault-partitioned Redis Sorted Sets + atomic Lua re-ranking (`O(log N + M)`) with L1 TTL cache, alongside a preserved `O(N)` Python/MySQL baseline (`strategy="baseline"`).
- **Calibrated Hybrid Retrieval (`src/copilot/retrieval/`):** Qdrant dense vector search (`BAAI/bge-small-en-v1.5` via ONNX `fastembed`) + in-memory `BM25Okapi` (Lucene non-negative IDF) fused via `0.6 * dense_cal + 0.4 * bm25_cal`.
- **Grounded Streaming RAG Copilot (`src/copilot/agent/`):** Concurrent context gather (`asyncio.gather`), relevance abstention gate, `google-genai` streaming (`gemini-2.5-flash`), post-stream `[SOP-xxx]` citation verification, and L1/L2 caching.

## Production Setup

1. Copy `.env.example` to `.env` and fill your live **MySQL**, **Redis**, **Qdrant**, **Gemini**, and **`APP_API_KEY`** values.
2. Run MySQL schema migrations:
   ```bash
   .venv\Scripts\alembic.exe upgrade head
   ```
3. Seed MySQL, Redis ZSETs/Hashes, and Qdrant (`manufacturing_sops`):
   ```bash
   .venv\Scripts\python.exe -m copilot.seed.seeder
   ```
4. Start the API server:
   ```bash
   .venv\Scripts\uvicorn.exe copilot.asgi:app --host 0.0.0.0 --port 8000
   ```

## Verification & Benchmarks

Run unit & integration tests:
```bash
.venv\Scripts\pytest.exe tests/ -v
```

Run reproducible benchmarks against your live cloud stack:
```bash
.venv\Scripts\python.exe -m benchmarks.bench_event_pipeline
.venv\Scripts\python.exe -m benchmarks.bench_ranker
.venv\Scripts\python.exe -m benchmarks.bench_retrieval
.venv\Scripts\python.exe -m benchmarks.bench_rag_cache
.venv\Scripts\python.exe -m benchmarks.load_test --base-url http://127.0.0.1:8000 --rps 200 --duration 10
```
