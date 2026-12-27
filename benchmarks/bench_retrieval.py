"""Evaluate BM25-only vs Dense-only vs Hybrid (0.6/0.4) retrieval accuracy and latency."""

import asyncio
import statistics
import time

from benchmarks.common import pct, write_report
from copilot.clients.qdrant_client import create_qdrant_client
from copilot.config import get_settings
from copilot.db.session import create_engine_and_sessionmaker, ensure_windows_selector_event_loop
from copilot.retrieval.bm25_index import BM25ChunkIndex
from copilot.retrieval.embedder import AsyncEmbedder
from copilot.retrieval.hybrid import HybridRetriever
from copilot.retrieval.schemas import RetrievalRequest
from copilot.seed.generator import generate_dataset


async def run_benchmark() -> dict:
    cfg = get_settings()
    engine, session_factory = create_engine_and_sessionmaker(cfg)
    qdrant = create_qdrant_client(cfg)
    embedder = AsyncEmbedder(model_name=cfg.embedding_model, max_workers=2)
    await embedder.warmup()
    bm25_index = await BM25ChunkIndex.hydrate_from_mysql(session_factory)

    retriever = HybridRetriever(
        qdrant_client=qdrant,
        embedder=embedder,
        bm25_index=bm25_index,
        collection_name=cfg.qdrant_collection,
        dense_weight=cfg.dense_weight,
        bm25_weight=cfg.bm25_weight,
        bm25_sat_k=cfg.bm25_saturation_k,
    )
    dataset = generate_dataset(seed=42, num_candidates=6200)
    pos_queries = [q for q in dataset.eval_queries if not q.is_negative]
    neg_queries = [q for q in dataset.eval_queries if q.is_negative]

    results: dict[str, dict] = {}
    try:
        for mode in ("bm25", "dense", "hybrid"):
            latencies: list[float] = []
            top_scores: list[float] = []
            mrr_scores: list[float] = []
            recall_hits = 0

            for q in pos_queries:
                t0 = time.perf_counter()
                res = await retriever.search(
                    RetrievalRequest(
                        query=q.query,
                        top_k=5,
                        mode=mode,
                        machine_type=q.machine_type,
                        fault_code=q.fault_code,
                    )
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)
                top_scores.append(res.top_score)
                returned_sops = [c.sop_id for c in res.chunks]
                expected = set(q.expected_sop_ids)
                if expected & set(returned_sops):
                    recall_hits += 1
                rr = 0.0
                for idx, sid in enumerate(returned_sops, start=1):
                    if sid in expected:
                        rr = 1.0 / idx
                        break
                mrr_scores.append(rr)

            neg_abstained = 0
            neg_top_scores: list[float] = []
            for q in neg_queries:
                res = await retriever.search(RetrievalRequest(query=q.query, top_k=5, mode=mode))
                neg_top_scores.append(res.top_score)
                if res.top_score < cfg.min_relevance_threshold:
                    neg_abstained += 1

            results[mode] = {
                "positive_queries": len(pos_queries),
                "mean_top_score": round(statistics.mean(top_scores), 4),
                "recall_at_5": round(recall_hits / len(pos_queries), 4),
                "mrr_at_5": round(statistics.mean(mrr_scores), 4),
                "negative_abstention_rate": round(neg_abstained / len(neg_queries), 4),
                "negative_mean_top_score": round(statistics.mean(neg_top_scores), 4),
                "latency_ms": {"p50": round(statistics.median(latencies), 3), "p95": pct(latencies, 95)},
            }

        write_report("retrieval.json", results)
        return results
    finally:
        embedder.close()
        await qdrant.close()
        await engine.dispose()


if __name__ == "__main__":
    ensure_windows_selector_event_loop()
    asyncio.run(run_benchmark())
