"""FastAPI application factory, lifespan management, and health/metrics routes."""

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from copilot.agent.cache import TwoTierResponseCache
from copilot.agent.copilot import CopilotAgent
from copilot.agent.router import router as agent_router
from copilot.auth import verify_api_key
from copilot.clients.gemini_client import GeminiStreamingClient
from copilot.clients.qdrant_client import create_qdrant_client
from copilot.clients.redis_client import create_redis_client
from copilot.config import Settings, get_settings
from copilot.db.session import create_engine_and_sessionmaker
from copilot.ingestion.batch_writer import AsyncEventBatchWriter, mysql_flush_events
from copilot.ingestion.correlator import EventCorrelator
from copilot.ingestion.router import router as ingestion_router
from copilot.logging_metrics import REQUEST_LATENCY, configure_logging, get_logger
from copilot.ranking.ranker import BaselinePythonRanker, OptimizedRedisRanker
from copilot.ranking.router import router as ranking_router
from copilot.ranking.schemas import RankRequest
from copilot.retrieval.bm25_index import BM25ChunkIndex
from copilot.retrieval.embedder import AsyncEmbedder
from copilot.retrieval.hybrid import HybridRetriever
from copilot.retrieval.router import router as retrieval_router

logger = get_logger("main")


def create_app(
    settings: Settings | None = None,
    *,
    enable_lifespan: bool = True,
) -> FastAPI:
    """Construct the FastAPI application with optional managed lifespan."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine, session_factory = create_engine_and_sessionmaker(cfg)
        redis_client = create_redis_client(cfg)
        qdrant_client = create_qdrant_client(cfg)
        gemini_client = GeminiStreamingClient(cfg)
        embedder = AsyncEmbedder(model_name=cfg.embedding_model, max_workers=2)

        async def _flush_fn(events):
            await mysql_flush_events(session_factory, events)

        batch_writer = AsyncEventBatchWriter(
            flush_fn=_flush_fn,
            max_batch_size=cfg.event_batch_size,
            flush_interval_s=cfg.event_flush_interval_ms / 1000.0,
        )
        optimized_ranker = OptimizedRedisRanker(
            redis_client=redis_client,
            l1_ttl_sec=cfg.ranker_l1_ttl_sec,
        )
        baseline_ranker = BaselinePythonRanker()

        async def _rank_on_fault(
            machine_id: str, machine_type: str, fault_code: str
        ) -> list[dict[str, Any]]:
            res = await optimized_ranker.rank(
                RankRequest(
                    machine_id=machine_id,
                    machine_type=machine_type,
                    fault_code=fault_code,
                    top_k=5,
                )
            )
            return [item.model_dump(mode="json") for item in res.items]

        correlator = EventCorrelator(
            redis_client=redis_client,
            session_factory=session_factory,
            batch_writer=batch_writer,
            window_sec=cfg.correlation_window_sec,
            rank_callback=_rank_on_fault,
        )

        # Hydrate BM25 from MySQL and warm ONNX embedder concurrently
        async def _safe_hydrate_bm25() -> BM25ChunkIndex:
            try:
                return await BM25ChunkIndex.hydrate_from_mysql(session_factory)
            except Exception as exc:  # noqa: BLE001
                logger.warning("bm25_hydration_skipped", error=str(exc))
                return BM25ChunkIndex.from_chunks([])

        bm25_index, _ = await asyncio.gather(_safe_hydrate_bm25(), embedder.warmup())
        hybrid_retriever = HybridRetriever(
            qdrant_client=qdrant_client,
            embedder=embedder,
            bm25_index=bm25_index,
            collection_name=cfg.qdrant_collection,
            dense_weight=cfg.dense_weight,
            bm25_weight=cfg.bm25_weight,
            bm25_sat_k=cfg.bm25_saturation_k,
        )
        rag_cache = TwoTierResponseCache(
            redis_client=redis_client,
            l1_ttl_sec=cfg.rag_l1_ttl_sec,
            l2_ttl_sec=cfg.rag_l2_ttl_sec,
        )
        copilot_agent = CopilotAgent(
            retriever=hybrid_retriever,
            ranker=optimized_ranker,
            correlator=correlator,
            gemini_stream_fn=gemini_client.stream_generate,
            cache=rag_cache,
            min_relevance_threshold=cfg.min_relevance_threshold,
            corpus_version=cfg.corpus_version,
        )

        app.state.settings = cfg
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.redis = redis_client
        app.state.qdrant = qdrant_client
        app.state.gemini = gemini_client
        app.state.embedder = embedder
        app.state.batch_writer = batch_writer
        app.state.optimized_ranker = optimized_ranker
        app.state.baseline_ranker = baseline_ranker
        app.state.correlator = correlator
        app.state.bm25_index = bm25_index
        app.state.hybrid_retriever = hybrid_retriever
        app.state.copilot_agent = copilot_agent

        await batch_writer.start()
        logger.info("copilot_startup_complete", bm25_chunks=bm25_index.size)
        try:
            yield
        finally:
            await batch_writer.stop()
            embedder.close()
            await gemini_client.close()
            await qdrant_client.close()
            await redis_client.aclose()
            await engine.dispose()
            logger.info("copilot_shutdown_complete")

    app = FastAPI(
        title="Real-Time Manufacturing Operations Copilot",
        version="0.1.0",
        lifespan=lifespan if enable_lifespan else None,
    )
    app.state.settings = cfg

    @app.middleware("http")
    async def observability_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_s = time.perf_counter() - t0
        REQUEST_LATENCY.labels(
            endpoint=request.url.path,
            method=request.method,
            status=str(response.status_code),
        ).observe(elapsed_s)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": cfg.app_name}

    @app.get("/ready", tags=["system"])
    async def ready(request: Request) -> JSONResponse:
        checks: dict[str, Any] = {}
        healthy = True

        # MySQL check
        try:
            async with request.app.state.session_factory() as session:
                await session.execute(text("SELECT 1"))
            checks["mysql"] = "ok"
        except Exception as exc:  # noqa: BLE001
            checks["mysql"] = f"error: {exc}"
            healthy = False

        # Redis check
        try:
            await request.app.state.redis.ping()
            checks["redis"] = "ok"
        except Exception as exc:  # noqa: BLE001
            checks["redis"] = f"error: {exc}"
            healthy = False

        # Qdrant check
        try:
            exists = await request.app.state.qdrant.collection_exists(cfg.qdrant_collection)
            checks["qdrant"] = "ok" if exists else "collection_missing"
            if not exists:
                healthy = False
        except Exception as exc:  # noqa: BLE001
            checks["qdrant"] = f"error: {exc}"
            healthy = False

        bm25_idx = getattr(request.app.state, "bm25_index", None)
        checks["bm25_chunks"] = bm25_idx.size if bm25_idx else 0

        code = status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=code, content={"ready": healthy, "checks": checks})

    @app.get("/metrics", tags=["system"], dependencies=[Depends(verify_api_key)])
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(ingestion_router)
    app.include_router(ranking_router)
    app.include_router(retrieval_router)
    app.include_router(agent_router)
    return app
