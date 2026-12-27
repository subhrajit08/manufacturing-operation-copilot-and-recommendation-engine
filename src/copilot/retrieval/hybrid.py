"""Globally calibrated hybrid retrieval combining Qdrant dense and BM25 sparse search."""

import asyncio
import time
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from copilot.logging_metrics import RETRIEVAL_LATENCY
from copilot.retrieval.bm25_index import BM25ChunkIndex
from copilot.retrieval.embedder import AsyncEmbedder
from copilot.retrieval.schemas import RetrievalRequest, RetrievalResponse, RetrievedChunk


def calibrate_and_fuse(
    *,
    dense_score: float,
    bm25_score: float,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
    bm25_sat_k: float = 6.0,
) -> float:
    """Calibrate dense cosine and BM25 onto [0, 1] globally and fuse with configured weights."""
    dense_cal = max(0.0, min(1.0, dense_score))
    bm25_pos = max(0.0, bm25_score)
    bm25_cal = bm25_pos / (bm25_pos + bm25_sat_k) if bm25_pos > 0.0 else 0.0
    return round(dense_weight * dense_cal + bm25_weight * bm25_cal, 6)


class HybridRetriever:
    """Executes dense Qdrant, sparse BM25, or calibrated 0.6/0.4 hybrid retrieval."""

    def __init__(
        self,
        *,
        qdrant_client: AsyncQdrantClient,
        embedder: AsyncEmbedder,
        bm25_index: BM25ChunkIndex,
        collection_name: str = "manufacturing_sops",
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        bm25_sat_k: float = 6.0,
    ) -> None:
        self._qdrant = qdrant_client
        self._embedder = embedder
        self._bm25 = bm25_index
        self._collection = collection_name
        self._dense_weight = dense_weight
        self._bm25_weight = bm25_weight
        self._bm25_sat_k = bm25_sat_k

    @staticmethod
    def _build_qdrant_filter(req: RetrievalRequest) -> Filter | None:
        must: list[FieldCondition] = []
        if req.machine_type:
            must.append(
                FieldCondition(key="machine_type", match=MatchValue(value=req.machine_type))
            )
        if req.fault_code:
            must.append(FieldCondition(key="fault_code", match=MatchValue(value=req.fault_code)))
        return Filter(must=must) if must else None

    async def _search_dense(
        self,
        req: RetrievalRequest,
        limit: int,
    ) -> list[tuple[dict[str, Any], float]]:
        vector = await self._embedder.embed_query(req.query)
        q_filter = self._build_qdrant_filter(req)
        resp = await self._qdrant.query_points(
            collection_name=self._collection,
            query=vector,
            query_filter=q_filter,
            limit=limit,
            with_payload=True,
        )
        return [
            (dict(pt.payload or {}), float(pt.score))
            for pt in resp.points
            if pt.payload is not None
        ]

    async def _search_bm25(
        self,
        req: RetrievalRequest,
        limit: int,
    ) -> list[tuple[dict[str, Any], float]]:
        return self._bm25.search(
            req.query,
            top_k=limit,
            machine_type=req.machine_type,
            fault_code=req.fault_code,
        )

    async def search(self, req: RetrievalRequest) -> RetrievalResponse:
        t0 = time.perf_counter()
        candidate_limit = max(req.top_k * 4, 24)

        dense_hits: list[tuple[dict[str, Any], float]] = []
        bm25_hits: list[tuple[dict[str, Any], float]] = []

        if req.mode == "hybrid":
            dense_hits, bm25_hits = await asyncio.gather(
                self._search_dense(req, candidate_limit),
                self._search_bm25(req, candidate_limit),
            )
        elif req.mode == "dense":
            dense_hits = await self._search_dense(req, candidate_limit)
        else:
            bm25_hits = await self._search_bm25(req, candidate_limit)

        merged: dict[str, dict[str, Any]] = {}
        for payload, d_score in dense_hits:
            cid = str(payload["chunk_id"])
            entry = merged.setdefault(
                cid, {"payload": payload, "dense_score": 0.0, "bm25_score": 0.0}
            )
            entry["dense_score"] = max(entry["dense_score"], d_score)

        for payload, b_score in bm25_hits:
            cid = str(payload["chunk_id"])
            entry = merged.setdefault(
                cid, {"payload": payload, "dense_score": 0.0, "bm25_score": 0.0}
            )
            entry["bm25_score"] = max(entry["bm25_score"], b_score)

        chunks: list[RetrievedChunk] = []
        for cid, entry in merged.items():
            p = entry["payload"]
            d_raw = float(entry["dense_score"])
            b_raw = float(entry["bm25_score"])
            if req.mode == "dense":
                fused = round(max(0.0, min(1.0, d_raw)), 6)
            elif req.mode == "bm25":
                fused = round(b_raw / (b_raw + self._bm25_sat_k) if b_raw > 0 else 0.0, 6)
            else:
                fused = calibrate_and_fuse(
                    dense_score=d_raw,
                    bm25_score=b_raw,
                    dense_weight=self._dense_weight,
                    bm25_weight=self._bm25_weight,
                    bm25_sat_k=self._bm25_sat_k,
                )
            chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    sop_id=str(p["sop_id"]),
                    title=str(p["title"]),
                    text=str(p["text"]),
                    machine_type=p.get("machine_type"),
                    fault_code=p.get("fault_code"),
                    dense_score=round(d_raw, 6),
                    bm25_score=round(b_raw, 6),
                    fused_score=fused,
                )
            )

        chunks.sort(key=lambda ch: ch.fused_score, reverse=True)
        top_chunks = chunks[: req.top_k]
        top_score = top_chunks[0].fused_score if top_chunks else 0.0

        elapsed_s = time.perf_counter() - t0
        RETRIEVAL_LATENCY.labels(mode=req.mode).observe(elapsed_s)
        return RetrievalResponse(
            mode=req.mode,
            top_score=top_score,
            latency_ms=round(elapsed_s * 1000.0, 3),
            chunks=top_chunks,
        )
