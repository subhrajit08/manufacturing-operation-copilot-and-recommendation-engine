"""Grounded streaming Gemini RAG Copilot orchestrator."""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

from copilot.agent.cache import TwoTierResponseCache, build_cache_key
from copilot.agent.citations import verify_citations
from copilot.agent.schemas import (
    CitationVerification,
    CopilotQueryRequest,
    CopilotResponse,
)
from copilot.logging_metrics import COPILOT_GROUNDING
from copilot.ranking.schemas import RankRequest
from copilot.retrieval.schemas import RetrievalRequest, RetrievalResponse, RetrievedChunk

SYSTEM_PROMPT = """You are a Real-Time Manufacturing Operations Copilot assisting plant engineers.
Strict Grounding Rules:
1. Answer ONLY using the provided Standard Operating Procedures (SOPs), live telemetry state, and ranked corrective actions.
2. Cite EVERY procedural step, threshold, safety interlock, or part specification inline using the exact bracketed ID, e.g. [SOP-001].
3. Never invent SOP IDs, part numbers, or sensor thresholds not present in the context.
4. Keep guidance crisp, actionable, and safety-first (lead with Lockout/Tagout if applicable)."""

ABSTENTION_TEXT = (
    "Insufficient verified SOP evidence found for this query (retrieval relevance below threshold). "
    "Please specify the machine type, fault code, or OEM error code so I can retrieve grounded procedures."
)


class RetrieverProto(Protocol):
    async def search(self, req: RetrievalRequest) -> RetrievalResponse: ...


class RankerProto(Protocol):
    async def rank(self, req: RankRequest) -> Any: ...


class CorrelatorProto(Protocol):
    async def get_machine_state(self, machine_id: str) -> Any: ...


GeminiStreamFn = Callable[..., AsyncIterator[str]]


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


class CopilotAgent:
    """Orchestrates hybrid retrieval, live telemetry/ranker context, Gemini streaming, and caching."""

    def __init__(
        self,
        *,
        retriever: RetrieverProto,
        ranker: RankerProto | None,
        correlator: CorrelatorProto | None,
        gemini_stream_fn: GeminiStreamFn,
        cache: TwoTierResponseCache | None,
        min_relevance_threshold: float = 0.45,
        corpus_version: str = "v1",
    ) -> None:
        self._retriever = retriever
        self._ranker = ranker
        self._correlator = correlator
        self._gemini_stream_fn = gemini_stream_fn
        self._cache = cache
        self._min_relevance = min_relevance_threshold
        self._corpus_version = corpus_version

    @staticmethod
    def _build_user_prompt(
        req: CopilotQueryRequest,
        chunks: list[RetrievedChunk],
        machine_state: dict[str, Any] | None,
        recommendations: list[dict[str, Any]],
    ) -> str:
        sop_block = "\n".join(
            f"- [{ch.sop_id}] (score={ch.fused_score:.3f}) {ch.title}: {ch.text}"
            for ch in chunks
        )
        state_block = json.dumps(machine_state) if machine_state else "None provided"
        rec_block = (
            "\n".join(
                f"- {r['candidate_id']}: {r['title']} | part={r['part_number']} | "
                f"MTTR={r['mttr_min']}m | stock={r['stock']} | score={r['score']:.3f}"
                for r in recommendations[:5]
            )
            if recommendations
            else "None available"
        )
        return (
            f"Operator Query: {req.query}\n\n"
            f"Live Machine State:\n{state_block}\n\n"
            f"Top Ranked Corrective Actions:\n{rec_block}\n\n"
            f"Retrieved SOP Context:\n{sop_block}\n\n"
            "Provide step-by-step grounded guidance with [SOP-xxx] citations."
        )

    async def _gather_context(
        self,
        req: CopilotQueryRequest,
    ) -> tuple[RetrievalResponse, dict[str, Any] | None, list[dict[str, Any]]]:
        machine_state_dict: dict[str, Any] | None = None
        resolved_mt = req.machine_type
        resolved_fc = req.fault_code

        if req.machine_id and self._correlator is not None:
            state_obj = await self._correlator.get_machine_state(req.machine_id)
            machine_state_dict = state_obj.model_dump(mode="json")
            if not resolved_mt:
                resolved_mt = state_obj.machine_type
            if not resolved_fc:
                resolved_fc = state_obj.active_fault

        retrieval_task = self._retriever.search(
            RetrievalRequest(
                query=req.query,
                top_k=req.top_k,
                mode="hybrid",
                machine_type=resolved_mt,
                fault_code=resolved_fc,
            )
        )

        if self._ranker is not None and resolved_mt and resolved_fc:
            rank_task = self._ranker.rank(
                RankRequest(
                    machine_id=req.machine_id or "FLEET",
                    machine_type=resolved_mt,
                    fault_code=resolved_fc,
                    top_k=5,
                )
            )
            retrieval_res, rank_res = await asyncio.gather(retrieval_task, rank_task)
            recs = [item.model_dump(mode="json") for item in rank_res.items]
        else:
            retrieval_res = await retrieval_task
            recs = []

        return retrieval_res, machine_state_dict, recs

    async def answer(self, req: CopilotQueryRequest) -> CopilotResponse:
        """Execute full grounded RAG pipeline and return structured JSON response."""
        t0 = time.perf_counter()
        cache_key = build_cache_key(
            req.query,
            req.machine_id,
            req.machine_type,
            req.fault_code,
            self._corpus_version,
            top_k=req.top_k,
        )
        if req.use_cache and self._cache is not None:
            cached, layer = await self._cache.get(cache_key)
            if cached is not None:
                return CopilotResponse(
                    answer=cached["answer"],
                    abstained=False,
                    cache_hit=layer,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    verification=CitationVerification(**cached["verification"]),
                    retrieved_sops=[RetrievedChunk(**c) for c in cached["retrieved_sops"]],
                    recommended_actions=cached["recommended_actions"],
                )

        retrieval, machine_state, recs = await self._gather_context(req)
        if not retrieval.chunks or retrieval.top_score < self._min_relevance:
            COPILOT_GROUNDING.labels(status="abstained").inc()
            return CopilotResponse(
                answer=ABSTENTION_TEXT,
                abstained=True,
                cache_hit="none",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                verification=CitationVerification(
                    grounded=True,
                    verified_citations=[],
                    unverified_citations=[],
                    citation_coverage=1.0,
                ),
                retrieved_sops=retrieval.chunks,
                recommended_actions=recs,
            )

        user_prompt = self._build_user_prompt(req, retrieval.chunks, machine_state, recs)
        tokens: list[str] = []
        async for chunk in self._gemini_stream_fn(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        ):
            tokens.append(chunk)
        full_answer = "".join(tokens).strip()

        allowed_sops = {ch.sop_id for ch in retrieval.chunks}
        verification = verify_citations(full_answer, allowed_sops)
        COPILOT_GROUNDING.labels(
            status="grounded" if verification.grounded else "ungrounded"
        ).inc()

        if req.use_cache and self._cache is not None and verification.grounded:
            await self._cache.set(
                cache_key,
                {
                    "answer": full_answer,
                    "verification": verification.model_dump(mode="json"),
                    "retrieved_sops": [c.model_dump(mode="json") for c in retrieval.chunks],
                    "recommended_actions": recs,
                },
            )

        return CopilotResponse(
            answer=full_answer,
            abstained=False,
            cache_hit="none",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            verification=verification,
            retrieved_sops=retrieval.chunks,
            recommended_actions=recs,
        )

    async def stream_sse(self, req: CopilotQueryRequest) -> AsyncIterator[str]:
        """Stream SSE frames (`context`, `token`, `verification`, `done`) for real-time UX."""
        t0 = time.perf_counter()
        cache_key = build_cache_key(
            req.query,
            req.machine_id,
            req.machine_type,
            req.fault_code,
            self._corpus_version,
            top_k=req.top_k,
        )
        if req.use_cache and self._cache is not None:
            cached, layer = await self._cache.get(cache_key)
            if cached is not None:
                yield _format_sse(
                    "context",
                    {
                        "cache_hit": layer,
                        "retrieved_sops": cached["retrieved_sops"],
                        "recommended_actions": cached["recommended_actions"],
                    },
                )
                yield _format_sse("token", {"text": cached["answer"]})
                yield _format_sse("verification", cached["verification"])
                yield _format_sse(
                    "done",
                    {
                        "abstained": False,
                        "cache_hit": layer,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    },
                )
                return

        retrieval, machine_state, recs = await self._gather_context(req)
        sops_payload = [c.model_dump(mode="json") for c in retrieval.chunks]
        yield _format_sse(
            "context",
            {
                "cache_hit": "none",
                "top_score": retrieval.top_score,
                "retrieved_sops": sops_payload,
                "recommended_actions": recs,
            },
        )

        if not retrieval.chunks or retrieval.top_score < self._min_relevance:
            COPILOT_GROUNDING.labels(status="abstained").inc()
            yield _format_sse("token", {"text": ABSTENTION_TEXT})
            yield _format_sse(
                "verification",
                {
                    "grounded": True,
                    "verified_citations": [],
                    "unverified_citations": [],
                    "citation_coverage": 1.0,
                },
            )
            yield _format_sse(
                "done",
                {
                    "abstained": True,
                    "cache_hit": "none",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                },
            )
            return

        user_prompt = self._build_user_prompt(req, retrieval.chunks, machine_state, recs)
        tokens: list[str] = []
        async for chunk in self._gemini_stream_fn(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        ):
            tokens.append(chunk)
            yield _format_sse("token", {"text": chunk})

        full_answer = "".join(tokens).strip()
        allowed_sops = {ch.sop_id for ch in retrieval.chunks}
        verification = verify_citations(full_answer, allowed_sops)
        COPILOT_GROUNDING.labels(
            status="grounded" if verification.grounded else "ungrounded"
        ).inc()

        ver_dict = verification.model_dump(mode="json")
        if req.use_cache and self._cache is not None and verification.grounded:
            await self._cache.set(
                cache_key,
                {
                    "answer": full_answer,
                    "verification": ver_dict,
                    "retrieved_sops": sops_payload,
                    "recommended_actions": recs,
                },
            )

        yield _format_sse("verification", ver_dict)
        yield _format_sse(
            "done",
            {
                "abstained": False,
                "cache_hit": "none",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            },
        )
