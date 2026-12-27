import pytest
from redis.exceptions import RedisError

from copilot.agent.cache import TwoTierResponseCache, build_cache_key
from copilot.agent.citations import verify_citations
from copilot.agent.copilot import CopilotAgent
from copilot.agent.schemas import CopilotQueryRequest
from copilot.retrieval.schemas import RetrievalResponse, RetrievedChunk


def test_citation_verifier_flags_fabricated_sop_ids():
    v = verify_citations(
        "Check coolant valve [SOP-001] and replace [SOP-999].",
        allowed_sop_ids={"SOP-001", "SOP-002"},
    )
    assert v.grounded is False
    assert v.verified_citations == ["SOP-001"]
    assert v.unverified_citations == ["SOP-999"]


def test_citation_verifier_requires_at_least_one_valid_citation():
    v = verify_citations(
        "Restart the machine without referencing any procedure.",
        allowed_sop_ids={"SOP-001"},
    )
    assert v.grounded is False
    assert v.verified_citations == []


def test_citation_verifier_accepts_grounded_text():
    v = verify_citations(
        "Engage LOTO [SOP-001] and swap bearing [SOP-002].",
        allowed_sop_ids={"SOP-001", "SOP-002"},
    )
    assert v.grounded is True
    assert v.verified_citations == ["SOP-001", "SOP-002"]
    assert v.unverified_citations == []


def test_citation_verifier_handles_grouped_bracket_citations():
    v = verify_citations(
        "Follow LOTO and bearing checks [SOP-001, SOP-002].",
        allowed_sop_ids={"SOP-001", "SOP-002"},
    )
    assert v.grounded is True
    assert v.verified_citations == ["SOP-001", "SOP-002"]


@pytest.mark.asyncio
async def test_abstention_gate_blocks_gemini_call_on_irrelevant_query():
    gemini_called = False

    async def fail_if_called(**kwargs):
        nonlocal gemini_called
        gemini_called = True
        yield "should not run"

    class WeakRetriever:
        async def search(self, req):
            return RetrievalResponse(
                mode="hybrid",
                top_score=0.12,
                latency_ms=1.0,
                chunks=[
                    RetrievedChunk(
                        chunk_id="SOP-001#0",
                        sop_id="SOP-001",
                        title="T",
                        text="...",
                        dense_score=0.15,
                        bm25_score=0.05,
                        fused_score=0.12,
                    )
                ],
            )

    agent = CopilotAgent(
        retriever=WeakRetriever(),
        ranker=None,
        correlator=None,
        gemini_stream_fn=fail_if_called,
        cache=None,
        min_relevance_threshold=0.45,
    )
    res = await agent.answer(
        CopilotQueryRequest(query="what is the weather in Tokyo", stream=False)
    )
    assert gemini_called is False
    assert res.abstained is True


@pytest.mark.asyncio
async def test_grounded_answer_caches_in_l1_and_skips_ungrounded_caching():
    calls = 0

    async def fake_gemini(**kwargs):
        nonlocal calls
        calls += 1
        yield "Engage LOTO and inspect bearing [SOP-001]."

    class StrongRetriever:
        async def search(self, req):
            return RetrievalResponse(
                mode="hybrid",
                top_score=0.91,
                latency_ms=2.0,
                chunks=[
                    RetrievedChunk(
                        chunk_id="SOP-001#0",
                        sop_id="SOP-001",
                        title="Bearing Thermal",
                        text="Engage LOTO and inspect bearing SKF-7208.",
                        machine_type="CNC_MILL",
                        fault_code="BEARING_THERMAL_ANOMALY",
                        dense_score=0.92,
                        bm25_score=12.0,
                        fused_score=0.91,
                    )
                ],
            )

    cache = TwoTierResponseCache(redis_client=None, l1_ttl_sec=60)
    agent = CopilotAgent(
        retriever=StrongRetriever(),
        ranker=None,
        correlator=None,
        gemini_stream_fn=fake_gemini,
        cache=cache,
        min_relevance_threshold=0.45,
    )
    req = CopilotQueryRequest(query="Fix ERR-402 bearing overheating", stream=False)
    res1 = await agent.answer(req)
    res2 = await agent.answer(req)

    assert res1.abstained is False
    assert res1.verification.grounded is True
    assert res1.cache_hit == "none"
    assert res2.cache_hit == "l1"
    assert calls == 1
    assert build_cache_key(" Fix   ERR-402 ", None, None, None, "v1") == build_cache_key(
        "fix err-402", None, None, None, "v1"
    )


@pytest.mark.asyncio
async def test_ungrounded_stream_is_not_cached_and_emits_sse_frames():
    async def hallucinating_gemini(**kwargs):
        yield "Swap rotor using [SOP-999]."

    class StrongRetriever:
        async def search(self, req):
            return RetrievalResponse(
                mode="hybrid",
                top_score=0.90,
                latency_ms=1.5,
                chunks=[
                    RetrievedChunk(
                        chunk_id="SOP-001#0",
                        sop_id="SOP-001",
                        title="Bearing Thermal",
                        text="Inspect bearing SKF-7208.",
                        machine_type="CNC_MILL",
                        fault_code="BEARING_THERMAL_ANOMALY",
                        dense_score=0.90,
                        bm25_score=10.0,
                        fused_score=0.90,
                    )
                ],
            )

    cache = TwoTierResponseCache(redis_client=None, l1_ttl_sec=60)
    agent = CopilotAgent(
        retriever=StrongRetriever(),
        ranker=None,
        correlator=None,
        gemini_stream_fn=hallucinating_gemini,
        cache=cache,
        min_relevance_threshold=0.45,
    )
    req = CopilotQueryRequest(query="Inspect bearing ERR-402", stream=True)
    frames = [frame async for frame in agent.stream_sse(req)]
    joined = "".join(frames)

    assert "event: context" in joined
    assert "event: token" in joined
    assert "event: verification" in joined
    assert "event: done" in joined
    assert '"grounded": false' in joined

    key = build_cache_key(req.query, None, None, None, "v1", top_k=req.top_k)
    cached_val, layer = await cache.get(key)
    assert cached_val is None and layer == "none"


def test_cache_key_distinguishes_top_k():
    k1 = build_cache_key("fix bearing", "M-001", "CNC_MILL", "ERR", "v1", top_k=1)
    k5 = build_cache_key("fix bearing", "M-001", "CNC_MILL", "ERR", "v1", top_k=5)
    assert k1 != k5


@pytest.mark.asyncio
async def test_cache_survives_redis_error_on_get_and_set():
    class BrokenRedis:
        async def get(self, key: str):
            raise RedisError("connection reset")

        async def setex(self, key: str, ttl: int, val: str):
            raise RedisError("connection reset")

    cache = TwoTierResponseCache(redis_client=BrokenRedis(), l1_ttl_sec=60)
    val, layer = await cache.get("k1")
    assert val is None and layer == "none"

    await cache.set("k1", {"answer": "ok"})
    val2, layer2 = await cache.get("k1")
    assert val2 == {"answer": "ok"} and layer2 == "l1"
