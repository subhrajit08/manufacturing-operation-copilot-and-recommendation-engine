import pytest
from httpx import ASGITransport, AsyncClient

from copilot.agent.cache import TwoTierResponseCache
from copilot.agent.copilot import CopilotAgent
from copilot.config import Settings
from copilot.main import create_app
from copilot.ranking.schemas import RankedCandidate, RankResponse
from copilot.retrieval.schemas import RetrievalResponse, RetrievedChunk


def _test_settings() -> Settings:
    return Settings(
        database_url="mysql+asyncmy://u:p@localhost:3306/db",
        redis_url="redis://localhost:6379/0",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="test",
        gemini_api_key="test",
        app_api_key="test-api-key",
    )


@pytest.mark.asyncio
async def test_health_open_and_protected_routes_require_api_key():
    app = create_app(settings=_test_settings(), enable_lifespan=False)

    class StubRanker:
        async def rank(self, req):
            return RankResponse(
                machine_id=req.machine_id,
                fault_code=req.fault_code,
                strategy="optimized",
                cache_hit=False,
                latency_ms=0.8,
                items=[
                    RankedCandidate(
                        candidate_id="CAND-00001",
                        title="Replace SKF-7208 Bearing",
                        category="SPARE_PART",
                        part_number="SKF-7208-BECBP",
                        urgency=0.95,
                        fix_rate=0.94,
                        mttr_min=20,
                        stock=5,
                        cost=140.0,
                        score=0.96,
                        rank=1,
                    )
                ],
            )

    class StubRetriever:
        async def search(self, req):
            return RetrievalResponse(
                mode="hybrid",
                top_score=0.91,
                latency_ms=2.1,
                chunks=[
                    RetrievedChunk(
                        chunk_id="SOP-001#0",
                        sop_id="SOP-001",
                        title="Bearing Thermal Runaway",
                        text="Engage LOTO and inspect SKF-7208-BECBP bearing.",
                        machine_type="CNC_MILL",
                        fault_code="BEARING_THERMAL_ANOMALY",
                        dense_score=0.92,
                        bm25_score=11.0,
                        fused_score=0.91,
                    )
                ],
            )

    async def stub_gemini(**kwargs):
        yield "Engage LOTO and replace SKF-7208-BECBP [SOP-001]."

    app.state.optimized_ranker = StubRanker()
    app.state.hybrid_retriever = StubRetriever()
    app.state.copilot_agent = CopilotAgent(
        retriever=StubRetriever(),
        ranker=StubRanker(),
        correlator=None,
        gemini_stream_fn=stub_gemini,
        cache=TwoTierResponseCache(redis_client=None),
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        unauth_metrics = await client.get("/metrics")
        assert unauth_metrics.status_code == 401

        unauth_rank = await client.post(
            "/api/v1/recommendations",
            json={
                "machine_id": "M-001",
                "machine_type": "CNC_MILL",
                "fault_code": "BEARING_THERMAL_ANOMALY",
            },
        )
        assert unauth_rank.status_code == 401

        headers = {"X-API-Key": "test-api-key"}
        rank_res = await client.post(
            "/api/v1/recommendations",
            headers=headers,
            json={
                "machine_id": "M-001",
                "machine_type": "CNC_MILL",
                "fault_code": "BEARING_THERMAL_ANOMALY",
            },
        )
        assert rank_res.status_code == 200
        assert rank_res.json()["items"][0]["candidate_id"] == "CAND-00001"

        copilot_res = await client.post(
            "/api/v1/copilot/query",
            headers=headers,
            json={
                "query": "Fix ERR-402 bearing overheating",
                "machine_type": "CNC_MILL",
                "fault_code": "BEARING_THERMAL_ANOMALY",
                "stream": False,
            },
        )
        assert copilot_res.status_code == 200
        body = copilot_res.json()
        assert body["verification"]["grounded"] is True
        assert body["verification"]["verified_citations"] == ["SOP-001"]
