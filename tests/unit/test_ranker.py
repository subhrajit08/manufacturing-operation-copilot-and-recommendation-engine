import pytest

from copilot.ranking.ranker import BaselinePythonRanker, OptimizedRedisRanker, score_candidate
from copilot.ranking.schemas import RankContext, RankRequest


def test_baseline_ranker_respects_context_filters_and_order():
    candidates = [
        {
            "candidate_id": "A1",
            "title": "Replace front bearing",
            "category": "SPARE_PART",
            "part_number": "SKF-7208",
            "machine_type": "CNC_MILL",
            "fault_code": "BEARING_THERMAL_ANOMALY",
            "urgency": 0.90,
            "fix_rate": 0.95,
            "mttr_min": 15,
            "stock": 5,
            "cost": 120.0,
        },
        {
            "candidate_id": "A2",
            "title": "Out of stock part",
            "category": "SPARE_PART",
            "part_number": "SKF-9999",
            "machine_type": "CNC_MILL",
            "fault_code": "BEARING_THERMAL_ANOMALY",
            "urgency": 0.99,
            "fix_rate": 0.99,
            "mttr_min": 5,
            "stock": 0,
            "cost": 50.0,
        },
        {
            "candidate_id": "A3",
            "title": "Too expensive kit",
            "category": "SPARE_PART",
            "part_number": "SKF-EXP",
            "machine_type": "CNC_MILL",
            "fault_code": "BEARING_THERMAL_ANOMALY",
            "urgency": 0.95,
            "fix_rate": 0.95,
            "mttr_min": 10,
            "stock": 3,
            "cost": 950.0,
        },
    ]
    req = RankRequest(
        machine_id="M-001",
        machine_type="CNC_MILL",
        fault_code="BEARING_THERMAL_ANOMALY",
        top_k=5,
        context=RankContext(in_stock_only=True, max_cost=500.0),
    )
    res = BaselinePythonRanker().rank(req, candidates)
    assert [c.candidate_id for c in res.items] == ["A1"]
    assert res.strategy == "baseline"


def test_score_candidate_boosts_low_mttr_and_preferred_category():
    cand = {
        "urgency": 0.8,
        "fix_rate": 0.9,
        "mttr_min": 18,
        "stock": 4,
        "cost": 100.0,
        "category": "DIAGNOSTIC",
    }
    base = score_candidate(cand, RankContext())
    boosted = score_candidate(
        cand, RankContext(prefer_low_mttr=True, preferred_category="DIAGNOSTIC")
    )
    assert base is not None and boosted is not None
    assert boosted > base


@pytest.mark.asyncio
async def test_optimized_ranker_handles_missing_zset_and_falls_back_gracefully():
    class EmptyRedis:
        def register_script(self, script: str):
            async def run(keys, args):
                return []

            return run

    ranker = OptimizedRedisRanker(redis_client=EmptyRedis())
    req = RankRequest(
        machine_id="UNKNOWN-999",
        machine_type="LASER_CUTTER",
        fault_code="UNKNOWN_FAULT",
        top_k=5,
    )
    res = await ranker.rank(req)
    assert res.items == []
    assert res.strategy == "optimized"
