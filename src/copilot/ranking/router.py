"""FastAPI endpoint for O(K) and baseline O(N) recommendation ranking."""

from fastapi import APIRouter, Depends, Request

from copilot.auth import verify_api_key
from copilot.ranking.ranker import BaselinePythonRanker, OptimizedRedisRanker
from copilot.ranking.schemas import RankRequest, RankResponse

router = APIRouter(
    prefix="/api/v1",
    tags=["ranking"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("/recommendations", response_model=RankResponse)
async def recommend_actions(
    payload: RankRequest,
    request: Request,
) -> RankResponse:
    """Rank corrective actions using O(K) Redis ZSET/Lua or O(N) baseline."""
    if payload.strategy == "baseline":
        baseline: BaselinePythonRanker = request.app.state.baseline_ranker
        return await baseline.rank_from_mysql(payload, request.app.state.session_factory)
    ranker: OptimizedRedisRanker = request.app.state.optimized_ranker
    return await ranker.rank(payload)
