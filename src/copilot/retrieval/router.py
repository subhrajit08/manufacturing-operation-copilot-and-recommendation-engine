"""FastAPI endpoint for hybrid Qdrant + BM25 SOP retrieval."""

from fastapi import APIRouter, Depends, Request

from copilot.auth import verify_api_key
from copilot.retrieval.hybrid import HybridRetriever
from copilot.retrieval.schemas import RetrievalRequest, RetrievalResponse

router = APIRouter(
    prefix="/api/v1",
    tags=["retrieval"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("/retrieval/search", response_model=RetrievalResponse)
async def search_sops(
    payload: RetrievalRequest,
    request: Request,
) -> RetrievalResponse:
    """Search manufacturing SOPs using calibrated hybrid (0.6/0.4), dense, or BM25 mode."""
    retriever: HybridRetriever = request.app.state.hybrid_retriever
    return await retriever.search(payload)
