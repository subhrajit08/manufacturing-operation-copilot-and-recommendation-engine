"""FastAPI endpoint for grounded streaming Gemini RAG copilot."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from copilot.agent.copilot import CopilotAgent
from copilot.agent.schemas import CopilotQueryRequest, CopilotResponse
from copilot.auth import verify_api_key

router = APIRouter(
    prefix="/api/v1",
    tags=["copilot"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("/copilot/query", response_model=CopilotResponse)
async def query_copilot(
    payload: CopilotQueryRequest,
    request: Request,
) -> StreamingResponse | CopilotResponse:
    """Query the grounded Manufacturing Operations Copilot (SSE stream or JSON)."""
    agent: CopilotAgent = request.app.state.copilot_agent
    if payload.stream:
        return StreamingResponse(
            agent.stream_sse(payload),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
    return await agent.answer(payload)
