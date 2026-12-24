"""OpenAI-compatible chat completions endpoint (JSON + SSE streaming)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.deps import get_container, get_team_context
from app.container import Container
from app.schemas.openai import ChatCompletionRequest, ChatCompletionResponse
from app.services.auth import TeamContext

router = APIRouter(tags=["chat"])


@router.post(
    "/v1/chat/completions",
    summary="Create a chat completion",
    response_model=ChatCompletionResponse,
    responses={
        200: {
            "description": "JSON completion, or text/event-stream when stream=true.",
        },
    },
)
async def create_chat_completion(
    payload: ChatCompletionRequest,
    team: TeamContext = Depends(get_team_context),
    container: Container = Depends(get_container),
):  # type: ignore[no-untyped-def]
    if payload.stream:
        generator, headers = await container.chat.stream(team, payload)
        return StreamingResponse(
            generator,
            media_type="text/event-stream",
            headers=headers,
        )
    response, headers = await container.chat.complete(team, payload)
    return JSONResponse(content=response.model_dump(), headers=headers)
