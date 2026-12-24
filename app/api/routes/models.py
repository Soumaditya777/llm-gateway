"""OpenAI-compatible model listing for the authenticated team."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_container, get_team_context
from app.container import Container
from app.schemas.openai import ModelListResponse, ModelObject
from app.services.auth import TeamContext

router = APIRouter(tags=["models"])


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models(
    team: TeamContext = Depends(get_team_context),
    container: Container = Depends(get_container),
) -> ModelListResponse:
    logical = container.registry.logical_models(team.allowed_models)
    return ModelListResponse(
        data=[ModelObject(id=name, created=0, owned_by="llm-gateway") for name in logical]
    )
