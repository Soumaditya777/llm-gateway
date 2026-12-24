"""Admin API for teams, API keys, routing policies, usage and provider status."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Response, status

from app.api.deps import get_container, require_admin
from app.container import Container
from app.schemas.admin import (
    AdminProviderResponse,
    ApiKeyCreateRequest,
    ApiKeyIssuedResponse,
    ApiKeyResponse,
    RotatedKeyResponse,
    RoutingPolicyResponse,
    RoutingPolicyUpsertRequest,
    TeamCreatedResponse,
    TeamCreateRequest,
    TeamResponse,
    TeamUpdateRequest,
    UsageSummaryResponse,
)
from app.services.admin import AdminService

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


def _admin(container: Container) -> AdminService:
    return container.admin


@router.post("/teams", status_code=status.HTTP_201_CREATED, response_model=TeamCreatedResponse)
async def create_team(
    payload: TeamCreateRequest, container: Container = Depends(get_container)
) -> TeamCreatedResponse:
    team, key, plaintext = await _admin(container).create_team(payload)
    return TeamCreatedResponse(
        team=TeamResponse.model_validate(team),
        api_key=ApiKeyIssuedResponse(
            id=key.id,
            name=key.name,
            key_prefix=key.key_prefix,
            api_key=plaintext,
            created_at=key.created_at,
        ),
    )


@router.get("/teams", response_model=list[TeamResponse])
async def list_teams(container: Container = Depends(get_container)) -> list[TeamResponse]:
    teams = await _admin(container).list_teams()
    return [TeamResponse.model_validate(team) for team in teams]


@router.get("/teams/{team_id}", response_model=TeamResponse)
async def get_team(
    team_id: uuid.UUID, container: Container = Depends(get_container)
) -> TeamResponse:
    team = await _admin(container).get_team(team_id)
    return TeamResponse.model_validate(team)


@router.patch("/teams/{team_id}", response_model=TeamResponse)
async def update_team(
    team_id: uuid.UUID,
    payload: TeamUpdateRequest,
    container: Container = Depends(get_container),
) -> TeamResponse:
    team = await _admin(container).update_team(team_id, payload)
    return TeamResponse.model_validate(team)


@router.post(
    "/teams/{team_id}/keys",
    status_code=status.HTTP_201_CREATED,
    response_model=ApiKeyIssuedResponse,
)
async def issue_api_key(
    team_id: uuid.UUID,
    payload: ApiKeyCreateRequest,
    container: Container = Depends(get_container),
) -> ApiKeyIssuedResponse:
    key, plaintext = await _admin(container).issue_key(team_id, payload.name)
    return ApiKeyIssuedResponse(
        id=key.id,
        name=key.name,
        key_prefix=key.key_prefix,
        api_key=plaintext,
        created_at=key.created_at,
    )


@router.post("/teams/{team_id}/rotate-key", response_model=RotatedKeyResponse)
async def rotate_api_key(
    team_id: uuid.UUID,
    payload: ApiKeyCreateRequest | None = None,
    container: Container = Depends(get_container),
) -> RotatedKeyResponse:
    name = payload.name if payload is not None else "rotated"
    key, plaintext, revoked = await _admin(container).rotate_key(team_id, name)
    return RotatedKeyResponse(
        team_id=team_id,
        revoked_keys=revoked,
        api_key=ApiKeyIssuedResponse(
            id=key.id,
            name=key.name,
            key_prefix=key.key_prefix,
            api_key=plaintext,
            created_at=key.created_at,
        ),
    )


@router.post(
    "/teams/{team_id}/keys/{key_id}/revoke",
    response_model=ApiKeyResponse,
)
async def revoke_api_key(
    team_id: uuid.UUID,
    key_id: uuid.UUID,
    container: Container = Depends(get_container),
) -> ApiKeyResponse:
    key = await _admin(container).revoke_key(team_id, key_id)
    return ApiKeyResponse.model_validate(key)


@router.get(
    "/teams/{team_id}/routing-policies",
    response_model=list[RoutingPolicyResponse],
)
async def list_routing_policies(
    team_id: uuid.UUID, container: Container = Depends(get_container)
) -> list[RoutingPolicyResponse]:
    policies = await _admin(container).list_routing_policies(team_id)
    return [RoutingPolicyResponse.model_validate(policy) for policy in policies]


@router.put(
    "/teams/{team_id}/routing-policies/{logical_model}",
    response_model=RoutingPolicyResponse,
)
async def upsert_routing_policy(
    team_id: uuid.UUID,
    logical_model: str,
    payload: RoutingPolicyUpsertRequest,
    container: Container = Depends(get_container),
) -> RoutingPolicyResponse:
    policy = await _admin(container).upsert_routing_policy(team_id, logical_model, payload)
    return RoutingPolicyResponse.model_validate(policy)


@router.delete(
    "/teams/{team_id}/routing-policies/{logical_model}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_routing_policy(
    team_id: uuid.UUID,
    logical_model: str,
    container: Container = Depends(get_container),
) -> Response:
    await _admin(container).delete_routing_policy(team_id, logical_model)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/teams/{team_id}/usage", response_model=UsageSummaryResponse)
async def team_usage(
    team_id: uuid.UUID,
    period: str | None = None,
    container: Container = Depends(get_container),
) -> UsageSummaryResponse:
    summary = await _admin(container).team_usage(team_id, period)
    return UsageSummaryResponse.model_validate(summary)


@router.get("/providers", response_model=list[AdminProviderResponse])
async def list_providers(
    container: Container = Depends(get_container),
) -> list[AdminProviderResponse]:
    statuses = await _admin(container).provider_statuses()
    return [AdminProviderResponse.model_validate(item) for item in statuses]
