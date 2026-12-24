"""Admin API schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RoutingStrategy = Literal["priority", "health_aware"]


class TeamCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    monthly_token_budget: int = Field(ge=0)
    rpm_quota: int = Field(gt=0)
    tpm_quota: int = Field(gt=0)
    allowed_models: list[str] | None = None
    routing_strategy: RoutingStrategy = "priority"
    key_name: str = Field(default="default", min_length=1, max_length=100)


class TeamUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=120)
    status: Literal["active", "suspended"] | None = None
    monthly_token_budget: int | None = Field(default=None, ge=0)
    rpm_quota: int | None = Field(default=None, gt=0)
    tpm_quota: int | None = Field(default=None, gt=0)
    allowed_models: list[str] | None = None
    routing_strategy: RoutingStrategy | None = None


class ApiKeyCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="default", min_length=1, max_length=100)


class ApiKeyResponse(BaseModel):
    id: uuid.UUID
    name: str
    key_prefix: str
    status: str
    created_at: datetime
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)


class ApiKeyIssuedResponse(BaseModel):
    id: uuid.UUID
    name: str
    key_prefix: str
    api_key: str
    created_at: datetime


class TeamResponse(BaseModel):
    id: uuid.UUID
    name: str
    status: str
    monthly_token_budget: int
    rpm_quota: int
    tpm_quota: int
    allowed_models: list[str] | None
    routing_strategy: str
    created_at: datetime
    updated_at: datetime
    api_keys: list[ApiKeyResponse] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class TeamCreatedResponse(BaseModel):
    team: TeamResponse
    api_key: ApiKeyIssuedResponse


class RotatedKeyResponse(BaseModel):
    team_id: uuid.UUID
    revoked_keys: int
    api_key: ApiKeyIssuedResponse


class RoutingPolicyUpsertRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: RoutingStrategy = "priority"
    provider_order: list[str] = Field(default_factory=list)
    enabled: bool = True


class RoutingPolicyResponse(BaseModel):
    id: uuid.UUID
    team_id: uuid.UUID
    logical_model: str
    strategy: str
    provider_order: list[str]
    enabled: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ---------------------------------------------------------------------------
# Usage / diagnostics responses
# ---------------------------------------------------------------------------
class BudgetStatusResponse(BaseModel):
    period: str
    limit: int
    spent: int
    reserved: int
    remaining: int
    utilization: float


class UsageSummaryResponse(BaseModel):
    period: str
    team_id: uuid.UUID
    team_name: str
    budget: BudgetStatusResponse
    usage: dict[str, object]
    by_model: list[dict[str, object]]
    by_provider: list[dict[str, object]]
    recent_usage: list[dict[str, object]]


class CircuitBreakerStatus(BaseModel):
    provider: str
    model: str
    state: str
    failures: int
    opened_at: float | None
    retry_at: float | None
    half_open_inflight: int


class ProviderHealthResponse(BaseModel):
    provider: str
    type: str
    enabled: bool
    healthy: bool | None
    status: str
    last_checked_at: datetime | None
    latency_ms: float | None
    error: str | None
    consecutive_failures: int


class ProviderStatusResponse(ProviderHealthResponse):
    circuit_breakers: list[CircuitBreakerStatus]


class AdminProviderResponse(BaseModel):
    name: str
    type: str
    base_url: str
    api_key_env: str | None
    enabled: bool
    priority: int
    health: ProviderHealthResponse
    models: list[dict[str, object]]
    circuit_breakers: list[CircuitBreakerStatus]
