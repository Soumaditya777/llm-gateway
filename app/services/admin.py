"""Admin operations: teams, API keys, routing policies, usage and provider status."""

from __future__ import annotations

import logging
import re
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, literal_column, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.core.errors import ConflictError, InvalidRequestError, NotFoundError
from app.core.security import generate_api_key
from app.core.tracing import get_tracer
from app.db.models import ApiKey, RoutingPolicy, Team, UsageRecord
from app.providers.registry import ProviderRegistry
from app.schemas.admin import (
    RoutingPolicyUpsertRequest,
    TeamCreateRequest,
    TeamUpdateRequest,
)
from app.services.budget import BudgetService, current_period
from app.services.circuit_breaker import CircuitBreaker
from app.services.health_monitor import HealthMonitor

logger = logging.getLogger(__name__)

_PERIOD_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class AdminService:
    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        budget: BudgetService,
        registry: ProviderRegistry,
        health: HealthMonitor,
        breaker: CircuitBreaker,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings
        self._budget = budget
        self._registry = registry
        self._health = health
        self._breaker = breaker

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    async def _fetch_team(session: AsyncSession, team_id: uuid.UUID) -> Team:
        team = (
            await session.execute(
                select(Team).options(selectinload(Team.api_keys)).where(Team.id == team_id)
            )
        ).scalar_one_or_none()
        if team is None:
            raise NotFoundError(f"Team {team_id} was not found.")
        return team

    @staticmethod
    def _new_key_row(team_id: uuid.UUID, name: str) -> tuple[ApiKey, str]:
        plaintext, prefix, key_hash = generate_api_key()
        row = ApiKey(team_id=team_id, name=name, key_prefix=prefix, key_hash=key_hash)
        return row, plaintext

    # ------------------------------------------------------------------
    # Teams
    # ------------------------------------------------------------------
    async def create_team(self, payload: TeamCreateRequest) -> tuple[Team, ApiKey, str]:
        async with self._session_factory() as session:
            async with session.begin():
                existing = (
                    await session.execute(select(Team.id).where(Team.name == payload.name))
                ).scalar_one_or_none()
                if existing is not None:
                    raise ConflictError(f"A team named '{payload.name}' already exists.")
                team = Team(
                    name=payload.name,
                    monthly_token_budget=payload.monthly_token_budget,
                    rpm_quota=payload.rpm_quota,
                    tpm_quota=payload.tpm_quota,
                    allowed_models=payload.allowed_models,
                    routing_strategy=payload.routing_strategy,
                )
                session.add(team)
                await session.flush()
                key_row, plaintext = self._new_key_row(team.id, payload.key_name)
                session.add(key_row)
                await session.flush()
            team = await self._fetch_team(session, team.id)
            logger.info(
                "admin_team_created",
                extra={
                    "team_id": str(team.id),
                    "monthly_token_budget": team.monthly_token_budget,
                    "rpm_quota": team.rpm_quota,
                    "tpm_quota": team.tpm_quota,
                },
            )
            return team, key_row, plaintext

    async def list_teams(self) -> list[Team]:
        async with self._session_factory() as session:
            return list(
                (
                    await session.execute(
                        select(Team).options(selectinload(Team.api_keys)).order_by(Team.created_at)
                    )
                )
                .scalars()
                .all()
            )

    async def get_team(self, team_id: uuid.UUID) -> Team:
        async with self._session_factory() as session:
            return await self._fetch_team(session, team_id)

    async def update_team(self, team_id: uuid.UUID, payload: TeamUpdateRequest) -> Team:
        changes = payload.model_dump(exclude_unset=True)
        async with self._session_factory() as session:
            async with session.begin():
                team = await self._fetch_team(session, team_id)
                for field, value in changes.items():
                    if field == "allowed_models":
                        team.allowed_models = value
                    elif value is not None:
                        setattr(team, field, value)
            team = await self._fetch_team(session, team_id)
            logger.info(
                "admin_team_updated",
                extra={"team_id": str(team.id), "fields": sorted(changes.keys())},
            )
            return team

    # ------------------------------------------------------------------
    # API keys
    # ------------------------------------------------------------------
    async def issue_key(self, team_id: uuid.UUID, name: str) -> tuple[ApiKey, str]:
        async with self._session_factory() as session:
            async with session.begin():
                await self._fetch_team(session, team_id)
                row, plaintext = self._new_key_row(team_id, name)
                session.add(row)
                await session.flush()
            logger.info(
                "admin_api_key_issued",
                extra={"team_id": str(team_id), "api_key_id": str(row.id)},
            )
            return row, plaintext

    async def rotate_key(self, team_id: uuid.UUID, name: str = "rotated") -> tuple[ApiKey, str, int]:
        now = datetime.now(UTC)
        async with self._session_factory() as session:
            async with session.begin():
                await self._fetch_team(session, team_id)
                result = await session.execute(
                    update(ApiKey)
                    .where(ApiKey.team_id == team_id, ApiKey.status == "active")
                    .values(status="revoked", revoked_at=now)
                )
                revoked = int(getattr(result, "rowcount", 0) or 0)
                row, plaintext = self._new_key_row(team_id, name)
                session.add(row)
                await session.flush()
            logger.info(
                "admin_api_key_rotated",
                extra={
                    "team_id": str(team_id),
                    "new_api_key_id": str(row.id),
                    "revoked_keys": revoked,
                },
            )
            return row, plaintext, revoked

    async def revoke_key(self, team_id: uuid.UUID, key_id: uuid.UUID) -> ApiKey:
        now = datetime.now(UTC)
        async with self._session_factory() as session:
            async with session.begin():
                key = (
                    await session.execute(
                        select(ApiKey).where(ApiKey.id == key_id, ApiKey.team_id == team_id)
                    )
                ).scalar_one_or_none()
                if key is None:
                    raise NotFoundError(f"API key {key_id} was not found for this team.")
                if key.status == "active":
                    key.status = "revoked"
                    key.revoked_at = now
            logger.info(
                "admin_api_key_revoked",
                extra={"team_id": str(team_id), "api_key_id": str(key_id)},
            )
            return key

    # ------------------------------------------------------------------
    # Routing policies
    # ------------------------------------------------------------------
    async def list_routing_policies(self, team_id: uuid.UUID) -> list[RoutingPolicy]:
        async with self._session_factory() as session:
            await self._fetch_team(session, team_id)
            return list(
                (
                    await session.execute(
                        select(RoutingPolicy)
                        .where(RoutingPolicy.team_id == team_id)
                        .order_by(RoutingPolicy.logical_model)
                    )
                )
                .scalars()
                .all()
            )

    async def upsert_routing_policy(
        self, team_id: uuid.UUID, logical_model: str, payload: RoutingPolicyUpsertRequest
    ) -> RoutingPolicy:
        logical_model = logical_model.strip()
        if not logical_model or len(logical_model) > 128:
            raise InvalidRequestError("logical_model must be between 1 and 128 characters.")
        known = self._registry.known_models()
        if logical_model != "*" and logical_model not in known:
            raise InvalidRequestError(f"Unknown logical model '{logical_model}'.")
        unknown_providers = [p for p in payload.provider_order if self._registry.provider(p) is None]
        if unknown_providers:
            raise InvalidRequestError(
                f"Unknown providers in provider_order: {', '.join(unknown_providers)}."
            )
        if len(set(payload.provider_order)) != len(payload.provider_order):
            raise InvalidRequestError("provider_order must not contain duplicates.")

        async with self._session_factory() as session:
            async with session.begin():
                await self._fetch_team(session, team_id)
                policy = (
                    await session.execute(
                        select(RoutingPolicy).where(
                            RoutingPolicy.team_id == team_id,
                            RoutingPolicy.logical_model == logical_model,
                        )
                    )
                ).scalar_one_or_none()
                if policy is None:
                    policy = RoutingPolicy(team_id=team_id, logical_model=logical_model)
                    session.add(policy)
                policy.strategy = payload.strategy
                policy.provider_order = list(payload.provider_order)
                policy.enabled = payload.enabled
                await session.flush()
            await session.refresh(policy)
            logger.info(
                "admin_routing_policy_upserted",
                extra={
                    "team_id": str(team_id),
                    "logical_model": logical_model,
                    "strategy": payload.strategy,
                },
            )
            return policy

    async def delete_routing_policy(self, team_id: uuid.UUID, logical_model: str) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                policy = (
                    await session.execute(
                        select(RoutingPolicy).where(
                            RoutingPolicy.team_id == team_id,
                            RoutingPolicy.logical_model == logical_model,
                        )
                    )
                ).scalar_one_or_none()
                if policy is None:
                    raise NotFoundError(
                        f"No routing policy for model '{logical_model}' on this team."
                    )
                await session.delete(policy)

    # ------------------------------------------------------------------
    # Usage
    # ------------------------------------------------------------------
    async def team_usage(self, team_id: uuid.UUID, period: str | None = None) -> dict[str, Any]:
        period = period or current_period()
        if not _PERIOD_RE.match(period):
            raise InvalidRequestError("period must use YYYY-MM format.", param="period")

        async with self._session_factory() as session:
            team = await self._fetch_team(session, team_id)
            base_filters = (UsageRecord.team_id == team_id, UsageRecord.period == period)

            totals_row = (
                await session.execute(
                    select(
                        func.count(UsageRecord.id),
                        func.coalesce(func.sum(UsageRecord.input_tokens), 0),
                        func.coalesce(func.sum(UsageRecord.output_tokens), 0),
                        func.coalesce(func.sum(UsageRecord.total_tokens), 0),
                    ).where(*base_filters)
                )
            ).one()

            status_rows = (
                await session.execute(
                    select(UsageRecord.status, func.count(UsageRecord.id))
                    .where(*base_filters)
                    .group_by(UsageRecord.status)
                )
            ).all()

            source_rows = (
                await session.execute(
                    select(
                        UsageRecord.usage_source,
                        func.count(UsageRecord.id),
                        func.coalesce(func.sum(UsageRecord.total_tokens), 0),
                    )
                    .where(*base_filters)
                    .group_by(UsageRecord.usage_source)
                )
            ).all()

            model_rows = (
                await session.execute(
                    select(
                        UsageRecord.model,
                        func.count(UsageRecord.id),
                        func.coalesce(func.sum(UsageRecord.input_tokens), 0),
                        func.coalesce(func.sum(UsageRecord.output_tokens), 0),
                        func.coalesce(func.sum(UsageRecord.total_tokens), 0),
                    )
                    .where(*base_filters)
                    .group_by(UsageRecord.model)
                    .order_by(func.coalesce(func.sum(UsageRecord.total_tokens), 0).desc())
                )
            ).all()

            provider_expr = func.coalesce(UsageRecord.provider, literal_column("'none'"))
            provider_rows = (
                await session.execute(
                    select(
                        provider_expr,
                        func.count(UsageRecord.id),
                        func.coalesce(func.sum(UsageRecord.total_tokens), 0),
                    )
                    .where(*base_filters)
                    .group_by(provider_expr)
                    .order_by(func.coalesce(func.sum(UsageRecord.total_tokens), 0).desc())
                )
            ).all()

            recent_rows = (
                await session.execute(
                    select(UsageRecord)
                    .where(*base_filters)
                    .order_by(UsageRecord.created_at.desc())
                    .limit(20)
                )
            ).scalars().all()

        budget_state = await self._budget.get_state(
            team_id=team_id, period=period, budget_limit=team.monthly_token_budget
        )
        status_counts = {str(status): int(count) for status, count in status_rows}
        total_requests = int(totals_row[0] or 0)
        successful = sum(
            count for status, count in status_counts.items() if status in ("success", "ok")
        )
        by_source = {
            str(source): {"requests": int(count), "total_tokens": int(tokens)}
            for source, count, tokens in source_rows
        }
        return {
            "period": period,
            "team_id": team.id,
            "team_name": team.name,
            "budget": {
                "period": period,
                "limit": budget_state.limit,
                "spent": budget_state.spent,
                "reserved": budget_state.reserved,
                "remaining": budget_state.remaining,
                "utilization": budget_state.utilization,
            },
            "usage": {
                "total_requests": total_requests,
                "successful_requests": successful,
                "failed_requests": total_requests - successful,
                "status_counts": status_counts,
                "input_tokens": int(totals_row[1] or 0),
                "output_tokens": int(totals_row[2] or 0),
                "total_tokens": int(totals_row[3] or 0),
                "provider_reported_tokens": by_source.get("provider", {}).get("total_tokens", 0),
                "estimated_tokens": by_source.get("estimated", {}).get("total_tokens", 0),
                "by_usage_source": by_source,
            },
            "by_model": [
                {
                    "model": str(model),
                    "requests": int(count),
                    "input_tokens": int(inp),
                    "output_tokens": int(out),
                    "total_tokens": int(total),
                }
                for model, count, inp, out, total in model_rows
            ],
            "by_provider": [
                {
                    "provider": str(provider),
                    "requests": int(count),
                    "total_tokens": int(tokens),
                }
                for provider, count, tokens in provider_rows
            ],
            "recent_usage": [
                {
                    "request_id": row.request_id,
                    "model": row.model,
                    "provider": row.provider,
                    "provider_model": row.provider_model,
                    "status": row.status,
                    "error_code": row.error_code,
                    "streaming": row.streaming,
                    "finish_reason": row.finish_reason,
                    "input_tokens": row.input_tokens,
                    "output_tokens": row.output_tokens,
                    "total_tokens": row.total_tokens,
                    "usage_source": row.usage_source,
                    "fallback_count": row.fallback_count,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in recent_rows
            ],
        }

    # ------------------------------------------------------------------
    # Provider status
    # ------------------------------------------------------------------
    async def provider_statuses(self) -> list[dict[str, Any]]:
        with get_tracer().start_as_current_span("admin.providers"):
            result: list[dict[str, Any]] = []
            for runtime in self._registry.providers():
                health = self._health.snapshot(runtime.name).to_dict()
                breaker_models: list[str] = []
                for _logical, provider_model, _priority, _enabled in self._registry.provider_models(
                    runtime.name
                ):
                    if provider_model not in breaker_models:
                        breaker_models.append(provider_model)
                breakers = []
                for provider_model in breaker_models:
                    snap = await self._breaker.snapshot(runtime.name, provider_model)
                    breakers.append(
                        {
                            "provider": snap.provider,
                            "model": snap.model,
                            "state": snap.effective_state,
                            "failures": snap.failures,
                            "opened_at": snap.opened_at,
                            "retry_at": snap.retry_at,
                            "half_open_inflight": snap.half_open_inflight,
                        }
                    )
                result.append(
                    {
                        "name": runtime.name,
                        "type": runtime.type,
                        "base_url": runtime.base_url,
                        "api_key_env": runtime.api_key_env,
                        "enabled": runtime.enabled,
                        "priority": runtime.priority,
                        "health": health,
                        "models": [
                            {
                                "logical_model": logical,
                                "provider_model": provider_model,
                                "priority": priority,
                                "enabled": enabled,
                            }
                            for logical, provider_model, priority, enabled in self._registry.provider_models(
                                runtime.name
                            )
                        ],
                        "circuit_breakers": breakers,
                    }
                )
            logger.info("admin_providers_viewed", extra={"providers": len(result)})
            return result
