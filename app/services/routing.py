"""Health-aware, priority-based, team-policy-aware routing."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.errors import (
    ModelAccessDeniedError,
    ModelNotFoundError,
    ProviderUnavailableError,
)
from app.core.tracing import get_tracer
from app.db.models import RoutingPolicy
from app.providers.registry import ProviderRegistry
from app.services.auth import TeamContext
from app.services.health_monitor import HealthMonitor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouteCandidate:
    provider_name: str
    provider_type: str
    provider_model: str
    logical_model: str
    provider_priority: int
    target_priority: int

    def to_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider_name,
            "provider_type": self.provider_type,
            "provider_model": self.provider_model,
            "provider_priority": self.provider_priority,
            "target_priority": self.target_priority,
        }


@dataclass(frozen=True)
class RoutePlan:
    logical_model: str
    strategy: str
    policy_source: str
    candidates: tuple[RouteCandidate, ...]


class RoutingEngine:
    def __init__(
        self,
        registry: ProviderRegistry,
        session_factory: async_sessionmaker[AsyncSession],
        health_monitor: HealthMonitor,
    ) -> None:
        self._registry = registry
        self._session_factory = session_factory
        self._health = health_monitor

    async def _load_policy(
        self, team_id: uuid.UUID, logical_model: str
    ) -> tuple[str | None, list[str], str]:
        async with self._session_factory() as session:
            policies = (
                await session.execute(
                    select(RoutingPolicy).where(
                        RoutingPolicy.team_id == team_id,
                        RoutingPolicy.enabled.is_(True),
                        RoutingPolicy.logical_model.in_([logical_model, "*"]),
                    )
                )
            ).scalars().all()
        exact = next((p for p in policies if p.logical_model == logical_model), None)
        if exact is not None:
            return exact.strategy, list(exact.provider_order or []), "team_model_policy"
        default = next((p for p in policies if p.logical_model == "*"), None)
        if default is not None:
            return default.strategy, list(default.provider_order or []), "team_default_policy"
        return None, [], "team_settings"

    async def plan(self, team: TeamContext, logical_model: str) -> RoutePlan:
        with get_tracer().start_as_current_span("routing.plan") as span:
            span.set_attribute("gateway.team_id", str(team.id))
            span.set_attribute("gateway.model", logical_model)

            if team.allowed_models is not None and logical_model not in team.allowed_models:
                raise ModelAccessDeniedError(
                    f"Team is not allowed to use model '{logical_model}'."
                )

            targets = self._registry.targets_for_model(logical_model)
            if not targets:
                raise ModelNotFoundError(f"The model '{logical_model}' does not exist.")

            candidates: list[RouteCandidate] = []
            for target in targets:
                runtime = self._registry.provider(target.provider_name)
                if (
                    not target.enabled
                    or runtime is None
                    or not runtime.enabled
                    or runtime.adapter is None
                ):
                    continue
                candidates.append(
                    RouteCandidate(
                        provider_name=runtime.name,
                        provider_type=runtime.type,
                        provider_model=target.provider_model,
                        logical_model=logical_model,
                        provider_priority=runtime.priority,
                        target_priority=target.priority,
                    )
                )
            if not candidates:
                raise ProviderUnavailableError(
                    "No enabled provider is currently configured for this model.",
                    code="no_available_provider",
                )

            # Priority baseline: provider priority, then target priority.
            candidates.sort(
                key=lambda c: (c.provider_priority, c.target_priority, c.provider_name, c.provider_model)
            )

            policy_strategy, provider_order, policy_source = await self._load_policy(
                team.id, logical_model
            )
            strategy = policy_strategy or team.routing_strategy

            if provider_order:
                rank: dict[str, int] = {}
                for index, provider_name in enumerate(provider_order):
                    rank.setdefault(provider_name, index)
                fallback_rank = len(provider_order)
                candidates.sort(key=lambda c: rank.get(c.provider_name, fallback_rank))

            if strategy == "health_aware":
                candidates.sort(key=lambda c: self._health.health_rank(c.provider_name))

            plan = RoutePlan(
                logical_model=logical_model,
                strategy=strategy,
                policy_source=policy_source,
                candidates=tuple(candidates),
            )
            span.set_attribute("gateway.routing.strategy", strategy)
            span.set_attribute("gateway.routing.policy_source", policy_source)
            span.set_attribute("gateway.routing.candidate_count", len(candidates))
            span.add_event(
                "routing.selected",
                {
                    "model": logical_model,
                    "strategy": strategy,
                    "candidates": ",".join(
                        f"{c.provider_name}/{c.provider_model}" for c in candidates
                    ),
                },
            )
        logger.info(
            "routing_plan_selected",
            extra={
                "model": logical_model,
                "strategy": strategy,
                "policy_source": policy_source,
                "candidates": [c.to_dict() for c in candidates],
            },
        )
        return plan
