"""Composition root: builds and owns all long-lived gateway dependencies."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.metrics import metrics
from app.db.models import Team
from app.db.session import create_engine, create_session_factory
from app.providers.base import ProviderAdapter
from app.providers.registry import ProviderRegistry
from app.services.admin import AdminService
from app.services.auth import AuthService
from app.services.budget import BudgetService
from app.services.chat import ChatService
from app.services.circuit_breaker import CircuitBreaker
from app.services.config_sync import CatalogError, load_catalog, sync_catalog
from app.services.health_monitor import HealthMonitor
from app.services.orchestrator import InferenceOrchestrator
from app.services.rate_limiter import RateLimiter
from app.services.routing import RoutingEngine
from app.services.usage_repository import UsageRepository

logger = logging.getLogger(__name__)


class Container:
    def __init__(
        self,
        settings: Settings,
        adapter_overrides: dict[str, ProviderAdapter] | None = None,
    ) -> None:
        self.settings = settings
        self.adapter_overrides = adapter_overrides or {}
        self.engine: AsyncEngine = create_engine(settings)
        self.session_factory: async_sessionmaker[AsyncSession] = create_session_factory(self.engine)
        self.redis: Redis = Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_timeout=settings.redis_socket_timeout_seconds,
            socket_connect_timeout=settings.redis_socket_timeout_seconds,
            health_check_interval=30,
        )
        self.registry = ProviderRegistry()
        self.auth = AuthService(self.session_factory, settings)
        self.rate_limiter = RateLimiter(self.redis, settings)
        self.budget = BudgetService(self.redis)
        self.breaker = CircuitBreaker(self.redis, settings)
        self.health = HealthMonitor(self.registry, settings)
        self.routing = RoutingEngine(self.registry, self.session_factory, self.health)
        self.usage_repository = UsageRepository(self.session_factory, self.redis, settings)
        self.orchestrator = InferenceOrchestrator(
            settings, self.registry, self.breaker, self.health
        )
        self.chat = ChatService(
            settings=settings,
            session_factory=self.session_factory,
            registry=self.registry,
            rate_limiter=self.rate_limiter,
            budget=self.budget,
            routing=self.routing,
            orchestrator=self.orchestrator,
            usage_repository=self.usage_repository,
        )
        self.admin = AdminService(
            session_factory=self.session_factory,
            settings=settings,
            budget=self.budget,
            registry=self.registry,
            health=self.health,
            breaker=self.breaker,
        )
        self._tasks: list[asyncio.Task[None]] = []
        self.started = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def startup(self) -> None:
        if self.started:
            return
        settings = self.settings
        logger.info(
            "gateway_starting",
            extra={
                "environment": settings.environment,
                "version": settings.version,
                "providers_config_path": settings.providers_config_path,
            },
        )

        catalog_path = Path(settings.providers_config_path)
        if settings.sync_provider_config_on_startup:
            if not await asyncio.to_thread(catalog_path.is_file):
                raise CatalogError(f"Provider catalog file not found: {catalog_path}")
            catalog = await asyncio.to_thread(load_catalog, catalog_path)
            await sync_catalog(self.session_factory, catalog)

        await self.registry.load(
            self.session_factory, settings, adapter_overrides=self.adapter_overrides
        )
        if settings.startup_health_check:
            await self.health.check_all()
        try:
            await self._refresh_budget_metrics()
        except Exception:
            logger.warning("initial_budget_metrics_refresh_failed", exc_info=True)

        if settings.background_tasks_enabled:
            self._tasks = [
                asyncio.create_task(self._health_loop(), name="health-monitor"),
                asyncio.create_task(self._sweeper_loop(), name="budget-sweeper"),
                asyncio.create_task(self._budget_metrics_loop(), name="budget-metrics"),
            ]
        self.started = True
        logger.info("gateway_started")

    async def shutdown(self) -> None:
        if not self.started and not self._tasks:
            await self._close_resources()
            return
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        self.started = False
        await self._close_resources()
        logger.info("gateway_stopped")

    async def _close_resources(self) -> None:
        try:
            await self.registry.close()
        except Exception:
            logger.warning("registry_close_failed", exc_info=True)
        try:
            await self.redis.aclose()
        except Exception:
            logger.warning("redis_close_failed", exc_info=True)
        try:
            await self.engine.dispose()
        except Exception:
            logger.warning("engine_dispose_failed", exc_info=True)

    # ------------------------------------------------------------------
    # Background loops
    # ------------------------------------------------------------------
    async def _health_loop(self) -> None:
        interval = max(0.5, self.settings.health_check_interval_seconds)
        while True:
            await asyncio.sleep(interval)
            try:
                await self.health.check_all()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("health_monitor_loop_failed")

    async def _sweeper_loop(self) -> None:
        interval = max(0.5, self.settings.reservation_sweep_interval_seconds)
        while True:
            await asyncio.sleep(interval)
            try:
                teams = await self._load_team_budgets()
                swept = await self.budget.sweep_expired(
                    teams, batch_size=self.settings.reservation_sweep_batch_size
                )
                if swept:
                    updated = await self.usage_repository.mark_expired(swept)
                    logger.info(
                        "budget_sweep_completed",
                        extra={"swept": len(swept), "persisted": updated},
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("budget_sweeper_loop_failed")

    async def _budget_metrics_loop(self) -> None:
        interval = max(1.0, self.settings.budget_metrics_refresh_interval_seconds)
        while True:
            await asyncio.sleep(interval)
            try:
                await self._refresh_budget_metrics()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("budget_metrics_loop_failed")

    async def _load_team_budgets(self) -> list[tuple]:
        async with self.session_factory() as session:
            rows = (
                await session.execute(select(Team.id, Team.monthly_token_budget))
            ).all()
        return [(row[0], int(row[1])) for row in rows]

    async def _refresh_budget_metrics(self) -> None:
        from app.services.budget import current_period

        period = current_period()
        teams = await self._load_team_budgets()
        for team_id, limit in teams:
            state = await self.budget.get_state(team_id=team_id, period=period, budget_limit=limit)
            metrics.set_budget(
                team_id=str(team_id), limit=limit, spent=state.spent, reserved=state.reserved
            )
