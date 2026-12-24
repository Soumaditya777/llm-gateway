"""Active and passive provider health monitoring."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from app.core.config import Settings
from app.core.metrics import metrics
from app.providers.base import ProviderError
from app.providers.registry import ProviderRegistry, ProviderRuntime

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProviderHealthSnapshot:
    provider: str
    provider_type: str
    enabled: bool
    healthy: bool | None
    status: str  # "healthy" | "unhealthy" | "unknown"
    last_checked_at: datetime | None
    latency_ms: float | None
    error: str | None
    consecutive_failures: int

    def to_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "type": self.provider_type,
            "enabled": self.enabled,
            "healthy": self.healthy,
            "status": self.status,
            "last_checked_at": self.last_checked_at.isoformat() if self.last_checked_at else None,
            "latency_ms": round(self.latency_ms, 2) if self.latency_ms is not None else None,
            "error": self.error,
            "consecutive_failures": self.consecutive_failures,
        }


class HealthMonitor:
    def __init__(self, registry: ProviderRegistry, settings: Settings) -> None:
        self._registry = registry
        self._settings = settings
        self._health: dict[str, ProviderHealthSnapshot] = {}

    def _base_snapshot(self, runtime: ProviderRuntime) -> ProviderHealthSnapshot:
        existing = self._health.get(runtime.name)
        if existing is not None:
            return ProviderHealthSnapshot(
                provider=runtime.name,
                provider_type=runtime.type,
                enabled=runtime.enabled,
                healthy=existing.healthy,
                status=existing.status,
                last_checked_at=existing.last_checked_at,
                latency_ms=existing.latency_ms,
                error=existing.error,
                consecutive_failures=existing.consecutive_failures,
            )
        return ProviderHealthSnapshot(
            provider=runtime.name,
            provider_type=runtime.type,
            enabled=runtime.enabled,
            healthy=None,
            status="unknown",
            last_checked_at=None,
            latency_ms=None,
            error=None,
            consecutive_failures=0,
        )

    async def check_all(self) -> dict[str, ProviderHealthSnapshot]:
        runtimes = [p for p in self._registry.providers() if p.enabled and p.adapter is not None]
        if runtimes:
            await asyncio.gather(*(self._check_one(runtime) for runtime in runtimes))
        # Disabled providers are not probed; expose them as unknown.
        for runtime in self._registry.providers():
            if runtime.name not in self._health:
                self._health[runtime.name] = self._base_snapshot(runtime)
        return dict(self._health)

    async def _check_one(self, runtime: ProviderRuntime) -> None:
        assert runtime.adapter is not None
        started = time.perf_counter()
        healthy = False
        error: str | None = None
        try:
            async with asyncio.timeout(self._settings.health_check_timeout_seconds):
                healthy = bool(await runtime.adapter.health_check())
        except ProviderError as exc:
            error = exc.reason
        except TimeoutError:
            error = "health_check_timeout"
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # never let a probe crash the monitor
            error = type(exc).__name__
        latency_ms = (time.perf_counter() - started) * 1000.0
        previous = self._health.get(runtime.name)
        consecutive = 0 if healthy else ((previous.consecutive_failures if previous else 0) + 1)
        snapshot = ProviderHealthSnapshot(
            provider=runtime.name,
            provider_type=runtime.type,
            enabled=runtime.enabled,
            healthy=healthy,
            status="healthy" if healthy else "unhealthy",
            last_checked_at=datetime.now(UTC),
            latency_ms=latency_ms,
            error=error,
            consecutive_failures=consecutive,
        )
        self._health[runtime.name] = snapshot
        metrics.provider_health.labels(provider=runtime.name).set(1.0 if healthy else 0.0)
        logger.info(
            "provider_health_checked",
            extra={
                "provider": runtime.name,
                "provider_type": runtime.type,
                "healthy": healthy,
                "latency_ms": round(latency_ms, 2),
                "error": error,
            },
        )

    def report_success(self, provider: str) -> None:
        runtime = self._registry.provider(provider)
        if runtime is None:
            return
        base = self._base_snapshot(runtime)
        self._health[provider] = ProviderHealthSnapshot(
            provider=provider,
            provider_type=base.provider_type,
            enabled=base.enabled,
            healthy=True,
            status="healthy",
            last_checked_at=datetime.now(UTC),
            latency_ms=None,
            error=None,
            consecutive_failures=0,
        )
        metrics.provider_health.labels(provider=provider).set(1.0)

    def report_failure(self, provider: str, reason: str) -> None:
        runtime = self._registry.provider(provider)
        if runtime is None:
            return
        base = self._base_snapshot(runtime)
        self._health[provider] = ProviderHealthSnapshot(
            provider=provider,
            provider_type=base.provider_type,
            enabled=base.enabled,
            healthy=False,
            status="unhealthy",
            last_checked_at=datetime.now(UTC),
            latency_ms=None,
            error=reason,
            consecutive_failures=base.consecutive_failures + 1,
        )
        metrics.provider_health.labels(provider=provider).set(0.0)

    def snapshot(self, provider: str) -> ProviderHealthSnapshot:
        runtime = self._registry.provider(provider)
        if runtime is None:
            return ProviderHealthSnapshot(
                provider=provider,
                provider_type="unknown",
                enabled=False,
                healthy=None,
                status="unknown",
                last_checked_at=None,
                latency_ms=None,
                error=None,
                consecutive_failures=0,
            )
        return self._health.get(provider, self._base_snapshot(runtime))

    def snapshots(self) -> list[ProviderHealthSnapshot]:
        return [self.snapshot(runtime.name) for runtime in self._registry.providers()]

    def health_rank(self, provider: str) -> int:
        snap = self.snapshot(provider)
        if snap.healthy is True:
            return 0
        if snap.healthy is None:
            return 1
        return 2
