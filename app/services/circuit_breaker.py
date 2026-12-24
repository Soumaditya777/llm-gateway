"""Distributed circuit breaker (CLOSED / OPEN / HALF_OPEN) stored in Redis."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from redis.asyncio import Redis

from app.core.config import Settings
from app.core.metrics import metrics
from app.core.tracing import get_tracer

logger = logging.getLogger(__name__)

_STATE_KEY_TTL_SECONDS = 7 * 24 * 3600


@dataclass(frozen=True)
class CircuitPermit:
    provider: str
    model: str
    state: str
    allowed: bool
    retry_after_seconds: float = 0.0


@dataclass(frozen=True)
class CircuitSnapshot:
    provider: str
    model: str
    state: str
    effective_state: str
    failures: int
    opened_at: float | None
    retry_at: float | None
    half_open_inflight: int


class CircuitBreaker:
    """Per-(provider, model) breaker. All transitions are atomic Redis scripts."""

    def __init__(
        self,
        redis: Redis,
        settings: Settings,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._redis = redis
        self._settings = settings
        self._clock = clock
        self._before_script = redis.register_script(
            (self._lua_dir() / "circuit_before.lua").read_text()
        )
        self._success_script = redis.register_script(
            (self._lua_dir() / "circuit_success.lua").read_text()
        )
        self._failure_script = redis.register_script(
            (self._lua_dir() / "circuit_failure.lua").read_text()
        )
        self._neutral_script = redis.register_script(
            (self._lua_dir() / "circuit_neutral.lua").read_text()
        )

    @staticmethod
    def _lua_dir():
        from pathlib import Path

        return Path(__file__).resolve().parent.parent / "lua"

    @staticmethod
    def key(provider: str, model: str) -> str:
        return f"cb:{provider}:{model}"

    async def before_attempt(
        self, provider: str, model: str, *, now: float | None = None
    ) -> CircuitPermit:
        now = self._clock() if now is None else now
        with get_tracer().start_as_current_span("circuit_breaker.before_attempt") as span:
            span.set_attribute("gateway.provider", provider)
            span.set_attribute("gateway.provider_model", model)
            raw = await self._before_script(
                keys=[self.key(provider, model)],
                args=[
                    repr(now),
                    str(self._settings.circuit_failure_threshold),
                    repr(self._settings.circuit_recovery_timeout_seconds),
                    str(self._settings.circuit_half_open_max_calls),
                    str(_STATE_KEY_TTL_SECONDS),
                ],
            )
        state = str(raw[0])
        decision = str(raw[1])
        retry_after = float(raw[2])
        allowed = decision == "allowed"
        metrics.set_circuit_state(provider=provider, model=model, state=state)
        span.set_attribute("gateway.circuit.state", state)
        span.set_attribute("gateway.circuit.allowed", allowed)
        return CircuitPermit(
            provider=provider,
            model=model,
            state=state,
            allowed=allowed,
            retry_after_seconds=retry_after,
        )

    async def record_success(
        self, provider: str, model: str, *, now: float | None = None
    ) -> str:
        now = self._clock() if now is None else now
        raw = await self._success_script(
            keys=[self.key(provider, model)], args=[repr(now), str(_STATE_KEY_TTL_SECONDS)]
        )
        state = str(raw)
        metrics.set_circuit_state(provider=provider, model=model, state=state)
        if state == "closed":
            logger.debug(
                "circuit_breaker_closed", extra={"provider": provider, "provider_model": model}
            )
        return state

    async def record_failure(
        self, provider: str, model: str, *, now: float | None = None
    ) -> str:
        now = self._clock() if now is None else now
        with get_tracer().start_as_current_span("circuit_breaker.record_failure") as span:
            span.set_attribute("gateway.provider", provider)
            span.set_attribute("gateway.provider_model", model)
            raw = await self._failure_script(
                keys=[self.key(provider, model)],
                args=[
                    repr(now),
                    str(self._settings.circuit_failure_threshold),
                    repr(self._settings.circuit_recovery_timeout_seconds),
                    str(_STATE_KEY_TTL_SECONDS),
                ],
            )
        state = str(raw[0])
        newly_opened = str(raw[1]) == "1"
        metrics.set_circuit_state(provider=provider, model=model, state=state)
        span.set_attribute("gateway.circuit.state", state)
        span.set_attribute("gateway.circuit.newly_opened", newly_opened)
        if newly_opened:
            logger.warning(
                "circuit_breaker_opened",
                extra={
                    "provider": provider,
                    "provider_model": model,
                    "recovery_timeout_seconds": self._settings.circuit_recovery_timeout_seconds,
                },
            )
        return state

    async def record_neutral(self, provider: str, model: str, *, now: float | None = None) -> str:
        raw = await self._neutral_script(
            keys=[self.key(provider, model)], args=[str(_STATE_KEY_TTL_SECONDS)]
        )
        state = str(raw)
        metrics.set_circuit_state(provider=provider, model=model, state=state)
        return state

    async def snapshot(
        self, provider: str, model: str, *, now: float | None = None
    ) -> CircuitSnapshot:
        now = self._clock() if now is None else now
        fields = ["state", "failures", "opened_at", "retry_at", "half_open_inflight"]
        data: list[Any] = await cast(Any, self._redis.hmget(self.key(provider, model), fields))
        state = data[0] or "closed"
        failures = int(float(data[1])) if data[1] is not None else 0
        opened_at = float(data[2]) if data[2] is not None and float(data[2]) > 0 else None
        retry_at = float(data[3]) if data[3] is not None and float(data[3]) > 0 else None
        inflight = int(float(data[4])) if data[4] is not None else 0
        effective = state
        if state == "open" and retry_at is not None and now >= retry_at:
            effective = "half_open"
        return CircuitSnapshot(
            provider=provider,
            model=model,
            state=state,
            effective_state=effective,
            failures=failures,
            opened_at=opened_at,
            retry_at=retry_at,
            half_open_inflight=inflight,
        )
