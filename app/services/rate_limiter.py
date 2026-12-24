"""Distributed dual token-bucket rate limiting backed by Redis Lua scripts.

State lives exclusively in Redis (hash ``rl:{team_id}``); no process-local
counters are used. Request and token buckets are consumed atomically: either
both costs are deducted or neither is.
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from redis.asyncio import Redis

from app.core.config import Settings
from app.core.tracing import get_tracer
from app.services.auth import TeamContext

_LUA_DIR = Path(__file__).resolve().parent.parent / "lua"


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit_requests: int
    remaining_requests: int
    limit_tokens: int
    remaining_tokens: int
    retry_after_seconds: float
    scope: str  # "requests" | "tokens" | "both" | "none"

    def headers(self) -> dict[str, str]:
        headers = {
            "X-RateLimit-Limit-Requests": str(self.limit_requests),
            "X-RateLimit-Remaining-Requests": str(max(0, self.remaining_requests)),
            "X-RateLimit-Limit-Tokens": str(self.limit_tokens),
            "X-RateLimit-Remaining-Tokens": str(max(0, self.remaining_tokens)),
        }
        if not self.allowed:
            headers["Retry-After"] = str(max(1, math.ceil(self.retry_after_seconds)))
            headers["X-RateLimit-Reset-Requests"] = str(max(1, math.ceil(self.retry_after_seconds)))
        return headers


class RateLimiter:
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
        self._acquire_script = redis.register_script((_LUA_DIR / "rate_limit_acquire.lua").read_text())
        self._reconcile_script = redis.register_script(
            (_LUA_DIR / "rate_limit_reconcile.lua").read_text()
        )

    @staticmethod
    def _key(team_id: uuid.UUID) -> str:
        return f"rl:{{{team_id}}}"

    def _params(self, team: TeamContext) -> tuple[float, float, float, float, int]:
        window = self._settings.rate_limit_window_seconds
        burst = max(0.1, self._settings.rate_limit_burst_multiplier)
        req_capacity = team.rpm_quota * burst
        req_refill = team.rpm_quota / window
        tok_capacity = team.tpm_quota * burst
        tok_refill = team.tpm_quota / window
        ttl = max(int(2 * window), 120)
        return req_capacity, req_refill, tok_capacity, tok_refill, ttl

    async def acquire(
        self,
        team: TeamContext,
        token_cost: int,
        *,
        now: float | None = None,
    ) -> RateLimitDecision:
        """Atomically consume 1 request and ``token_cost`` tokens, or reject both."""
        now = self._clock() if now is None else now
        req_cap, req_refill, tok_cap, tok_refill, ttl = self._params(team)
        cost = max(0, int(token_cost))

        with get_tracer().start_as_current_span("redis.rate_limit.acquire") as span:
            span.set_attribute("db.system", "redis")
            span.set_attribute("db.operation", "rate_limit_acquire")
            span.set_attribute("gateway.team_id", str(team.id))
            raw = await self._acquire_script(
                keys=[self._key(team.id)],
                args=[
                    repr(now),
                    repr(req_cap),
                    repr(req_refill),
                    "1",
                    repr(tok_cap),
                    repr(tok_refill),
                    str(cost),
                    str(ttl),
                ],
            )

        allowed = str(raw[0]) == "1"
        req_tokens = float(raw[1])
        tok_tokens = float(raw[2])
        req_retry = float(raw[3])
        tok_retry = float(raw[4])

        scope = "none"
        retry_after = 0.0
        if not allowed:
            req_failed = req_retry > 0
            tok_failed = tok_retry > 0
            if req_failed and tok_failed:
                scope = "both"
                retry_after = max(req_retry, tok_retry)
            elif req_failed:
                scope = "requests"
                retry_after = req_retry
            else:
                scope = "tokens"
                retry_after = tok_retry
            retry_after = max(1.0, retry_after)

        return RateLimitDecision(
            allowed=allowed,
            limit_requests=int(math.floor(req_cap)),
            remaining_requests=max(0, int(math.floor(req_tokens))),
            limit_tokens=int(math.floor(tok_cap)),
            remaining_tokens=max(0, int(math.floor(tok_tokens))),
            retry_after_seconds=retry_after,
            scope=scope,
        )

    async def reconcile(
        self,
        team: TeamContext,
        reserved_tokens: int,
        actual_tokens: int,
        *,
        now: float | None = None,
    ) -> None:
        """Refund (or charge) the difference between reserved and actual tokens."""
        delta = int(reserved_tokens) - int(actual_tokens)
        if delta == 0:
            return
        now = self._clock() if now is None else now
        _, _, tok_cap, tok_refill, ttl = self._params(team)
        with get_tracer().start_as_current_span("redis.rate_limit.reconcile") as span:
            span.set_attribute("db.system", "redis")
            span.set_attribute("db.operation", "rate_limit_reconcile")
            span.set_attribute("gateway.team_id", str(team.id))
            await self._reconcile_script(
                keys=[self._key(team.id)],
                args=[repr(now), repr(tok_cap), repr(tok_refill), str(delta), str(ttl)],
            )
