"""Monthly team token budgets with atomic Redis reservations.

Lifecycle:
  reserve -> (reconcile | release | expiry sweep)
All transient state lives in team-scoped Redis keys sharing a ``{team_id}``
hash tag. PostgreSQL stores the durable audit trail via ``UsageRepository``.
"""

from __future__ import annotations

import logging
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from redis.asyncio import Redis

from app.core.metrics import metrics
from app.core.tracing import get_tracer

logger = logging.getLogger(__name__)

_LUA_DIR = Path(__file__).resolve().parent.parent / "lua"
BUDGET_KEY_TTL_SECONDS = 40 * 24 * 3600


def period_for_epoch(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=UTC).strftime("%Y-%m")


def current_period() -> str:
    return datetime.now(UTC).strftime("%Y-%m")


@dataclass(frozen=True)
class BudgetState:
    period: str
    limit: int
    spent: int
    reserved: int
    remaining: int
    utilization: float


@dataclass(frozen=True)
class ReservationOutcome:
    reservation_id: str
    period: str
    allowed: bool
    spent: int
    reserved: int
    remaining: int
    required: int
    status: str


@dataclass(frozen=True)
class SettlementOutcome:
    applied: bool
    status: str
    spent: int
    reserved: int
    actual_tokens: int


@dataclass(frozen=True)
class SweptReservation:
    team_id: uuid.UUID
    reservation_id: str
    period: str


class BudgetService:
    def __init__(
        self,
        redis: Redis,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._redis = redis
        self._clock = clock
        self._reserve_script = redis.register_script((_LUA_DIR / "budget_reserve.lua").read_text())
        self._reconcile_script = redis.register_script(
            (_LUA_DIR / "budget_reconcile.lua").read_text()
        )
        self._release_script = redis.register_script((_LUA_DIR / "budget_release.lua").read_text())

    # -- key helpers (all keys for a team share the {team_id} hash tag) ----
    @staticmethod
    def budget_key(team_id: uuid.UUID | str, period: str) -> str:
        return f"budget:{{{team_id}}}:{period}"

    @staticmethod
    def reservation_key(team_id: uuid.UUID | str, reservation_id: str) -> str:
        return f"budget:{{{team_id}}}:resv:{reservation_id}"

    @staticmethod
    def expirations_key(team_id: uuid.UUID | str) -> str:
        return f"budget:{{{team_id}}}:expirations"

    async def reserve(
        self,
        *,
        team_id: uuid.UUID | str,
        period: str,
        reservation_id: str,
        amount: int,
        budget_limit: int,
        ttl_seconds: float,
        now: float | None = None,
    ) -> ReservationOutcome:
        if amount < 0:
            raise ValueError("reservation amount must be non-negative")
        now = self._clock() if now is None else now
        expires_at = now + ttl_seconds
        keys = [
            self.budget_key(team_id, period),
            self.reservation_key(team_id, reservation_id),
            self.expirations_key(team_id),
        ]
        args = [
            reservation_id,
            str(int(amount)),
            str(int(budget_limit)),
            repr(now),
            repr(expires_at),
            str(team_id),
            period,
            str(BUDGET_KEY_TTL_SECONDS),
            str(int(math.ceil(ttl_seconds)) + 3600),
        ]
        with get_tracer().start_as_current_span("budget.reserve") as span:
            span.set_attribute("gateway.team_id", str(team_id))
            span.set_attribute("gateway.budget.period", period)
            span.set_attribute("gateway.budget.required", int(amount))
            raw = await self._reserve_script(keys=keys, args=args)

        allowed = str(raw[0]) == "1"
        spent = int(float(raw[1]))
        reserved = int(float(raw[2]))
        available = int(math.floor(float(raw[3])))
        status = str(raw[4])
        metrics.set_budget(team_id=str(team_id), limit=int(budget_limit), spent=spent, reserved=reserved)
        span.set_attribute("gateway.budget.allowed", allowed)
        return ReservationOutcome(
            reservation_id=reservation_id,
            period=period,
            allowed=allowed,
            spent=spent,
            reserved=reserved,
            remaining=max(0, available),
            required=int(amount),
            status=status,
        )

    async def reconcile(
        self,
        *,
        team_id: uuid.UUID | str,
        period: str,
        reservation_id: str,
        actual_tokens: int,
        budget_limit: int,
        now: float | None = None,
    ) -> SettlementOutcome:
        """Idempotently settle a reservation with actual (or estimated) usage."""
        now = self._clock() if now is None else now
        actual = max(0, int(actual_tokens))
        keys = [
            self.reservation_key(team_id, reservation_id),
            self.budget_key(team_id, period),
            self.expirations_key(team_id),
        ]
        with get_tracer().start_as_current_span("budget.reconcile") as span:
            span.set_attribute("gateway.team_id", str(team_id))
            span.set_attribute("gateway.budget.actual", actual)
            raw = await self._reconcile_script(
                keys=keys, args=[str(actual), repr(now), reservation_id]
            )

        applied = str(raw[0]) == "1"
        status = str(raw[1])
        spent = int(float(raw[2]))
        reserved = int(float(raw[3]))
        settled_actual = int(float(raw[4]))
        if status != "missing":
            metrics.set_budget(
                team_id=str(team_id), limit=int(budget_limit), spent=spent, reserved=reserved
            )
        else:
            logger.error(
                "budget_reservation_missing",
                extra={"team_id": str(team_id), "reservation_id": reservation_id},
            )
        return SettlementOutcome(
            applied=applied,
            status=status,
            spent=spent,
            reserved=reserved,
            actual_tokens=settled_actual,
        )

    async def release(
        self,
        *,
        team_id: uuid.UUID | str,
        period: str,
        reservation_id: str,
        budget_limit: int,
        now: float | None = None,
    ) -> SettlementOutcome:
        """Idempotently release a pending reservation without charging tokens."""
        now = self._clock() if now is None else now
        keys = [
            self.reservation_key(team_id, reservation_id),
            self.budget_key(team_id, period),
            self.expirations_key(team_id),
        ]
        with get_tracer().start_as_current_span("budget.release") as span:
            span.set_attribute("gateway.team_id", str(team_id))
            raw = await self._release_script(keys=keys, args=[repr(now), reservation_id])

        applied = str(raw[0]) == "1"
        status = str(raw[1])
        spent = int(float(raw[2]))
        reserved = int(float(raw[3]))
        actual = int(float(raw[4]))
        if status != "missing":
            metrics.set_budget(
                team_id=str(team_id), limit=int(budget_limit), spent=spent, reserved=reserved
            )
        return SettlementOutcome(
            applied=applied, status=status, spent=spent, reserved=reserved, actual_tokens=actual
        )

    async def get_state(self, *, team_id: uuid.UUID | str, period: str, budget_limit: int) -> BudgetState:
        raw: list[Any] = await cast(
            Any, self._redis.hmget(self.budget_key(team_id, period), ["spent", "reserved"])
        )
        spent = int(float(raw[0])) if raw[0] is not None else 0
        reserved = int(float(raw[1])) if raw[1] is not None else 0
        remaining = int(budget_limit) - spent - reserved
        if budget_limit > 0:
            utilization = round(spent / budget_limit, 6)
        else:
            utilization = 1.0 if spent > 0 else 0.0
        return BudgetState(
            period=period,
            limit=int(budget_limit),
            spent=spent,
            reserved=reserved,
            remaining=remaining,
            utilization=utilization,
        )

    async def sweep_expired(
        self,
        teams: list[tuple[uuid.UUID, int]],
        *,
        now: float | None = None,
        batch_size: int = 100,
    ) -> list[SweptReservation]:
        """Release reservations whose expiry passed (crashed/abandoned requests).

        Safe to run concurrently from every gateway replica: release is a Lua
        script that only transitions pending -> released.
        """
        now = self._clock() if now is None else now
        swept: list[SweptReservation] = []
        for team_id, budget_limit in teams:
            exp_key = self.expirations_key(team_id)
            try:
                for _ in range(1000):
                    ids = await self._redis.zrangebyscore(exp_key, "-inf", now, start=0, num=batch_size)
                    if not ids:
                        break
                    progressed = False
                    for raw_id in ids:
                        resv_id = raw_id.decode() if isinstance(raw_id, bytes) else str(raw_id)
                        resv_key = self.reservation_key(team_id, resv_id)
                        status, period, expires_at = await cast(
                            Any, self._redis.hmget(resv_key, ["status", "period", "expires_at"])
                        )
                        if status is None or status != "pending":
                            await self._redis.zrem(exp_key, resv_id)
                            progressed = True
                            continue
                        if expires_at is None or float(expires_at) > now:
                            continue
                        outcome = await self.release(
                            team_id=team_id,
                            period=period,
                            reservation_id=resv_id,
                            budget_limit=budget_limit,
                            now=now,
                        )
                        progressed = True
                        if outcome.applied:
                            swept.append(
                                SweptReservation(team_id=team_id, reservation_id=resv_id, period=period)
                            )
                            logger.warning(
                                "budget_reservation_expired",
                                extra={
                                    "team_id": str(team_id),
                                    "reservation_id": resv_id,
                                    "period": period,
                                },
                            )
                    if not progressed:
                        break
            except Exception:  # keep sweeping other teams
                logger.exception("budget_sweep_team_failed", extra={"team_id": str(team_id)})
        return swept
