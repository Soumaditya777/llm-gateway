"""Durable PostgreSQL persistence for reservations and usage records."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, cast

from redis.asyncio import Redis
from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.models import BudgetReservation, UsageRecord
from app.services.budget import SweptReservation

logger = logging.getLogger(__name__)

DEAD_LETTER_KEY = "usage:deadletter"


@dataclass
class UsageSettlement:
    request_id: str
    team_id: uuid.UUID
    api_key_id: uuid.UUID | None
    period: str
    model: str
    provider: str | None
    provider_model: str | None
    status: str
    error_code: str | None
    error_message: str | None
    streaming: bool
    finish_reason: str | None
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_input_tokens: int
    reserved_tokens: int
    usage_source: str
    fallback_count: int
    fallback_trail: list[dict[str, Any]] = field(default_factory=list)
    attempts: int = 0
    latency_ms: float = 0.0
    created_at: datetime | None = None
    completed_at: datetime | None = None


class UsageRepository:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        redis: Redis,
        settings: Settings,
    ) -> None:
        self._session_factory = session_factory
        self._redis = redis
        self._settings = settings

    async def _backoff(self, attempt: int) -> None:
        delay = self._settings.usage_write_backoff_seconds * (2**attempt)
        if delay > 0:
            await asyncio.sleep(delay)

    async def create_reservation(
        self,
        *,
        reservation_id: str,
        team_id: uuid.UUID,
        request_id: str,
        period: str,
        reserved_tokens: int,
        created_at: datetime,
        expires_at: datetime,
    ) -> bool:
        """Persist the pending reservation row (idempotent, retried on failure)."""
        attempts = self._settings.usage_write_retries
        for attempt in range(attempts):
            try:
                async with self._session_factory() as session:
                    async with session.begin():
                        await session.execute(
                            pg_insert(BudgetReservation)
                            .values(
                                id=uuid.UUID(reservation_id),
                                team_id=team_id,
                                request_id=request_id,
                                period=period,
                                reserved_tokens=reserved_tokens,
                                actual_tokens=0,
                                status="pending",
                                created_at=created_at,
                                expires_at=expires_at,
                            )
                            .on_conflict_do_nothing(index_elements=["id"])
                        )
                return True
            except Exception:
                logger.warning(
                    "reservation_persist_failed",
                    extra={"attempt": attempt + 1, "max_attempts": attempts},
                    exc_info=True,
                )
                if attempt + 1 < attempts:
                    await self._backoff(attempt)
        return False

    async def settle(
        self,
        *,
        reservation_id: str,
        reservation_status: str,
        data: UsageSettlement,
    ) -> bool:
        """Atomically update the reservation and insert the usage record.

        Idempotent: the unique request_id makes duplicate inserts no-ops and the
        reservation update only transitions ``pending -> terminal`` status.
        On persistent DB failure the payload is pushed to a Redis dead-letter
        list for replay instead of being silently dropped.
        """
        attempts = self._settings.usage_write_retries
        created_at = data.created_at or datetime.now(UTC)
        for attempt in range(attempts):
            try:
                async with self._session_factory() as session:
                    async with session.begin():
                        await session.execute(
                            pg_insert(UsageRecord)
                            .values(
                                request_id=data.request_id,
                                team_id=data.team_id,
                                api_key_id=data.api_key_id,
                                period=data.period,
                                model=data.model,
                                provider=data.provider,
                                provider_model=data.provider_model,
                                status=data.status,
                                error_code=data.error_code,
                                error_message=data.error_message,
                                streaming=data.streaming,
                                finish_reason=data.finish_reason,
                                input_tokens=data.input_tokens,
                                output_tokens=data.output_tokens,
                                total_tokens=data.total_tokens,
                                estimated_input_tokens=data.estimated_input_tokens,
                                reserved_tokens=data.reserved_tokens,
                                usage_source=data.usage_source,
                                fallback_count=data.fallback_count,
                                fallback_trail=data.fallback_trail,
                                attempts=data.attempts,
                                latency_ms=data.latency_ms,
                                created_at=created_at,
                                completed_at=data.completed_at,
                            )
                            .on_conflict_do_nothing(index_elements=["request_id"])
                        )
                        await session.execute(
                            update(BudgetReservation)
                            .where(
                                BudgetReservation.id == uuid.UUID(reservation_id),
                                BudgetReservation.status == "pending",
                            )
                            .values(
                                status=reservation_status,
                                actual_tokens=data.total_tokens if reservation_status == "reconciled" else 0,
                                settled_at=data.completed_at,
                            )
                        )
                return True
            except Exception:
                logger.warning(
                    "usage_settlement_persist_failed",
                    extra={
                        "attempt": attempt + 1,
                        "max_attempts": attempts,
                        "request_id": data.request_id,
                    },
                    exc_info=True,
                )
                if attempt + 1 < attempts:
                    await self._backoff(attempt)

        await self._dead_letter(reservation_id, reservation_status, data)
        return False

    async def _dead_letter(
        self, reservation_id: str, reservation_status: str, data: UsageSettlement
    ) -> None:
        payload = {
            "reservation_id": reservation_id,
            "reservation_status": reservation_status,
            "data": _to_jsonable(asdict(data)),
        }
        try:
            await cast(
                Any, self._redis.lpush(DEAD_LETTER_KEY, json.dumps(payload, default=str))
            )
        except Exception:
            # Last resort: structured error log with the full payload (no secrets/prompts).
            logger.critical(
                "usage_settlement_dead_letter_failed",
                extra={"payload": payload},
                exc_info=True,
            )
        else:
            logger.error(
                "usage_settlement_dead_lettered",
                extra={"request_id": data.request_id, "reservation_id": reservation_id},
            )

    async def mark_expired(self, swept: list[SweptReservation]) -> int:
        if not swept:
            return 0
        ids = [uuid.UUID(item.reservation_id) for item in swept]
        now = datetime.now()
        try:
            async with self._session_factory() as session:
                async with session.begin():
                    result = await session.execute(
                        update(BudgetReservation)
                        .where(
                            BudgetReservation.id.in_(ids),
                            BudgetReservation.status == "pending",
                        )
                        .values(status="expired", settled_at=now)
                    )
                    return int(getattr(result, "rowcount", 0) or 0)
        except Exception:
            logger.exception("reservation_expiry_persist_failed")
            return 0


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    return value
