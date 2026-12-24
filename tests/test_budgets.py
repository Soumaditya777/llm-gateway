"""Monthly token budget tests: exhaustion, reconciliation, concurrency, expiry, dead-letter."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from prometheus_client import REGISTRY
from sqlalchemy import func, select

from app.db.models import BudgetReservation, UsageRecord
from app.providers.base import ChatResult, ProviderErrorKind, Usage
from app.services.budget import BudgetService, current_period
from app.services.usage_repository import DEAD_LETTER_KEY, UsageRepository, UsageSettlement
from tests.conftest import Harness
from tests.mocks import ChatScript, ok_chat, provider_error


def metric(name: str, labels: dict[str, str]) -> float:
    value = REGISTRY.get_sample_value(name, labels)
    return float(value or 0.0)


@pytest.mark.integration
async def test_budget_exhaustion_returns_429_and_blocks_inference(harness: Harness) -> None:
    # "hi" + max_tokens=20 reserves 9 (estimated input) + 20 = 29 tokens.
    team = await harness.create_team("budget-team", budget=50, rpm=100, tpm=10_000_000)
    team_id = team["team_id"]
    before_exceeded = metric("llm_gateway_budget_exceeded_total", {"team_id": team_id})
    provider = harness.mocks["ollama-primary"]
    provider.queue_chat(
        ok_chat("one", input_tokens=12, output_tokens=8),
        ok_chat("two", input_tokens=12, output_tokens=8),
    )

    first = await harness.chat(team["headers"], content="hi", max_tokens=20)
    second = await harness.chat(team["headers"], content="hi", max_tokens=20)
    third = await harness.chat(team["headers"], content="hi", max_tokens=20)
    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert third.status_code == 429
    error = third.json()["error"]
    assert error["code"] == "budget_exceeded"
    assert error["type"] == "insufficient_quota"
    assert error["param"] == "budget"
    assert provider.chat_calls == 2
    assert metric("llm_gateway_budget_exceeded_total", {"team_id": team_id}) == before_exceeded + 1
    assert metric("llm_gateway_budget_remaining", {"team_id": team_id}) == 10.0
    assert metric("llm_gateway_budget_utilization", {"team_id": team_id}) == 80.0

    usage = await harness.usage(team_id)
    assert usage["budget"] == {
        "period": current_period(),
        "limit": 50,
        "spent": 40,
        "reserved": 0,
        "remaining": 10,
        "utilization": 0.8,
    }
    assert usage["usage"]["total_requests"] == 2
    assert usage["usage"]["total_tokens"] == 40
    assert usage["usage"]["by_usage_source"]["provider"]["total_tokens"] == 40

    async with harness.container.session_factory() as session:
        assert (await session.execute(select(func.count(UsageRecord.id)))).scalar_one() == 2
        reservations = list(
            (await session.execute(select(BudgetReservation).order_by(BudgetReservation.created_at)))
            .scalars()
            .all()
        )
        assert len(reservations) == 2
        assert all(r.status == "reconciled" and r.actual_tokens == 20 for r in reservations)


@pytest.mark.integration
async def test_missing_provider_usage_is_recorded_as_estimated(harness: Harness) -> None:
    team = await harness.create_team("estimate-team", budget=100_000)
    harness.mocks["ollama-primary"].queue_chat(ok_chat("some generated text", input_tokens=None, output_tokens=None))
    response = await harness.chat(team["headers"], content="hi", max_tokens=20)
    assert response.status_code == 200
    reported = response.json()["usage"]
    assert reported["prompt_tokens"] > 0
    assert reported["completion_tokens"] > 0
    assert reported["total_tokens"] == reported["prompt_tokens"] + reported["completion_tokens"]

    usage = await harness.usage(team["team_id"])
    assert usage["budget"]["spent"] == reported["total_tokens"]
    assert usage["budget"]["reserved"] == 0
    assert usage["usage"]["provider_reported_tokens"] == 0
    assert usage["usage"]["estimated_tokens"] == reported["total_tokens"]
    assert usage["usage"]["by_usage_source"]["estimated"] == {
        "requests": 1,
        "total_tokens": reported["total_tokens"],
    }
    recent = usage["recent_usage"][0]
    assert recent["usage_source"] == "estimated"
    assert recent["input_tokens"] == reported["prompt_tokens"]
    assert recent["output_tokens"] == reported["completion_tokens"]

    async with harness.container.session_factory() as session:
        record = (await session.execute(select(UsageRecord))).scalar_one()
        assert record.usage_source == "estimated"
        assert record.estimated_input_tokens > 0
        assert record.reserved_tokens > record.total_tokens


@pytest.mark.integration
async def test_partial_provider_usage_keeps_reported_fields_and_estimates_rest(
    harness: Harness,
) -> None:
    team = await harness.create_team("partial-team")
    harness.mocks["ollama-primary"].queue_chat(
        ok_chat("partial usage response", input_tokens=11, output_tokens=None)
    )
    response = await harness.chat(team["headers"], content="hi", max_tokens=20)
    assert response.status_code == 200
    reported = response.json()["usage"]
    assert reported["prompt_tokens"] == 11
    assert reported["completion_tokens"] > 0
    assert reported["total_tokens"] == 11 + reported["completion_tokens"]

    usage = await harness.usage(team["team_id"])
    # The usage source is estimated because the provider did not report both fields.
    assert usage["recent_usage"][0]["usage_source"] == "estimated"
    assert usage["usage"]["estimated_tokens"] == reported["total_tokens"]
    assert usage["budget"]["spent"] == reported["total_tokens"]


@pytest.mark.integration
async def test_ambiguous_timeout_charges_estimated_input_and_reconciles_rate_bucket(
    harness: Harness,
) -> None:
    team = await harness.create_team("ambiguous-budget", rpm=100, tpm=1_000)
    team_id = team["team_id"]
    harness.mocks["ollama-primary"].queue_chat(
        ChatScript(error=provider_error(ProviderErrorKind.READ_TIMEOUT))
    )
    response = await harness.chat(team["headers"], content="hi", max_tokens=100)
    assert response.status_code == 504

    usage = await harness.usage(team_id)
    charged = usage["budget"]["spent"]
    assert charged > 0
    assert charged == usage["usage"]["input_tokens"]
    assert usage["usage"]["output_tokens"] == 0
    assert usage["budget"]["reserved"] == 0
    assert usage["recent_usage"][0]["usage_source"] == "estimated"
    # Reservation was ~109 tokens but only the estimated input (~9) is charged.
    assert charged < 50

    tok_tokens = float(await harness.container.redis.hget(f"rl:{{{team_id}}}", "tok_tokens"))
    assert tok_tokens == pytest.approx(1_000 - charged, abs=1.5)
    async with harness.container.session_factory() as session:
        reservation = (await session.execute(select(BudgetReservation))).scalar_one()
        assert reservation.status == "reconciled"
        assert reservation.actual_tokens == charged
        assert reservation.reserved_tokens > charged


@pytest.mark.integration
async def test_concurrent_requests_cannot_overspend_budget(harness: Harness) -> None:
    # Budget 90 allows exactly 3 reservations of 29 (est. input 9 + max_tokens 20).
    team = await harness.create_team("concurrent-budget", budget=90, rpm=1000, tpm=10_000_000)
    provider = harness.mocks["ollama-primary"]
    provider.queue_chat(
        *(
            ChatScript(result=ChatResult(content="ok", usage=Usage(12, 8)), delay=0.1)
            for _ in range(3)
        )
    )

    responses = await asyncio.gather(
        *(harness.chat(team["headers"], content=f"hi {i}", max_tokens=20) for i in range(10))
    )
    statuses = sorted(r.status_code for r in responses)
    assert statuses.count(200) == 3, [r.text for r in responses]
    assert statuses.count(429) == 7
    budget_errors = [
        r.json()["error"]["code"] for r in responses if r.status_code == 429
    ]
    assert set(budget_errors) == {"budget_exceeded"}
    assert provider.chat_calls == 3

    usage = await harness.usage(team["team_id"])
    assert usage["budget"]["spent"] == 60
    assert usage["budget"]["reserved"] == 0
    assert usage["budget"]["remaining"] == 30
    assert usage["usage"]["total_requests"] == 3
    async with harness.container.session_factory() as session:
        reservations = (
            await session.execute(select(BudgetReservation).where(BudgetReservation.status == "reconciled"))
        ).scalars().all()
        assert len(reservations) == 3
        assert sum(r.actual_tokens for r in reservations) == 60


@pytest.mark.integration
async def test_budget_reserve_reconcile_release_are_idempotent(harness: Harness) -> None:
    service = BudgetService(harness.container.redis)
    team_id = uuid.uuid4()
    period = current_period()
    now = 10_000.0
    resv = str(uuid.uuid4())

    reserved = await service.reserve(
        team_id=team_id,
        period=period,
        reservation_id=resv,
        amount=50,
        budget_limit=100,
        ttl_seconds=60,
        now=now,
    )
    assert reserved.allowed and reserved.status == "reserved"
    assert (reserved.spent, reserved.reserved, reserved.remaining) == (0, 50, 50)

    duplicate = await service.reserve(
        team_id=team_id,
        period=period,
        reservation_id=resv,
        amount=10,
        budget_limit=100,
        ttl_seconds=60,
        now=now,
    )
    assert not duplicate.allowed
    assert duplicate.status == "duplicate_pending"
    assert duplicate.reserved == 50

    over = await service.reserve(
        team_id=team_id,
        period=period,
        reservation_id=str(uuid.uuid4()),
        amount=51,
        budget_limit=100,
        ttl_seconds=60,
        now=now,
    )
    assert not over.allowed
    assert over.status == "budget_exceeded"
    assert over.remaining == 50

    settled = await service.reconcile(
        team_id=team_id,
        period=period,
        reservation_id=resv,
        actual_tokens=20,
        budget_limit=100,
        now=now + 1,
    )
    assert settled.applied and settled.status == "reconciled"
    assert (settled.spent, settled.reserved, settled.actual_tokens) == (20, 0, 20)

    settled_again = await service.reconcile(
        team_id=team_id,
        period=period,
        reservation_id=resv,
        actual_tokens=999,
        budget_limit=100,
        now=now + 2,
    )
    assert not settled_again.applied
    assert settled_again.status == "reconciled"
    assert (settled_again.spent, settled_again.reserved, settled_again.actual_tokens) == (20, 0, 20)

    released_after_settle = await service.release(
        team_id=team_id,
        period=period,
        reservation_id=resv,
        budget_limit=100,
        now=now + 3,
    )
    assert not released_after_settle.applied
    assert released_after_settle.status == "reconciled"

    # A pending reservation can be released only once.
    second = str(uuid.uuid4())
    await service.reserve(
        team_id=team_id,
        period=period,
        reservation_id=second,
        amount=30,
        budget_limit=100,
        ttl_seconds=60,
        now=now + 4,
    )
    released = await service.release(
        team_id=team_id, period=period, reservation_id=second, budget_limit=100, now=now + 5
    )
    assert released.applied and released.status == "released"
    assert (released.spent, released.reserved) == (20, 0)
    released_again = await service.release(
        team_id=team_id, period=period, reservation_id=second, budget_limit=100, now=now + 6
    )
    assert not released_again.applied and released_again.status == "released"

    state = await service.get_state(team_id=team_id, period=period, budget_limit=100)
    assert (state.spent, state.reserved, state.remaining) == (20, 0, 80)
    missing = await service.release(
        team_id=team_id, period=period, reservation_id=str(uuid.uuid4()), budget_limit=100
    )
    assert missing.status == "missing" and not missing.applied
    with pytest.raises(ValueError):
        await service.reserve(
            team_id=team_id,
            period=period,
            reservation_id=str(uuid.uuid4()),
            amount=-1,
            budget_limit=100,
            ttl_seconds=10,
        )


@pytest.mark.integration
async def test_expired_reservation_sweeper_releases_and_persists(harness: Harness) -> None:
    team = await harness.create_team("sweeper-team", budget=100_000)
    team_id = uuid.UUID(team["team_id"])
    period = current_period()
    now = time.time()

    # Service-level check: one expired reservation and one still active in Redis.
    service = harness.container.budget
    expired_id = str(uuid.uuid4())
    active_id = str(uuid.uuid4())
    base = now - 100
    await service.reserve(
        team_id=team_id,
        period=period,
        reservation_id=expired_id,
        amount=40,
        budget_limit=100_000,
        ttl_seconds=5,
        now=base,
    )
    await service.reserve(
        team_id=team_id,
        period=period,
        reservation_id=active_id,
        amount=20,
        budget_limit=100_000,
        ttl_seconds=600,
        now=base,
    )
    # Persist the expired reservation as pending so mark_expired can update it.
    await harness.container.usage_repository.create_reservation(
        reservation_id=expired_id,
        team_id=team_id,
        request_id="chatcmpl-expired",
        period=period,
        reserved_tokens=40,
        created_at=datetime.now(UTC) - timedelta(seconds=105),
        expires_at=datetime.now(UTC) - timedelta(seconds=95),
    )

    state_before = await service.get_state(team_id=team_id, period=period, budget_limit=100_000)
    assert state_before.reserved == 60

    swept = await service.sweep_expired([(team_id, 100_000)], now=now)
    assert [s.reservation_id for s in swept] == [expired_id]
    assert swept[0].team_id == team_id and swept[0].period == period

    state_after = await service.get_state(team_id=team_id, period=period, budget_limit=100_000)
    assert (state_after.spent, state_after.reserved) == (0, 20)

    updated = await harness.container.usage_repository.mark_expired(swept)
    assert updated == 1
    async with harness.container.session_factory() as session:
        row = (
            await session.execute(
                select(BudgetReservation).where(BudgetReservation.id == uuid.UUID(expired_id))
            )
        ).scalar_one()
        assert row.status == "expired"
        assert row.settled_at is not None

    # Active reservation is untouched and a second sweep is a no-op.
    assert await service.sweep_expired([(team_id, 100_000)], now=now) == []
    assert await harness.container.usage_repository.mark_expired([]) == 0
    settled = await service.reconcile(
        team_id=team_id,
        period=period,
        reservation_id=active_id,
        actual_tokens=12,
        budget_limit=100_000,
        now=now,
    )
    assert settled.applied and settled.spent == 12 and settled.reserved == 0


@pytest.mark.integration
async def test_usage_write_failure_dead_letters_payload_in_redis(harness_factory) -> None:
    harness: Harness = await harness_factory(
        settings_overrides={"usage_write_retries": 2, "usage_write_backoff_seconds": 0.0}
    )

    class BrokenSessionFactory:
        def __call__(self, *args, **kwargs):
            raise RuntimeError("database unavailable")

    repo = UsageRepository(
        BrokenSessionFactory(),  # type: ignore[arg-type]
        harness.container.redis,
        harness.settings,
    )
    before = await harness.container.redis.llen(DEAD_LETTER_KEY)
    data = UsageSettlement(
        request_id="chatcmpl-deadletter",
        team_id=uuid.uuid4(),
        api_key_id=None,
        period=current_period(),
        model="llama3.2:1b",
        provider="ollama-primary",
        provider_model="llama3.2:1b",
        status="success",
        error_code=None,
        error_message=None,
        streaming=False,
        finish_reason="stop",
        input_tokens=5,
        output_tokens=3,
        total_tokens=8,
        estimated_input_tokens=9,
        reserved_tokens=100,
        usage_source="provider",
        fallback_count=0,
        fallback_trail=[],
        attempts=1,
        latency_ms=12.5,
        created_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
    )
    ok = await repo.settle(
        reservation_id=str(uuid.uuid4()), reservation_status="reconciled", data=data
    )
    assert ok is False
    assert await harness.container.redis.llen(DEAD_LETTER_KEY) == before + 1
    raw = await harness.container.redis.lindex(DEAD_LETTER_KEY, 0)
    payload = json.loads(raw)
    assert payload["reservation_status"] == "reconciled"
    assert payload["data"]["request_id"] == "chatcmpl-deadletter"
    assert payload["data"]["total_tokens"] == 8
