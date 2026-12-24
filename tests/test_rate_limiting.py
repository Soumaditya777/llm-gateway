"""Distributed Redis token-bucket rate limiter tests (unit Lua + HTTP)."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from prometheus_client import REGISTRY

from app.core.config import Settings
from app.services.auth import TeamContext
from app.services.rate_limiter import RateLimiter
from tests.conftest import Harness, base_settings


def make_team(*, rpm: int = 10, tpm: int = 1000) -> TeamContext:
    return TeamContext(
        id=uuid.uuid4(),
        name="budget-team",
        status="active",
        monthly_token_budget=100_000,
        rpm_quota=rpm,
        tpm_quota=tpm,
        allowed_models=None,
        routing_strategy="priority",
        api_key_id=uuid.uuid4(),
    )


def metric(name: str, labels: dict[str, str]) -> float:
    value = REGISTRY.get_sample_value(name, labels)
    return float(value or 0.0)


@pytest.mark.integration
async def test_concurrent_acquire_is_atomic_in_redis_lua(harness: Harness) -> None:
    settings: Settings = harness.settings
    limiter = RateLimiter(harness.container.redis, settings, clock=lambda: 10_000.0)
    team = make_team(rpm=5, tpm=1000)
    decisions = await asyncio.gather(*(limiter.acquire(team, 1, now=10_000.0) for _ in range(25)))
    allowed = [d for d in decisions if d.allowed]
    denied = [d for d in decisions if not d.allowed]
    assert len(allowed) == 5
    assert len(denied) == 20
    assert all(d.scope == "requests" for d in denied)
    assert all(d.retry_after_seconds > 0 for d in denied)
    # Both buckets are only charged on allowed requests.
    req_tokens, tok_tokens = await harness.container.redis.hmget(f"rl:{{{team.id}}}", "req_tokens", "tok_tokens")
    assert float(req_tokens) == pytest.approx(0.0)
    assert float(tok_tokens) == pytest.approx(995.0)
    assert all(d.limit_requests == 5 for d in decisions)


@pytest.mark.integration
async def test_reconciliation_refunds_or_charges_token_bucket(harness: Harness) -> None:
    clock = [1000.0]
    settings = base_settings(rate_limit_window_seconds=60.0, rate_limit_burst_multiplier=1.0)
    limiter = RateLimiter(harness.container.redis, settings, clock=lambda: clock[0])
    team = make_team(rpm=10, tpm=100)

    first = await limiter.acquire(team, 40)
    assert first.allowed
    assert first.remaining_requests == 9
    assert first.remaining_tokens == 60
    await limiter.reconcile(team, reserved_tokens=40, actual_tokens=10)  # +30 refund
    stored = float(await harness.container.redis.hget(f"rl:{{{team.id}}}", "tok_tokens"))
    assert stored == pytest.approx(90.0)

    denied = await limiter.acquire(team, 95)  # needs 95 of 90
    assert not denied.allowed
    assert denied.scope == "tokens"
    assert denied.remaining_requests == 9  # atomic: request bucket untouched
    assert denied.remaining_tokens == 90
    assert denied.retry_after_seconds == pytest.approx(3.0, abs=0.05)  # 5 tokens / (100/60 per sec)
    import math

    assert denied.headers()["Retry-After"] == str(math.ceil(denied.retry_after_seconds))

    clock[0] += 5.0  # refill 100/60 * 5 = 8.33 tokens -> 98.33
    allowed_later = await limiter.acquire(team, 95)
    assert allowed_later.allowed
    assert allowed_later.remaining_requests == 8

    # Over-consumption beyond reservation charges the token bucket (negative delta).
    before = float(await harness.container.redis.hget(f"rl:{{{team.id}}}", "tok_tokens"))
    await limiter.reconcile(team, reserved_tokens=10, actual_tokens=30)  # charge 20 more
    after = float(await harness.container.redis.hget(f"rl:{{{team.id}}}", "tok_tokens"))
    assert after == pytest.approx(before - 20.0)


@pytest.mark.integration
async def test_rpm_limit_returns_429_with_headers_and_metrics(harness: Harness) -> None:
    team = await harness.create_team("rpm-team", rpm=2, tpm=10_000_000)
    labels = {"team_id": team["team_id"], "scope": "requests"}
    before = metric("llm_gateway_rate_limit_exceeded_total", labels)

    first = await harness.chat(team["headers"])
    second = await harness.chat(team["headers"])
    third = await harness.chat(team["headers"])
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.headers["x-ratelimit-remaining-requests"] == "1"
    assert second.headers["x-ratelimit-remaining-requests"] == "0"

    assert third.status_code == 429
    error = third.json()["error"]
    assert error["type"] == "rate_limit_error"
    assert error["code"] == "rate_limit_exceeded_requests"
    assert error["param"] == "requests"
    # rpm=2 over a 60s window refills one request every 30 seconds.
    assert third.headers["retry-after"] in {"29", "30", "31"}
    assert third.headers["x-ratelimit-limit-requests"] == "2"
    assert third.headers["x-ratelimit-remaining-requests"] == "0"
    assert metric("llm_gateway_rate_limit_exceeded_total", labels) == before + 1

    assert harness.mocks["ollama-primary"].chat_calls == 2
    usage = await harness.usage(team["team_id"])
    assert usage["usage"]["total_requests"] == 2  # rejected request never reserved
    assert usage["budget"]["spent"] == 16
    assert usage["budget"]["reserved"] == 0

    # Another team has an independent bucket.
    other = await harness.create_team("other-rpm-team", rpm=2, tpm=10_000_000)
    assert (await harness.chat(other["headers"])).status_code == 200
    assert (await harness.chat(other["headers"])).status_code == 200
    assert (await harness.chat(other["headers"])).status_code == 429


@pytest.mark.integration
async def test_tpm_limit_uses_reservation_cost_and_reconciles(harness: Harness) -> None:
    # "hi" with max_tokens=1 reserves ~10 tokens; quota of 10 is fully consumed
    # before settlement and only the unused reservation is refunded afterward.
    team = await harness.create_team("tpm-team", rpm=100, tpm=10)
    labels = {"team_id": team["team_id"], "scope": "tokens"}
    before = metric("llm_gateway_rate_limit_exceeded_total", labels)

    first = await harness.chat(team["headers"], content="hi", max_tokens=1)
    assert first.status_code == 200, first.text
    second = await harness.chat(team["headers"], content="hi", max_tokens=1)
    assert second.status_code == 429
    error = second.json()["error"]
    assert error["type"] == "rate_limit_error"
    assert error["code"] == "rate_limit_exceeded_tokens"
    assert error["param"] == "tokens"
    assert second.headers["x-ratelimit-limit-tokens"] == "10"
    assert second.headers["x-ratelimit-limit-requests"] == "100"
    assert int(second.headers["retry-after"]) >= 1
    assert metric("llm_gateway_rate_limit_exceeded_total", labels) == before + 1

    assert harness.mocks["ollama-primary"].chat_calls == 1
    tail = float(await harness.container.redis.hget(f"rl:{{{team['team_id']}}}", "tok_tokens"))
    assert 0.0 <= tail < 10.0


@pytest.mark.integration
async def test_concurrent_requests_respect_rpm(harness: Harness) -> None:
    team = await harness.create_team("concurrent-rpm", rpm=5, tpm=10_000_000)
    responses = await asyncio.gather(
        *(harness.chat(team["headers"], content=f"request {i}") for i in range(12))
    )
    statuses = sorted(r.status_code for r in responses)
    assert statuses.count(200) == 5
    assert statuses.count(429) == 7
    assert harness.mocks["ollama-primary"].chat_calls == 5
    assert harness.mocks["ollama-secondary"].chat_calls == 0
    usage = await harness.usage(team["team_id"])
    assert usage["usage"]["total_requests"] == 5
    assert usage["budget"]["spent"] == 40
    assert usage["budget"]["reserved"] == 0


@pytest.mark.integration
async def test_budget_rejection_refunds_rate_limit_token_bucket(harness: Harness) -> None:
    team = await harness.create_team("refund-team", budget=1, rpm=10, tpm=100_000)
    first = await harness.chat(team["headers"])
    assert first.status_code == 429
    assert first.json()["error"]["code"] == "budget_exceeded"
    # Token bucket fully refunded (rate limiter state key exists).
    stored = float(await harness.container.redis.hget(f"rl:{{{team['team_id']}}}", "tok_tokens"))
    assert stored == pytest.approx(100_000.0, abs=1.0)

    second = await harness.chat(team["headers"])
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "budget_exceeded"
    assert harness.mocks["ollama-primary"].chat_calls == 0

    # Raising the budget lets the next request through, proving the token bucket
    # was not drained by the rejected budget attempts.
    updated = await harness.client.patch(
        f"/admin/teams/{team['team_id']}",
        headers=harness.admin_headers,
        json={"monthly_token_budget": 100_000},
    )
    assert updated.status_code == 200
    third = await harness.chat(team["headers"])
    assert third.status_code == 200
    usage = await harness.usage(team["team_id"])
    assert usage["usage"]["total_requests"] == 1
    assert usage["budget"]["spent"] == 8
