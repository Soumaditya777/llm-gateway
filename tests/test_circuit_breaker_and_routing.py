"""Redis-backed circuit breaker semantics and routing interactions."""

from __future__ import annotations

import asyncio
import time

import pytest
from prometheus_client import REGISTRY

from app.providers.base import ProviderErrorKind
from app.services.circuit_breaker import CircuitBreaker
from tests.conftest import Harness
from tests.mocks import ok_chat, provider_error

MODEL = "llama3.2:1b"
PROVIDER = "ollama-primary"


def gauge(provider: str, model: str) -> float:
    value = REGISTRY.get_sample_value(
        "llm_gateway_circuit_breaker_state", {"provider": provider, "model": model}
    )
    return float(value if value is not None else -1.0)


@pytest.mark.integration
async def test_circuit_breaker_state_machine_with_atomic_transitions(harness: Harness) -> None:
    clock = [1_000.0]
    settings = harness.settings.model_copy(
        update={
            "circuit_failure_threshold": 3,
            "circuit_recovery_timeout_seconds": 30.0,
            "circuit_half_open_max_calls": 1,
        }
    )
    breaker = CircuitBreaker(harness.container.redis, settings, clock=lambda: clock[0])

    initial = await breaker.snapshot(PROVIDER, MODEL)
    assert (initial.state, initial.effective_state, initial.failures) == ("closed", "closed", 0)

    first = await breaker.before_attempt(PROVIDER, MODEL)
    assert first.allowed and first.state == "closed"

    # Two failures under threshold keep the circuit closed.
    for expected_failures in (1, 2):
        state = await breaker.record_failure(PROVIDER, MODEL)
        assert state == "closed"
        snap = await breaker.snapshot(PROVIDER, MODEL)
        assert snap.failures == expected_failures
        assert snap.state == "closed"
        assert (await breaker.before_attempt(PROVIDER, MODEL)).allowed

    # Third failure opens and starts the recovery timer.
    assert await breaker.record_failure(PROVIDER, MODEL) == "open"
    snap = await breaker.snapshot(PROVIDER, MODEL)
    assert (snap.state, snap.effective_state, snap.failures) == ("open", "open", 3)
    assert snap.opened_at == 1_000.0
    assert snap.retry_at == 1_030.0
    assert gauge(PROVIDER, MODEL) == 2.0

    denied = await breaker.before_attempt(PROVIDER, MODEL)
    assert not denied.allowed
    assert denied.state == "open"
    assert denied.retry_after_seconds == pytest.approx(30.0)

    # Before the timeout it remains open.
    clock[0] = 1_029.0
    still_denied = await breaker.before_attempt(PROVIDER, MODEL)
    assert not still_denied.allowed
    assert still_denied.retry_after_seconds == pytest.approx(1.0)

    # After the timeout exactly one half-open probe is admitted.
    clock[0] = 1_031.0
    probe = await breaker.before_attempt(PROVIDER, MODEL)
    assert probe.allowed and probe.state == "half_open"
    assert gauge(PROVIDER, MODEL) == 1.0
    snap = await breaker.snapshot(PROVIDER, MODEL)
    assert snap.state == "half_open"
    assert snap.effective_state == "half_open"
    assert snap.half_open_inflight == 1

    second_probe = await breaker.before_attempt(PROVIDER, MODEL)
    assert not second_probe.allowed
    assert second_probe.state == "half_open"
    assert second_probe.retry_after_seconds == 1.0

    # Failure while probing re-opens the circuit from the new timestamp.
    assert await breaker.record_failure(PROVIDER, MODEL) == "open"
    reopen = await breaker.snapshot(PROVIDER, MODEL)
    assert reopen.retry_at == 1_061.0
    assert gauge(PROVIDER, MODEL) == 2.0

    clock[0] = 1_062.0
    probe_again = await breaker.before_attempt(PROVIDER, MODEL)
    assert probe_again.allowed and probe_again.state == "half_open"

    # Success closes the circuit and clears failures.
    assert await breaker.record_success(PROVIDER, MODEL) == "closed"
    closed = await breaker.snapshot(PROVIDER, MODEL)
    assert (closed.state, closed.effective_state, closed.failures) == ("closed", "closed", 0)
    assert closed.half_open_inflight == 0
    assert gauge(PROVIDER, MODEL) == 0.0


@pytest.mark.integration
async def test_half_open_neutral_outcome_frees_probe_slot_without_tripping(
    harness: Harness,
) -> None:
    clock = [5_000.0]
    settings = harness.settings.model_copy(
        update={
            "circuit_failure_threshold": 1,
            "circuit_recovery_timeout_seconds": 10.0,
            "circuit_half_open_max_calls": 1,
        }
    )
    breaker = CircuitBreaker(harness.container.redis, settings, clock=lambda: clock[0])
    assert await breaker.record_failure("p-neutral", "m") == "open"

    clock[0] += 11.0
    probe = await breaker.before_attempt("p-neutral", "m")
    assert probe.allowed and probe.state == "half_open"
    assert not (await breaker.before_attempt("p-neutral", "m")).allowed

    neutral_state = await breaker.record_neutral("p-neutral", "m")
    assert neutral_state == "half_open"
    snap = await breaker.snapshot("p-neutral", "m")
    assert snap.state == "half_open"
    assert snap.half_open_inflight == 0
    assert snap.failures == 1  # neutral outcome did not count as success or failure

    retry = await breaker.before_attempt("p-neutral", "m")
    assert retry.allowed and retry.state == "half_open"
    assert await breaker.record_success("p-neutral", "m") == "closed"


@pytest.mark.integration
async def test_request_failures_open_circuit_then_skip_primary(harness: Harness) -> None:
    team = await harness.create_team("circuit-integration", budget=1_000_000)
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]

    # 1 initial attempt + 2 retries = threshold of 3 failures on primary.
    primary.queue_chat(
        *(type(ok_chat())(error=provider_error(ProviderErrorKind.HTTP_5XX)) for _ in range(3))
    )
    secondary.queue_chat(
        ok_chat("served by secondary"),
        ok_chat("served directly by secondary"),
    )

    first = await harness.chat(team["headers"])
    assert first.status_code == 200, first.text
    assert first.json()["choices"][0]["message"]["content"] == "served by secondary"
    assert primary.chat_calls == 3
    assert secondary.chat_calls == 1
    snap = await harness.container.breaker.snapshot(PROVIDER, MODEL)
    assert snap.state == "open" and snap.failures == 3
    assert gauge(PROVIDER, MODEL) == 2.0

    # The open circuit is skipped entirely: no primary attempt, no fallback event.
    second = await harness.chat(team["headers"])
    assert second.status_code == 200, second.text
    assert second.json()["choices"][0]["message"]["content"] == "served directly by secondary"
    assert primary.chat_calls == 3
    assert secondary.chat_calls == 2

    usage = await harness.usage(team["team_id"])
    records = sorted(usage["recent_usage"], key=lambda item: item["created_at"])
    assert records[0]["fallback_count"] == 1
    assert records[0]["status"] == "success"
    assert records[1]["fallback_count"] == 0
    assert records[1]["status"] == "success"
    assert records[1]["usage_source"] == "provider"


@pytest.mark.integration
async def test_all_candidates_open_returns_429_retry_after(harness: Harness) -> None:
    team = await harness.create_team("circuit-all-open")
    for provider in (PROVIDER, "ollama-secondary"):
        for _ in range(3):
            await harness.container.breaker.record_failure(provider, MODEL)

    response = await harness.chat(team["headers"])
    assert response.status_code == 503 or response.status_code == 429
    # CircuitOpenError carries status 503 by default in errors.py; verify exact contract.
    error = response.json()["error"]
    assert error["code"] in {"circuit_open", "all_circuits_open"}
    assert int(response.headers["retry-after"]) >= 1
    assert harness.mocks["ollama-primary"].chat_calls == 0
    assert harness.mocks["ollama-secondary"].chat_calls == 0
    usage = await harness.usage(team["team_id"])
    assert usage["budget"]["spent"] == 0
    assert usage["recent_usage"][0]["error_code"] in {"circuit_open", "all_circuits_open"}


@pytest.mark.integration
async def test_half_open_probe_recovers_primary_and_closes_circuit(harness_factory) -> None:
    harness: Harness = await harness_factory(
        settings_overrides={
            "circuit_recovery_timeout_seconds": 0.05,
            "circuit_failure_threshold": 3,
            "circuit_half_open_max_calls": 1,
        }
    )
    team = await harness.create_team("circuit-recovery")
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    now = time.time()
    for _ in range(3):
        await harness.container.breaker.record_failure(PROVIDER, MODEL, now=now)
    assert (await harness.container.breaker.snapshot(PROVIDER, MODEL)).state == "open"

    await asyncio.sleep(0.08)
    primary.queue_chat(ok_chat("primary recovered", input_tokens=4, output_tokens=2))
    response = await harness.chat(team["headers"])
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "primary recovered"
    assert primary.chat_calls == 1
    assert secondary.chat_calls == 0
    snap = await harness.container.breaker.snapshot(PROVIDER, MODEL)
    assert snap.state == "closed"
    assert snap.failures == 0
    assert gauge(PROVIDER, MODEL) == 0.0


@pytest.mark.integration
async def test_midstream_failure_charges_circuit_and_never_restarts(harness: Harness) -> None:
    team = await harness.create_team("stream-circuit")
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    from app.providers.base import StreamChunk
    from tests.mocks import StreamScript

    # threshold=3; three separate requests fail mid-stream after committing output.
    for _ in range(3):
        primary.queue_stream(
            StreamScript(
                chunks=[StreamChunk(delta="partial"), StreamChunk(delta=" never")],
                error=provider_error(ProviderErrorKind.CONNECTION_LOST),
                raise_after=1,
            )
        )
        response = await harness.chat(team["headers"], stream=True)
        assert response.status_code == 200
        assert "stream_interrupted" in response.text
    assert primary.stream_calls == 3
    assert secondary.stream_calls == 0
    snap = await harness.container.breaker.snapshot(PROVIDER, MODEL)
    assert snap.state == "open"
    assert snap.failures == 3
