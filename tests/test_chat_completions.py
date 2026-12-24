"""End-to-end chat completion tests: success, retries, fallback and streaming."""

from __future__ import annotations

import json

import pytest
from sqlalchemy import select

from app.db.models import BudgetReservation, UsageRecord
from app.providers.base import ProviderErrorKind, StreamChunk
from app.schemas.openai import ChatCompletionRequest
from tests.conftest import Harness
from tests.mocks import StreamScript, ok_chat, ok_stream, provider_error


def parse_sse(body: str) -> tuple[list[dict], bool]:
    events: list[dict] = []
    saw_done = False
    for block in body.strip().split("\n\n"):
        for line in block.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                saw_done = True
                continue
            events.append(json.loads(data))
    return events, saw_done


async def latest_usage_record(harness: Harness) -> UsageRecord:
    async with harness.container.session_factory() as session:
        row = (
            await session.execute(select(UsageRecord).order_by(UsageRecord.created_at.desc()).limit(1))
        ).scalar_one()
        return row


async def latest_reservation(harness: Harness) -> BudgetReservation:
    async with harness.container.session_factory() as session:
        row = (
            await session.execute(
                select(BudgetReservation).order_by(BudgetReservation.created_at.desc()).limit(1)
            )
        ).scalar_one()
        return row


# ---------------------------------------------------------------------------
# Non-streaming
# ---------------------------------------------------------------------------
@pytest.mark.integration
async def test_non_streaming_success_openai_shape_and_usage(harness: Harness) -> None:
    team = await harness.create_team("primary-team")
    response = await harness.chat(
        team["headers"], max_tokens=64, temperature=0.2, top_p=0.9, stop=["END"]
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    assert body["model"] == "llama3.2:1b"
    assert isinstance(body["created"], int)
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "mock response"},
            "finish_reason": "stop",
        }
    ]
    assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    assert response.headers["x-ratelimit-limit-requests"] == "1000"
    assert response.headers["x-ratelimit-remaining-requests"] == "999"
    assert response.headers["x-ratelimit-limit-tokens"] == "10000000"
    assert response.headers["x-request-id"]

    primary = harness.mocks["ollama-primary"]
    assert primary.chat_calls == 1
    assert harness.mocks["ollama-secondary"].chat_calls == 0
    sent = primary.chat_requests[0]
    assert sent.model == "llama3.2:1b"
    assert sent.max_tokens == 64
    assert sent.temperature == pytest.approx(0.2)
    assert sent.top_p == pytest.approx(0.9)
    assert sent.stop == ["END"]

    usage = await harness.usage(team["team_id"])
    assert usage["budget"]["limit"] == 100_000
    assert usage["budget"]["spent"] == 8
    assert usage["budget"]["reserved"] == 0
    assert usage["budget"]["remaining"] == 99_992
    assert usage["usage"]["total_requests"] == 1
    assert usage["usage"]["successful_requests"] == 1
    assert usage["usage"]["failed_requests"] == 0
    assert usage["usage"]["input_tokens"] == 5
    assert usage["usage"]["output_tokens"] == 3
    assert usage["usage"]["total_tokens"] == 8
    assert usage["usage"]["provider_reported_tokens"] == 8
    assert usage["usage"]["estimated_tokens"] == 0
    assert usage["by_model"] == [
        {"model": "llama3.2:1b", "requests": 1, "input_tokens": 5, "output_tokens": 3, "total_tokens": 8}
    ]
    assert usage["by_provider"] == [{"provider": "ollama-primary", "requests": 1, "total_tokens": 8}]
    recent = usage["recent_usage"][0]
    assert recent["request_id"] == body["id"]
    assert recent["usage_source"] == "provider"
    assert recent["provider_model"] == "llama3.2:1b"
    assert recent["fallback_count"] == 0

    record = await latest_usage_record(harness)
    assert record.usage_source == "provider"
    assert record.status == "success"
    reservation = await latest_reservation(harness)
    assert reservation.status == "reconciled"
    assert reservation.actual_tokens == 8
    assert reservation.request_id == body["id"]


@pytest.mark.integration
async def test_custom_request_id_is_echoed_and_sanitized(harness: Harness) -> None:
    team = await harness.create_team()
    good = await harness.client.post(
        "/v1/chat/completions",
        headers={**team["headers"], "X-Request-ID": "trace-abc_123"},
        json=harness.payload(),
    )
    assert good.headers["x-request-id"] == "trace-abc_123"
    bad = await harness.client.post(
        "/v1/chat/completions",
        headers={**team["headers"], "X-Request-ID": "bad id with spaces"},
        json=harness.payload(),
    )
    assert bad.headers["x-request-id"] != "bad id with spaces"
    assert len(bad.headers["x-request-id"]) == 32


@pytest.mark.integration
async def test_same_target_retry_then_success(harness: Harness) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    primary.queue_chat(
        type(ok_chat())(error=provider_error(ProviderErrorKind.HTTP_5XX)),
        ok_chat("recovered on retry", input_tokens=7, output_tokens=2),
    )
    response = await harness.chat(team["headers"])
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "recovered on retry"
    assert primary.chat_calls == 2
    assert harness.mocks["ollama-secondary"].chat_calls == 0
    record = await latest_usage_record(harness)
    assert record.attempts == 2
    assert record.fallback_count == 0
    assert record.fallback_trail == []
    assert record.usage_source == "provider"


@pytest.mark.integration
async def test_retries_with_jitter_and_fallback_to_secondary(harness: Harness) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    primary.queue_chat(
        *(
            type(ok_chat())(error=provider_error(ProviderErrorKind.HTTP_5XX))
            for _ in range(3)
        )
    )
    secondary.queue_chat(ok_chat("from secondary", input_tokens=9, output_tokens=4))
    response = await harness.chat(team["headers"])
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "from secondary"
    assert primary.chat_calls == 3  # 1 initial + 2 retries
    assert secondary.chat_calls == 1
    assert secondary.chat_requests[0].model == "llama3.2:1b"

    record = await latest_usage_record(harness)
    assert record.status == "success"
    assert record.provider == "ollama-secondary"
    assert record.attempts == 4
    assert record.fallback_count == 1
    assert len(record.fallback_trail) == 1
    trail = record.fallback_trail[0]
    assert trail["event"] == "fallback"
    assert trail["from_provider"] == "ollama-primary"
    assert trail["to_provider"] == "ollama-secondary"
    assert trail["reason"] == "provider_5xx"
    usage = await harness.usage(team["team_id"])
    assert usage["recent_usage"][0]["fallback_count"] == 1


@pytest.mark.integration
async def test_connect_error_retries_same_target_until_exhausted(harness: Harness) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    primary.queue_chat(
        *(
            type(ok_chat())(error=provider_error(ProviderErrorKind.CONNECTION_ERROR))
            for _ in range(3)
        )
    )
    response = await harness.chat(team["headers"])
    assert response.status_code == 200
    assert primary.chat_calls == 3
    assert secondary.chat_calls == 1
    trail = (await latest_usage_record(harness)).fallback_trail
    assert trail[0]["reason"] == "connection_error"


@pytest.mark.integration
async def test_auth_error_falls_back_without_same_target_retry(harness: Harness) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    primary.queue_chat(type(ok_chat())(error=provider_error(ProviderErrorKind.AUTH_ERROR)))
    secondary.queue_chat(ok_chat("fallback after auth error"))
    response = await harness.chat(team["headers"])
    assert response.status_code == 200
    assert primary.chat_calls == 1
    assert secondary.chat_calls == 1
    trail = (await latest_usage_record(harness)).fallback_trail
    assert trail[0]["reason"] == "provider_auth_error"


@pytest.mark.integration
async def test_all_providers_exhausted_returns_503_and_releases_reservation(harness: Harness) -> None:
    team = await harness.create_team()
    for name in ("ollama-primary", "ollama-secondary"):
        harness.mocks[name].queue_chat(
            *(
                type(ok_chat())(error=provider_error(ProviderErrorKind.HTTP_5XX))
                for _ in range(3)
            )
        )
    response = await harness.chat(team["headers"])
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "provider_unavailable"
    assert error["type"] == "server_error"
    assert harness.mocks["ollama-primary"].chat_calls == 3
    assert harness.mocks["ollama-secondary"].chat_calls == 3

    usage = await harness.usage(team["team_id"])
    assert usage["budget"]["spent"] == 0
    assert usage["budget"]["reserved"] == 0
    assert usage["usage"]["total_requests"] == 1
    assert usage["usage"]["failed_requests"] == 1
    assert usage["usage"]["total_tokens"] == 0
    assert usage["usage"]["by_usage_source"]["none"]["requests"] == 1
    recent = usage["recent_usage"][0]
    assert recent["status"] == "error"
    assert recent["error_code"] == "provider_unavailable"
    assert recent["usage_source"] == "none"
    assert recent["provider"] == "ollama-secondary"
    reservation = await latest_reservation(harness)
    assert reservation.status == "released"
    assert reservation.actual_tokens == 0


@pytest.mark.integration
async def test_ambiguous_read_timeout_is_not_retried_and_charges_estimated_input(
    harness: Harness,
) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    primary.queue_chat(type(ok_chat())(error=provider_error(ProviderErrorKind.READ_TIMEOUT)))
    response = await harness.chat(team["headers"], max_tokens=100)
    assert response.status_code == 504
    error = response.json()["error"]
    assert error["code"] == "upstream_timeout"
    assert "not retried" in error["message"]
    assert primary.chat_calls == 1
    assert secondary.chat_calls == 0

    usage = await harness.usage(team["team_id"])
    estimated_input = usage["usage"]["input_tokens"]
    assert estimated_input > 0
    assert usage["usage"]["output_tokens"] == 0
    assert usage["usage"]["total_tokens"] == estimated_input
    assert usage["budget"]["spent"] == estimated_input
    assert usage["budget"]["reserved"] == 0
    assert usage["usage"]["by_usage_source"]["estimated"]["requests"] == 1
    recent = usage["recent_usage"][0]
    assert recent["error_code"] == "upstream_timeout"
    assert recent["usage_source"] == "estimated"
    assert recent["provider"] == "ollama-primary"
    reservation = await latest_reservation(harness)
    assert reservation.status == "reconciled"
    assert reservation.actual_tokens == estimated_input


@pytest.mark.integration
async def test_invalid_provider_response_is_ambiguous(harness: Harness) -> None:
    team = await harness.create_team()
    harness.mocks["ollama-primary"].queue_chat(
        type(ok_chat())(error=provider_error(ProviderErrorKind.INVALID_RESPONSE))
    )
    response = await harness.chat(team["headers"])
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_bad_response"
    assert harness.mocks["ollama-primary"].chat_calls == 1
    assert harness.mocks["ollama-secondary"].chat_calls == 0
    usage = await harness.usage(team["team_id"])
    assert usage["recent_usage"][0]["usage_source"] == "estimated"
    assert usage["budget"]["spent"] == usage["usage"]["input_tokens"] > 0


@pytest.mark.integration
async def test_provider_bad_request_is_not_retried_or_failed_over(harness: Harness) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    primary.queue_chat(type(ok_chat())(error=provider_error(ProviderErrorKind.BAD_REQUEST)))
    response = await harness.chat(team["headers"])
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "provider_bad_request"
    assert error["message"] == "bad request payload"
    assert primary.chat_calls == 1
    assert secondary.chat_calls == 0
    usage = await harness.usage(team["team_id"])
    assert usage["budget"]["spent"] == 0
    assert usage["budget"]["reserved"] == 0
    assert usage["recent_usage"][0]["usage_source"] == "none"


@pytest.mark.integration
async def test_team_routing_policy_overrides_provider_order(harness: Harness) -> None:
    team = await harness.create_team("routing-team")
    policy = await harness.client.put(
        f"/admin/teams/{team['team_id']}/routing-policies/llama3.2:1b",
        headers=harness.admin_headers,
        json={"strategy": "priority", "provider_order": ["ollama-secondary"], "enabled": True},
    )
    assert policy.status_code == 200, policy.text
    response = await harness.chat(team["headers"])
    assert response.status_code == 200
    assert harness.mocks["ollama-secondary"].chat_calls == 1
    assert harness.mocks["ollama-primary"].chat_calls == 0
    record = await latest_usage_record(harness)
    assert record.provider == "ollama-secondary"


@pytest.mark.integration
async def test_health_aware_routing_prefers_healthy_provider(harness: Harness) -> None:
    team = await harness.create_team("health-team", strategy="health_aware")
    harness.container.health.report_failure("ollama-primary", "simulated outage")
    harness.container.health.report_success("ollama-secondary")
    response = await harness.chat(team["headers"])
    assert response.status_code == 200
    assert harness.mocks["ollama-secondary"].chat_calls == 1
    assert harness.mocks["ollama-primary"].chat_calls == 0


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------
@pytest.mark.integration
async def test_streaming_success_with_usage_chunk(harness: Harness) -> None:
    team = await harness.create_team()
    async with harness.client.stream(
        "POST",
        "/v1/chat/completions",
        headers=team["headers"],
        json=harness.payload(stream=True, stream_options={"include_usage": True}, max_tokens=64),
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        assert "x-ratelimit-remaining-requests" in response.headers
        body = (await response.aread()).decode()

    events, saw_done = parse_sse(body)
    assert saw_done
    content = "".join(
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event.get("choices")
    )
    assert content == "hello world"
    finish_events = [
        event for event in events if event.get("choices") and event["choices"][0]["finish_reason"]
    ]
    assert finish_events[-1]["choices"][0]["finish_reason"] == "stop"
    usage_events = [event for event in events if event.get("usage")]
    assert len(usage_events) == 1
    assert usage_events[0]["choices"] == []
    assert usage_events[0]["usage"] == {"prompt_tokens": 6, "completion_tokens": 4, "total_tokens": 10}
    chunk_events = [event for event in events if event.get("choices")]
    assert len({event["id"] for event in chunk_events}) == 1
    assert chunk_events[0]["object"] == "chat.completion.chunk"
    assert chunk_events[0]["model"] == "llama3.2:1b"

    usage = await harness.usage(team["team_id"])
    assert usage["budget"]["spent"] == 10
    assert usage["budget"]["reserved"] == 0
    assert usage["usage"]["total_tokens"] == 10
    assert usage["recent_usage"][0]["streaming"] is True
    assert usage["recent_usage"][0]["finish_reason"] == "stop"
    assert usage["recent_usage"][0]["usage_source"] == "provider"
    assert harness.mocks["ollama-primary"].stream_calls == 1
    assert harness.mocks["ollama-secondary"].stream_calls == 0


@pytest.mark.integration
async def test_streaming_without_include_usage_omits_usage_chunk(harness: Harness) -> None:
    team = await harness.create_team()
    response = await harness.chat(team["headers"], stream=True)
    assert response.status_code == 200
    events, saw_done = parse_sse(response.text)
    assert saw_done
    assert not any(event.get("usage") for event in events)
    assert "hello world" == "".join(
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event.get("choices")
    )
    usage = await harness.usage(team["team_id"])
    assert usage["usage"]["total_tokens"] == 10
    assert usage["usage"]["input_tokens"] == 6
    assert usage["usage"]["output_tokens"] == 4


@pytest.mark.integration
async def test_streaming_missing_provider_usage_falls_back_to_estimate(harness: Harness) -> None:
    team = await harness.create_team()
    harness.mocks["ollama-primary"].queue_stream(ok_stream(usage=None))
    response = await harness.chat(
        team["headers"], stream=True, stream_options={"include_usage": True}, max_tokens=32
    )
    assert response.status_code == 200
    events, saw_done = parse_sse(response.text)
    assert saw_done
    usage_events = [event for event in events if event.get("usage")]
    assert len(usage_events) == 1
    reported = usage_events[0]["usage"]
    assert reported["prompt_tokens"] > 0
    assert reported["completion_tokens"] > 0
    assert reported["total_tokens"] == reported["prompt_tokens"] + reported["completion_tokens"]

    usage = await harness.usage(team["team_id"])
    assert usage["usage"]["by_usage_source"]["estimated"]["requests"] == 1
    assert usage["usage"]["provider_reported_tokens"] == 0
    assert usage["budget"]["spent"] == reported["total_tokens"]
    assert usage["recent_usage"][0]["usage_source"] == "estimated"
    assert usage["recent_usage"][0]["status"] == "success"


@pytest.mark.integration
async def test_streaming_precommit_failure_after_non_meaningful_chunks_falls_back(
    harness: Harness,
) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    for _ in range(3):
        primary.queue_stream(
            StreamScript(
                chunks=[StreamChunk(delta="")],
                error=provider_error(ProviderErrorKind.HTTP_5XX),
                raise_after=1,
            )
        )
    secondary.queue_stream(ok_stream())
    response = await harness.chat(
        team["headers"], stream=True, stream_options={"include_usage": True}
    )
    assert response.status_code == 200
    events, saw_done = parse_sse(response.text)
    assert saw_done
    assert "hello world" == "".join(
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event.get("choices")
    )
    assert primary.stream_calls == 3
    assert secondary.stream_calls == 1
    record = await latest_usage_record(harness)
    assert record.status == "success"
    assert record.provider == "ollama-secondary"
    assert record.fallback_count == 1
    assert record.attempts == 4
    assert record.streaming is True
    assert record.fallback_trail[0]["reason"] == "provider_5xx"


@pytest.mark.integration
async def test_streaming_midstream_failure_never_restarts_and_charges_partial_output(
    harness: Harness,
) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    primary.queue_stream(
        StreamScript(
            chunks=[StreamChunk(delta="partial "), StreamChunk(delta="output")],
            error=provider_error(ProviderErrorKind.READ_TIMEOUT),
            raise_after=2,
        )
    )
    response = await harness.chat(team["headers"], stream=True, max_tokens=64)
    assert response.status_code == 200
    events, saw_done = parse_sse(response.text)
    assert saw_done
    content = "".join(
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event.get("choices")
    )
    assert content == "partial output"
    errors = [event["error"] for event in events if "error" in event]
    assert len(errors) == 1
    assert errors[0]["code"] == "stream_interrupted"
    assert "not restarted" in errors[0]["message"]
    # No finish chunk was produced for the interrupted stream.
    assert not any(
        event.get("choices") and event["choices"][0].get("finish_reason") for event in events
    )
    assert primary.stream_calls == 1
    assert secondary.stream_calls == 0

    usage = await harness.usage(team["team_id"])
    assert usage["budget"]["reserved"] == 0
    assert usage["budget"]["spent"] > 0
    recent = usage["recent_usage"][0]
    assert recent["status"] == "error"
    assert recent["error_code"] == "stream_interrupted"
    assert recent["usage_source"] == "estimated"
    assert recent["input_tokens"] > 0
    assert recent["output_tokens"] > 0
    assert recent["total_tokens"] == recent["input_tokens"] + recent["output_tokens"]
    assert usage["budget"]["spent"] == recent["total_tokens"]
    record = await latest_usage_record(harness)
    assert record.attempts == 1
    assert record.fallback_trail == []
    assert record.finish_reason is None


@pytest.mark.integration
async def test_streaming_ambiguous_open_failure_is_not_failed_over(harness: Harness) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    primary.queue_stream(
        StreamScript(error=provider_error(ProviderErrorKind.READ_TIMEOUT))
    )
    response = await harness.chat(team["headers"], stream=True)
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "upstream_timeout"
    assert primary.stream_calls == 1
    assert secondary.stream_calls == 0
    usage = await harness.usage(team["team_id"])
    assert usage["recent_usage"][0]["usage_source"] == "estimated"
    assert usage["budget"]["spent"] == usage["usage"]["input_tokens"] > 0


@pytest.mark.integration
async def test_streaming_idle_timeout_midstream_emits_error_without_fallback(
    harness_factory,
) -> None:
    harness: Harness = await harness_factory(
        settings_overrides={"stream_idle_timeout_seconds": 0.05, "request_deadline_seconds": 2.0}
    )
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    primary.queue_stream(
        StreamScript(
            chunks=[StreamChunk(delta="first"), StreamChunk(delta="never")],
            chunk_delay=0.25,
        )
    )
    response = await harness.chat(team["headers"], stream=True)
    assert response.status_code == 200
    events, saw_done = parse_sse(response.text)
    assert saw_done
    content = "".join(
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event.get("choices")
    )
    assert content == "first"
    errors = [event["error"] for event in events if "error" in event]
    assert errors and errors[0]["code"] == "stream_interrupted"
    assert primary.stream_calls == 1
    assert secondary.stream_calls == 0
    usage = await harness.usage(team["team_id"])
    assert usage["recent_usage"][0]["error_code"] == "stream_interrupted"
    assert usage["recent_usage"][0]["usage_source"] == "estimated"


@pytest.mark.integration
async def test_streaming_without_finish_reason_is_treated_as_interrupted(harness: Harness) -> None:
    team = await harness.create_team()
    harness.mocks["ollama-primary"].queue_stream(
        StreamScript(chunks=[StreamChunk(delta="no finish")])
    )
    response = await harness.chat(team["headers"], stream=True)
    assert response.status_code == 200
    events, saw_done = parse_sse(response.text)
    assert saw_done
    assert any("error" in event and event["error"]["code"] == "stream_interrupted" for event in events)
    usage = await harness.usage(team["team_id"])
    assert usage["recent_usage"][0]["usage_source"] == "estimated"
    assert usage["recent_usage"][0]["output_tokens"] > 0


@pytest.mark.integration
async def test_streaming_client_disconnect_records_estimated_partial_usage(harness: Harness) -> None:
    team = await harness.create_team()
    primary = harness.mocks["ollama-primary"]
    secondary = harness.mocks["ollama-secondary"]
    team_context = await harness.container.auth.authenticate(team["headers"]["Authorization"])
    request = ChatCompletionRequest.model_validate(harness.payload(stream=True, max_tokens=64))
    generator, headers = await harness.container.chat.stream(team_context, request)
    assert "X-RateLimit-Remaining-Requests" in headers
    first_event = await anext(generator)
    assert "hello " in first_event
    await generator.aclose()

    assert primary.stream_calls == 1
    assert secondary.stream_calls == 0
    usage = await harness.usage(team["team_id"])
    recent = usage["recent_usage"][0]
    assert recent["status"] == "client_disconnected"
    assert recent["error_code"] == "client_disconnected"
    assert recent["usage_source"] == "estimated"
    assert recent["input_tokens"] > 0
    assert recent["output_tokens"] > 0
    assert usage["budget"]["reserved"] == 0
    assert usage["budget"]["spent"] == recent["total_tokens"]
    record = await latest_usage_record(harness)
    assert record.status == "client_disconnected"
    reservation = await latest_reservation(harness)
    assert reservation.status == "reconciled"
    assert reservation.actual_tokens == recent["total_tokens"]
