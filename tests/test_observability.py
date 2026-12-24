"""Health endpoints, Prometheus exposition and structured request metadata tests."""

from __future__ import annotations

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import REGISTRY

from tests.conftest import Harness
from tests.mocks import ok_chat, provider_error

REQUIRED_METRICS = (
    "llm_gateway_requests_total",
    "llm_gateway_request_duration_seconds",
    "llm_gateway_input_tokens_total",
    "llm_gateway_output_tokens_total",
    "llm_gateway_budget_remaining",
    "llm_gateway_rate_limit_exceeded_total",
    "llm_gateway_provider_errors_total",
    "llm_gateway_fallback_total",
    "llm_gateway_circuit_breaker_state",
)


@pytest.mark.integration
async def test_health_and_provider_health(harness: Harness) -> None:
    health = await harness.client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["version"] == "1.0.0"
    assert body["checks"] == {"database": "ok", "redis": "ok"}

    providers = await harness.client.get("/health/providers")
    assert providers.status_code == 200
    payload = providers.json()
    assert payload["status"] == "ok"
    names = [item["provider"] for item in payload["providers"]]
    assert names == ["ollama-primary", "ollama-secondary"]
    assert all(item["status"] == "unknown" for item in payload["providers"])

    harness.container.health.report_success("ollama-primary")
    harness.container.health.report_failure("ollama-secondary", "connection_error")
    providers = (await harness.client.get("/health/providers")).json()
    assert providers["providers"][0]["healthy"] is True
    assert providers["providers"][0]["status"] == "healthy"
    assert providers["providers"][1]["healthy"] is False
    assert providers["providers"][1]["error"] == "connection_error"


@pytest.mark.integration
async def test_metrics_endpoint_exposes_all_required_metrics(harness: Harness) -> None:
    team = await harness.create_team("metrics-team", rpm=100, tpm=100_000)
    response = await harness.chat(team["headers"])
    assert response.status_code == 200

    metrics = await harness.client.get("/metrics")
    assert metrics.status_code == 200
    assert metrics.headers["content-type"].startswith("text/plain")
    text = metrics.text
    for metric in REQUIRED_METRICS:
        assert metric in text, metric

    team_id = team["team_id"]
    requests = REGISTRY.get_sample_value(
        "llm_gateway_requests_total",
        {
            "team_id": team_id,
            "model": "llama3.2:1b",
            "provider": "ollama-primary",
            "status": "success",
            "streaming": "false",
        },
    )
    assert requests == 1.0
    assert (
        REGISTRY.get_sample_value(
            "llm_gateway_input_tokens_total",
            {"team_id": team_id, "provider": "ollama-primary", "model": "llama3.2:1b"},
        )
        == 5.0
    )
    assert (
        REGISTRY.get_sample_value(
            "llm_gateway_output_tokens_total",
            {"team_id": team_id, "provider": "ollama-primary", "model": "llama3.2:1b"},
        )
        == 3.0
    )
    assert (
        REGISTRY.get_sample_value("llm_gateway_budget_remaining", {"team_id": team_id})
        == 100_000 - 8
    )
    assert (
        REGISTRY.get_sample_value(
            "llm_gateway_request_duration_seconds_count",
            {
                "team_id": team_id,
                "provider": "ollama-primary",
                "model": "llama3.2:1b",
                "streaming": "false",
            },
        )
        == 1.0
    )

    # Error/fallback/breaker metrics populate with bounded label values.
    fallback_labels = {
        "from_provider": "ollama-primary",
        "to_provider": "ollama-secondary",
        "reason": "provider_5xx",
    }
    error_labels = {
        "provider": "ollama-primary",
        "model": "llama3.2:1b",
        "error_type": "provider_5xx",
        "retryable": "true",
    }
    fallback_before = REGISTRY.get_sample_value("llm_gateway_fallback_total", fallback_labels) or 0.0
    error_before = REGISTRY.get_sample_value("llm_gateway_provider_errors_total", error_labels) or 0.0
    primary = harness.mocks["ollama-primary"]
    primary.queue_chat(*(type(ok_chat())(error=provider_error()) for _ in range(3)))
    failed = await harness.chat(team["headers"])
    assert failed.status_code == 200  # fell back to secondary
    assert (
        REGISTRY.get_sample_value("llm_gateway_fallback_total", fallback_labels)
        == fallback_before + 1
    )
    assert (
        REGISTRY.get_sample_value("llm_gateway_provider_errors_total", error_labels)
        == error_before + 3
    )
    assert (
        REGISTRY.get_sample_value(
            "llm_gateway_circuit_breaker_state",
            {"provider": "ollama-primary", "model": "llama3.2:1b"},
        )
        == 2.0
    )

    # Bounded label hygiene: raw prompts and API keys must never become labels.
    assert team["api_key"] not in text
    assert "Hello there" not in text


@pytest.mark.integration
async def test_security_headers_and_request_id_on_all_responses(harness: Harness) -> None:
    for path in ("/health", "/v1/does-not-exist", "/metrics"):
        response = await harness.client.get(path)
        assert response.headers["x-request-id"]
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["referrer-policy"] == "no-referrer"


@pytest.mark.integration
async def test_manual_spans_cover_chat_pipeline(harness: Harness) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    team = await harness.create_team("tracing-team")
    response = await harness.chat(team["headers"])
    assert response.status_code == 200

    spans = exporter.get_finished_spans()
    by_name = {}
    for span in spans:
        by_name.setdefault(span.name, []).append(span)
    for expected in (
        "chat.completion",
        "routing.plan",
        "budget.reserve",
        "redis.rate_limit.acquire",
        "circuit_breaker.before_attempt",
        "provider.chat",
        "budget.reconcile",
        "redis.rate_limit.reconcile",
    ):
        assert expected in by_name, f"missing span {expected}; got {sorted(by_name)}"

    chat_span = by_name["chat.completion"][0]
    assert chat_span.attributes["gateway.team_id"] == team["team_id"]
    assert chat_span.attributes["gateway.model"] == "llama3.2:1b"
    assert chat_span.attributes["gateway.streaming"] is False
    assert chat_span.attributes["gateway.request_id"] == response.json()["id"]

    provider_span = by_name["provider.chat"][0]
    assert provider_span.attributes["gateway.provider"] == "ollama-primary"
    assert provider_span.attributes["gateway.provider_model"] == "llama3.2:1b"
    assert provider_span.attributes["gateway.request.success"] is True

    routing_span = by_name["routing.plan"][0]
    assert routing_span.attributes["gateway.routing.strategy"] == "priority"
    assert routing_span.attributes["gateway.routing.policy_source"] == "team_settings"
