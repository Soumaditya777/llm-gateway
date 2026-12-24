"""Prometheus metrics with bounded labels.

Label rules:
* ``team_id`` only ever receives IDs of teams present in PostgreSQL ("anonymous"
  for unauthenticated requests).
* ``model`` in request/token metrics is a logical model validated against the
  configured catalog, otherwise "unknown". In provider-health/error metrics
  ``model`` is the configured provider-side model.
* ``provider`` is a configured provider name or "none".
* Error/fallback reasons and statuses come from closed enums.
"""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Gauge, Histogram, generate_latest

CIRCUIT_STATE_CODES = {"closed": 0, "half_open": 1, "open": 2}

_DURATION_BUCKETS = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    20.0,
    30.0,
    60.0,
    120.0,
    300.0,
)


class GatewayMetrics:
    def __init__(self) -> None:
        self.requests_total = Counter(
            "llm_gateway_requests_total",
            "Chat completion requests by team, model, provider, status and streaming flag.",
            ["team_id", "model", "provider", "status", "streaming"],
        )
        self.request_duration_seconds = Histogram(
            "llm_gateway_request_duration_seconds",
            "End-to-end chat completion duration in seconds (inference outcomes).",
            ["team_id", "provider", "model", "streaming"],
            buckets=_DURATION_BUCKETS,
        )
        self.input_tokens_total = Counter(
            "llm_gateway_input_tokens_total",
            "Input tokens consumed, by team/provider/model.",
            ["team_id", "provider", "model"],
        )
        self.output_tokens_total = Counter(
            "llm_gateway_output_tokens_total",
            "Output tokens consumed, by team/provider/model.",
            ["team_id", "provider", "model"],
        )
        self.budget_remaining = Gauge(
            "llm_gateway_budget_remaining",
            "Remaining monthly token budget for a team (limit - spent - reserved).",
            ["team_id"],
        )
        self.budget_utilization = Gauge(
            "llm_gateway_budget_utilization",
            "Monthly team budget utilization as a percentage (0-100).",
            ["team_id"],
        )
        self.budget_reserved = Gauge(
            "llm_gateway_budget_reserved",
            "Tokens currently reserved by in-flight requests for a team.",
            ["team_id"],
        )
        self.budget_exceeded_total = Counter(
            "llm_gateway_budget_exceeded_total",
            "Requests rejected because the monthly team token budget was exhausted.",
            ["team_id"],
        )
        self.rate_limit_exceeded_total = Counter(
            "llm_gateway_rate_limit_exceeded_total",
            "Requests rejected by the distributed rate limiter.",
            ["team_id", "scope"],
        )
        self.provider_errors_total = Counter(
            "llm_gateway_provider_errors_total",
            "Provider attempt errors, bounded by provider/model and closed error type.",
            ["provider", "model", "error_type", "retryable"],
        )
        self.provider_retries_total = Counter(
            "llm_gateway_provider_retries_total",
            "Retries against the same provider/model target.",
            ["provider", "model", "reason"],
        )
        self.fallback_total = Counter(
            "llm_gateway_fallback_total",
            "Fallback transitions between provider/model targets.",
            ["from_provider", "to_provider", "reason"],
        )
        self.fallback_exhausted_total = Counter(
            "llm_gateway_fallback_exhausted_total",
            "Requests where all provider candidates (including fallbacks) were exhausted.",
            ["provider", "reason"],
        )
        self.circuit_breaker_state = Gauge(
            "llm_gateway_circuit_breaker_state",
            "Circuit breaker state per provider/model: 0=closed, 1=half_open, 2=open.",
            ["provider", "model"],
        )
        self.provider_health = Gauge(
            "llm_gateway_provider_health",
            "Last known provider health: 1=healthy, 0=unhealthy.",
            ["provider"],
        )

    # -- helpers ---------------------------------------------------------
    def record_request(
        self,
        *,
        team_id: str,
        model: str,
        provider: str,
        status: str,
        streaming: bool,
    ) -> None:
        self.requests_total.labels(
            team_id=team_id, model=model, provider=provider, status=status, streaming=str(streaming).lower()
        ).inc()

    def observe_duration(
        self, *, team_id: str, provider: str, model: str, streaming: bool, seconds: float
    ) -> None:
        self.request_duration_seconds.labels(
            team_id=team_id, provider=provider, model=model, streaming=str(streaming).lower()
        ).observe(max(0.0, seconds))

    def record_tokens(
        self, *, team_id: str, provider: str, model: str, input_tokens: int, output_tokens: int
    ) -> None:
        if input_tokens:
            self.input_tokens_total.labels(team_id=team_id, provider=provider, model=model).inc(
                input_tokens
            )
        if output_tokens:
            self.output_tokens_total.labels(team_id=team_id, provider=provider, model=model).inc(
                output_tokens
            )

    def set_budget(
        self, *, team_id: str, limit: int, spent: int, reserved: int
    ) -> None:
        remaining = limit - spent - reserved
        self.budget_remaining.labels(team_id=team_id).set(max(0, remaining))
        self.budget_reserved.labels(team_id=team_id).set(max(0, reserved))
        utilization = (spent / limit * 100.0) if limit > 0 else (100.0 if spent > 0 else 0.0)
        self.budget_utilization.labels(team_id=team_id).set(min(100.0, max(0.0, utilization)))

    def set_circuit_state(self, *, provider: str, model: str, state: str) -> None:
        self.circuit_breaker_state.labels(provider=provider, model=model).set(
            CIRCUIT_STATE_CODES.get(state, 0)
        )

    def render(self) -> bytes:
        return generate_latest(REGISTRY)


metrics = GatewayMetrics()
CONTENT_TYPE = CONTENT_TYPE_LATEST
