"""Request-scoped context variables used for correlated logs and traces."""

from __future__ import annotations

from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
team_id_var: ContextVar[str] = ContextVar("team_id", default="-")
gateway_provider_var: ContextVar[str] = ContextVar("gateway_provider", default="-")
gateway_model_var: ContextVar[str] = ContextVar("gateway_model", default="-")
