"""Pure ASGI request-id + access-log middleware (never logs credentials/bodies)."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid

from app.core.context import gateway_model_var, gateway_provider_var, request_id_var, team_id_var
from app.core.security import sanitize_text

logger = logging.getLogger("app.access")

_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestContextMiddleware:
    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = ""
        for raw_name, raw_value in scope.get("headers", []):
            if raw_name.lower() == b"x-request-id":
                incoming = raw_value.decode("latin-1")
                break
        request_id = incoming if _SAFE_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        request_token = request_id_var.set(request_id)
        team_token = team_id_var.set("-")
        provider_token = gateway_provider_var.set("-")
        model_token = gateway_model_var.set("-")
        state = scope.get("state")
        if not isinstance(state, dict):
            state = {}
            scope["state"] = state
        state["request_id"] = request_id

        method = scope.get("method", "GET")
        path = scope.get("path", "/")
        status_code = 500
        started = time.perf_counter()

        async def send_wrapper(message) -> None:  # type: ignore[no-untyped-def]
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "http_request",
                extra={
                    "http_method": method,
                    "http_path": path,
                    "http_status": status_code,
                    "duration_ms": round(duration_ms, 2),
                    "team_id": team_id_var.get(),
                    "provider": gateway_provider_var.get(),
                    "model": gateway_model_var.get(),
                },
            )
            team_id_var.reset(team_token)
            gateway_provider_var.reset(provider_token)
            gateway_model_var.reset(model_token)
            request_id_var.reset(request_token)


class SecurityHeadersMiddleware:
    """Adds conservative security headers; does not log or alter bodies."""

    def __init__(self, app) -> None:  # type: ignore[no-untyped-def]
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message) -> None:  # type: ignore[no-untyped-def]
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {name.lower() for name, _ in headers}
                for name, value in (
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                ):
                    if name not in existing:
                        headers.append((name, value))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_wrapper)


def safe_json(payload: dict) -> str:
    return json.dumps(payload, separators=(",", ":"), default=str)


def safe_text(value: str | None) -> str:
    return sanitize_text(value, limit=200)
