"""Structured JSON logging with request correlation and secret redaction."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

from app.core.context import request_id_var, team_id_var
from app.core.security import sanitize_text

_RESERVED = set(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
) | {"message", "asctime", "taskName"}
_SECRET_KEYS = {"api_key", "authorization", "admin_api_key", "password", "secret", "token"}


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON, never including raw prompts/keys."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "request_id": request_id_var.get(),
            "team_id": team_id_var.get(),
        }
        span = trace.get_current_span()
        ctx = span.get_span_context() if span else None
        if ctx and ctx.is_valid:
            payload["trace_id"] = format(ctx.trace_id, "032x")
            payload["span_id"] = format(ctx.span_id, "016x")

        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            if key.lower() in _SECRET_KEYS:
                payload[key] = "[REDACTED]"
                continue
            payload[key] = _json_safe(value)

        if record.exc_info:
            exc_type, exc, _ = record.exc_info
            payload["exception"] = {
                "type": exc_type.__name__ if exc_type else "Exception",
                # Exception messages may contain provider text; sanitise before logging.
                "message": sanitize_text(str(exc), limit=500) if exc else "",
            }
        return json.dumps(payload, default=str, separators=(",", ":"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {
            str(k): ("[REDACTED]" if str(k).lower() in _SECRET_KEYS else _json_safe(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return sanitize_text(str(value), limit=500)


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON handler on the root logger (idempotent)."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    for existing in list(root.handlers):
        if getattr(existing, "_llm_gateway_handler", False):
            root.removeHandler(existing)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._llm_gateway_handler = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    for noisy in ("httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
