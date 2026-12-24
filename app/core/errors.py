"""Gateway-level exceptions mapped to OpenAI-compatible error envelopes."""

from __future__ import annotations

from typing import Any


class GatewayError(Exception):
    """Base error whose fields are safe to return to API clients."""

    status_code: int = 500
    error_type: str = "server_error"
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_type is not None:
            self.error_type = error_type
        if code is not None:
            self.code = code
        self.param = param
        self.headers = headers or {}

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


class AuthenticationError(GatewayError):
    status_code = 401
    error_type = "invalid_request_error"
    code = "invalid_api_key"

    def __init__(self, message: str = "Invalid or missing API key.") -> None:
        super().__init__(message, headers={"WWW-Authenticate": "Bearer"})


class AuthorizationError(GatewayError):
    status_code = 403
    error_type = "invalid_request_error"
    code = "access_denied"


class TeamSuspendedError(AuthorizationError):
    code = "team_suspended"

    def __init__(self) -> None:
        super().__init__("This team account is suspended.")


class AdminAuthenticationError(GatewayError):
    status_code = 401
    error_type = "invalid_request_error"
    code = "admin_unauthorized"

    def __init__(self, message: str = "Invalid or missing admin key.") -> None:
        super().__init__(message)


class AdminDisabledError(GatewayError):
    status_code = 503
    error_type = "server_error"
    code = "admin_disabled"

    def __init__(self) -> None:
        super().__init__("Admin API is disabled because ADMIN_API_KEY is not configured.")


class InvalidRequestError(GatewayError):
    status_code = 400
    error_type = "invalid_request_error"
    code = "invalid_request"


class ModelNotFoundError(GatewayError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "model_not_found"


class ModelAccessDeniedError(GatewayError):
    status_code = 403
    error_type = "invalid_request_error"
    code = "model_not_allowed"


class NotFoundError(GatewayError):
    status_code = 404
    error_type = "invalid_request_error"
    code = "not_found"


class ConflictError(GatewayError):
    status_code = 409
    error_type = "invalid_request_error"
    code = "conflict"


class RateLimitExceededError(GatewayError):
    status_code = 429
    error_type = "rate_limit_error"
    code = "rate_limit_exceeded"

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float,
        headers: dict[str, str] | None = None,
        param: str | None = None,
    ) -> None:
        merged = dict(headers or {})
        merged["Retry-After"] = str(max(1, int(retry_after_seconds + 0.999)))
        super().__init__(
            message,
            code=f"rate_limit_exceeded_{param}" if param else "rate_limit_exceeded",
            param=param,
            headers=merged,
        )
        self.retry_after_seconds = retry_after_seconds
        self.scope = param or "requests"


class BudgetExceededError(GatewayError):
    status_code = 429
    error_type = "insufficient_quota"
    code = "budget_exceeded"

    def __init__(self, *, remaining: int, required: int, period: str) -> None:
        super().__init__(
            (
                f"Monthly token budget exceeded for period {period}: "
                f"request requires {required} tokens but only {max(0, remaining)} remain."
            ),
            param="budget",
        )
        self.remaining = remaining
        self.required = required
        self.period = period


class ProviderUnavailableError(GatewayError):
    status_code = 503
    error_type = "server_error"
    code = "provider_unavailable"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        headers: dict[str, str] | None = None,
        trail: list[dict[str, Any]] | None = None,
        attempts: int = 0,
        ambiguous: bool = False,
    ) -> None:
        super().__init__(message, code=code, headers=headers)
        self.trail = trail or []
        self.attempts = attempts
        self.ambiguous = ambiguous


class CircuitOpenError(ProviderUnavailableError):
    code = "circuit_open"


class UpstreamTimeoutError(GatewayError):
    status_code = 504
    error_type = "server_error"
    code = "upstream_timeout"


class BadUpstreamResponseError(GatewayError):
    status_code = 502
    error_type = "server_error"
    code = "provider_bad_response"


class StorageUnavailableError(GatewayError):
    status_code = 503
    error_type = "server_error"
    code = "storage_unavailable"
