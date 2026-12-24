"""Provider abstraction: normalized types, error taxonomy and base adapter."""

from __future__ import annotations

import email.utils
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar

import httpx

from app.core.security import sanitize_text

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Normalized request / response types
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class ChatRequest:
    """Provider-independent chat completion request (model is provider-side)."""

    model: str
    messages: list[ChatMessage]
    max_tokens: int
    temperature: float | None = None
    top_p: float | None = None
    stop: list[str] = field(default_factory=list)
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None


@dataclass(frozen=True)
class Usage:
    """Token usage reported by a provider (None means the field was absent)."""

    input_tokens: int | None
    output_tokens: int | None

    def is_complete(self) -> bool:
        return self.input_tokens is not None and self.output_tokens is not None


@dataclass(frozen=True)
class ChatResult:
    content: str
    finish_reason: str = "stop"
    usage: Usage | None = None


@dataclass(frozen=True)
class StreamChunk:
    """Normalized stream event.

    ``delta`` carries incremental text, ``finish_reason`` is set on the final
    event, and ``usage`` may arrive on any event (typically the last one).
    """

    delta: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None

    def is_meaningful(self) -> bool:
        return bool(self.delta) or self.finish_reason is not None or self.usage is not None


# ---------------------------------------------------------------------------
# Error taxonomy
# ---------------------------------------------------------------------------
class ProviderErrorKind(StrEnum):
    CONNECTION_ERROR = "connection_error"
    CONNECT_TIMEOUT = "connect_timeout"
    READ_TIMEOUT = "read_timeout"
    CONNECTION_LOST = "connection_lost"
    HTTP_5XX = "provider_5xx"
    RATE_LIMITED = "provider_rate_limited"
    AUTH_ERROR = "provider_auth_error"
    MODEL_NOT_FOUND = "model_not_found"
    BAD_REQUEST = "provider_bad_request"
    INVALID_RESPONSE = "invalid_provider_response"
    UNSUPPORTED = "unsupported_operation"
    DEADLINE_EXCEEDED = "deadline_exceeded"


@dataclass(frozen=True)
class ErrorPolicy:
    """Reliability policy for a provider error class.

    same_target_retry: may retry the same provider/model after backoff.
    allow_fallback:    may try the next candidate (provider/model).
    ambiguous:         the provider may have executed the request; never retry
                       or fall back automatically (prevents duplicate inference).
    counts_failure:    contributes to the circuit breaker failure count.
    health_failure:    marks the whole provider unhealthy for health-aware routing.
    """

    same_target_retry: bool
    allow_fallback: bool
    ambiguous: bool
    counts_failure: bool
    health_failure: bool

    @property
    def retryable(self) -> bool:
        return self.same_target_retry or self.allow_fallback


_POLICIES: dict[ProviderErrorKind, ErrorPolicy] = {
    ProviderErrorKind.CONNECTION_ERROR: ErrorPolicy(True, True, False, True, True),
    ProviderErrorKind.CONNECT_TIMEOUT: ErrorPolicy(True, True, False, True, True),
    # A read timeout happens after the request was sent: retrying could duplicate inference.
    ProviderErrorKind.READ_TIMEOUT: ErrorPolicy(False, False, True, True, True),
    ProviderErrorKind.CONNECTION_LOST: ErrorPolicy(False, False, True, True, True),
    ProviderErrorKind.HTTP_5XX: ErrorPolicy(True, True, False, True, True),
    ProviderErrorKind.RATE_LIMITED: ErrorPolicy(True, True, False, True, True),
    ProviderErrorKind.AUTH_ERROR: ErrorPolicy(False, True, False, True, False),
    ProviderErrorKind.MODEL_NOT_FOUND: ErrorPolicy(False, True, False, True, False),
    ProviderErrorKind.BAD_REQUEST: ErrorPolicy(False, False, False, False, False),
    ProviderErrorKind.INVALID_RESPONSE: ErrorPolicy(False, False, True, True, True),
    ProviderErrorKind.UNSUPPORTED: ErrorPolicy(False, False, False, False, False),
    ProviderErrorKind.DEADLINE_EXCEEDED: ErrorPolicy(False, False, False, False, False),
}

_GATEWAY_MAPPING: dict[ProviderErrorKind, tuple[int, str, str]] = {
    ProviderErrorKind.CONNECTION_ERROR: (503, "provider_unavailable", "server_error"),
    ProviderErrorKind.CONNECT_TIMEOUT: (503, "provider_unavailable", "server_error"),
    ProviderErrorKind.READ_TIMEOUT: (504, "upstream_timeout", "server_error"),
    ProviderErrorKind.CONNECTION_LOST: (504, "upstream_timeout", "server_error"),
    ProviderErrorKind.HTTP_5XX: (503, "provider_unavailable", "server_error"),
    ProviderErrorKind.RATE_LIMITED: (503, "provider_unavailable", "server_error"),
    ProviderErrorKind.AUTH_ERROR: (503, "provider_unavailable", "server_error"),
    ProviderErrorKind.MODEL_NOT_FOUND: (503, "provider_unavailable", "server_error"),
    ProviderErrorKind.BAD_REQUEST: (400, "provider_bad_request", "invalid_request_error"),
    ProviderErrorKind.INVALID_RESPONSE: (502, "provider_bad_response", "server_error"),
    ProviderErrorKind.UNSUPPORTED: (503, "provider_unavailable", "server_error"),
    ProviderErrorKind.DEADLINE_EXCEEDED: (504, "deadline_exceeded", "server_error"),
}


class ProviderError(Exception):
    """Normalized provider failure. Message is sanitized before construction."""

    def __init__(
        self,
        kind: ProviderErrorKind,
        message: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = sanitize_text(message, limit=400)
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds

    @property
    def policy(self) -> ErrorPolicy:
        return _POLICIES[self.kind]

    @property
    def reason(self) -> str:
        return self.kind.value

    @property
    def gateway_http_status(self) -> int:
        return _GATEWAY_MAPPING[self.kind][0]

    @property
    def gateway_code(self) -> str:
        return _GATEWAY_MAPPING[self.kind][1]

    @property
    def gateway_error_type(self) -> str:
        return _GATEWAY_MAPPING[self.kind][2]

    def __repr__(self) -> str:  # keep repr free of raw provider bodies
        return (
            f"ProviderError(kind={self.kind.value!r}, provider={self.provider!r}, "
            f"model={self.model!r}, status_code={self.status_code!r})"
        )


def parse_retry_after(value: str | None) -> float | None:
    """Parse Retry-After as delta-seconds or HTTP-date; return seconds or None."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max(0.0, (dt - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError):
        return None


def http_status_error(
    status_code: int,
    body_text: str,
    *,
    provider: str,
    model: str | None,
    extract_message: Callable[[str], str | None] | None = None,
    retry_after: str | None = None,
) -> ProviderError:
    """Map an HTTP error response from a provider into the normalized taxonomy."""
    message = None
    if extract_message is not None:
        try:
            message = extract_message(body_text)
        except Exception:  # malformed body must not mask the status code
            message = None
    if not message:
        message = f"Provider returned HTTP {status_code}"

    retry_after_s = parse_retry_after(retry_after)
    if status_code in (401, 403):
        kind = ProviderErrorKind.AUTH_ERROR
    elif status_code == 404:
        kind = ProviderErrorKind.MODEL_NOT_FOUND
    elif status_code == 408:
        kind = ProviderErrorKind.READ_TIMEOUT
    elif status_code == 429:
        kind = ProviderErrorKind.RATE_LIMITED
    elif 500 <= status_code <= 599:
        kind = ProviderErrorKind.HTTP_5XX
    elif 400 <= status_code <= 499:
        kind = ProviderErrorKind.BAD_REQUEST
    else:
        kind = ProviderErrorKind.HTTP_5XX
    return ProviderError(
        kind,
        message,
        provider=provider,
        model=model,
        status_code=status_code,
        retry_after_seconds=retry_after_s,
    )


def map_httpx_error(exc: BaseException, *, provider: str, model: str | None) -> ProviderError:
    """Classify httpx transport exceptions. Read-path failures are ambiguous."""
    if isinstance(exc, httpx.ConnectTimeout):
        return ProviderError(
            ProviderErrorKind.CONNECT_TIMEOUT,
            "Timed out connecting to provider",
            provider=provider,
            model=model,
        )
    if isinstance(exc, (httpx.PoolTimeout, httpx.ConnectError)):
        return ProviderError(
            ProviderErrorKind.CONNECTION_ERROR,
            "Could not connect to provider",
            provider=provider,
            model=model,
        )
    if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout)):
        return ProviderError(
            ProviderErrorKind.READ_TIMEOUT,
            "Timed out waiting for provider response",
            provider=provider,
            model=model,
        )
    if isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)):
        return ProviderError(
            ProviderErrorKind.CONNECTION_LOST,
            "Connection to provider was interrupted",
            provider=provider,
            model=model,
        )
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError(
            ProviderErrorKind.READ_TIMEOUT,
            "Provider request timed out",
            provider=provider,
            model=model,
        )
    if isinstance(exc, httpx.HTTPError):
        return ProviderError(
            ProviderErrorKind.CONNECTION_ERROR,
            "Provider transport error",
            provider=provider,
            model=model,
        )
    return ProviderError(
        ProviderErrorKind.INVALID_RESPONSE,
        "Unexpected provider client failure",
        provider=provider,
        model=model,
    )


# ---------------------------------------------------------------------------
# Adapter interface
# ---------------------------------------------------------------------------
class ProviderAdapter(ABC):
    """Provider-independent interface implemented by every provider adapter."""

    provider_type: ClassVar[str] = "base"
    name: str

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResult:
        """Execute a non-streaming chat completion."""

    @abstractmethod
    def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """Return an async iterator of normalized streaming chunks.

        Implementations are async generators; HTTP errors are raised on the
        first iteration step so the orchestrator can fail over safely.
        """

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True when the provider is reachable, otherwise raise/false."""

    @abstractmethod
    async def list_models(self) -> list[str]:
        """Return provider-side model identifiers."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook, not every adapter has resources
        """Release network resources (optional)."""


class BaseHTTPProvider(ProviderAdapter):
    """Shared httpx client setup for HTTP-based provider adapters."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str | None,
        config: dict[str, Any] | None,
        connect_timeout: float,
        read_timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or None
        self.config = dict(config or {})
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=connect_timeout, read=read_timeout, write=read_timeout, pool=connect_timeout
            ),
            transport=transport,
            headers=headers or {},
            follow_redirects=False,
        )

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    async def aclose(self) -> None:
        await self._client.aclose()

    def _http_error(
        self,
        response: httpx.Response,
        body_text: str,
        *,
        model: str | None,
        extract_message: Callable[[str], str | None] | None = None,
    ) -> ProviderError:
        return http_status_error(
            response.status_code,
            body_text,
            provider=self.name,
            model=model,
            extract_message=extract_message,
            retry_after=response.headers.get("retry-after"),
        )
