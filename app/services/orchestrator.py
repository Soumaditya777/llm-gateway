"""Inference orchestration: retries, fallback, circuit breaking and streaming commit.

Key policies
------------
* Retryable, non-ambiguous errors (connect errors/timeouts, HTTP 5xx/429, auth
  or model errors) retry the same target with exponential backoff + jitter and
  then fall back through the ordered candidate list.
* Ambiguous failures (read timeout / connection lost / invalid response after
  the request was sent) are NEVER retried or failed over automatically, to
  avoid duplicate inference. Non-retryable 4xx validation errors are returned
  directly without fallback.
* For streaming, fallback is allowed only until the first meaningful chunk is
  received from a provider. Once committed, a mid-stream failure is surfaced to
  the client and never restarted.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace as otel_trace

from app.core.config import Settings
from app.core.errors import CircuitOpenError, GatewayError, ProviderUnavailableError
from app.core.metrics import metrics
from app.core.tracing import get_tracer
from app.providers.base import (
    ChatRequest,
    ChatResult,
    ProviderError,
    ProviderErrorKind,
    StreamChunk,
)
from app.providers.registry import ProviderRegistry
from app.services.circuit_breaker import CircuitBreaker
from app.services.health_monitor import HealthMonitor
from app.services.routing import RouteCandidate, RoutePlan

logger = logging.getLogger(__name__)


class InferenceError(GatewayError):
    """Terminal inference failure carrying attempt metadata for usage records."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        error_type: str,
        code: str,
        trail: list[dict[str, Any]],
        attempts: int,
        ambiguous: bool,
        last_error_kind: str | None,
        provider: str | None = None,
        provider_model: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_type=error_type,
            code=code,
            headers=headers,
        )
        self.trail = trail
        self.attempts = attempts
        self.ambiguous = ambiguous
        self.last_error_kind = last_error_kind
        self.provider = provider
        self.provider_model = provider_model
        self.fallback_count = sum(1 for entry in trail if entry.get("event") == "fallback")


@dataclass
class OpenedStream:
    first_chunk: StreamChunk
    agen: AsyncIterator[StreamChunk]
    provider: str
    provider_model: str
    logical_model: str
    attempts: int
    trail: list[dict[str, Any]]
    fallback_count: int
    circuit_state: str


@dataclass(frozen=True)
class CompletionOutcome:
    result: ChatResult
    provider: str
    provider_model: str
    logical_model: str
    attempts: int
    trail: list[dict[str, Any]]
    fallback_count: int


class InferenceOrchestrator:
    def __init__(
        self,
        settings: Settings,
        registry: ProviderRegistry,
        breaker: CircuitBreaker,
        health: HealthMonitor,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._breaker = breaker
        self._health = health
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._clock = clock

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    def _retry_delay(self, retry_index: int) -> float:
        base = self._settings.retry_backoff_base_seconds
        max_delay = self._settings.retry_backoff_max_seconds
        if base <= 0 or max_delay <= 0:
            return 0.0
        cap = min(max_delay, base * (2**retry_index))
        return float(self._rng.uniform(0, cap))

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(UTC).isoformat()

    @staticmethod
    async def _next_meaningful(agen: AsyncIterator[StreamChunk]) -> StreamChunk:
        while True:
            chunk = await anext(agen)
            if chunk.is_meaningful():
                return chunk

    @staticmethod
    async def _safe_aclose(agen: AsyncIterator[StreamChunk]) -> None:
        aclose = getattr(agen, "aclose", None)
        if aclose is None:
            return
        try:
            await aclose()
        except Exception:
            logger.debug("stream_generator_close_failed", exc_info=True)

    def _deadline_error(
        self, plan: RoutePlan, trail: list[dict[str, Any]], attempts: int
    ) -> InferenceError:
        error = ProviderError(
            ProviderErrorKind.DEADLINE_EXCEEDED,
            "Request deadline exceeded before an upstream attempt could complete",
        )
        return self._final_error(error, None, trail, attempts, plan)

    def _final_error(
        self,
        error: ProviderError,
        cand: RouteCandidate | None,
        trail: list[dict[str, Any]],
        attempts: int,
        plan: RoutePlan,
    ) -> InferenceError:
        policy = error.policy
        headers: dict[str, str] = {}
        if error.kind == ProviderErrorKind.BAD_REQUEST:
            return InferenceError(
                error.message or "The provider rejected the request as invalid.",
                status_code=400,
                error_type="invalid_request_error",
                code=error.gateway_code,
                trail=trail,
                attempts=attempts,
                ambiguous=False,
                last_error_kind=error.reason,
                provider=cand.provider_name if cand else None,
                provider_model=cand.provider_model if cand else None,
            )
        if error.kind == ProviderErrorKind.DEADLINE_EXCEEDED:
            return InferenceError(
                "The request deadline was exceeded before an upstream attempt could complete.",
                status_code=504,
                error_type="server_error",
                code="deadline_exceeded",
                trail=trail,
                attempts=attempts,
                ambiguous=False,
                last_error_kind=error.reason,
            )
        if policy.ambiguous:
            if error.kind == ProviderErrorKind.INVALID_RESPONSE:
                status_code = 502
                code = "provider_bad_response"
                message = (
                    "The provider returned an invalid response; the request was not retried "
                    "automatically to avoid duplicate inference."
                )
            else:
                status_code = 504
                code = "upstream_timeout"
                message = (
                    "The provider response could not be confirmed (timeout or connection loss); "
                    "the request was not retried automatically to avoid duplicate inference."
                )
            return InferenceError(
                message,
                status_code=status_code,
                error_type="server_error",
                code=code,
                trail=trail,
                attempts=attempts,
                ambiguous=True,
                last_error_kind=error.reason,
                provider=cand.provider_name if cand else None,
                provider_model=cand.provider_model if cand else None,
                headers=headers,
            )
        if error.retry_after_seconds and error.kind in (
            ProviderErrorKind.RATE_LIMITED,
            ProviderErrorKind.HTTP_5XX,
        ):
            headers["Retry-After"] = str(max(1, math.ceil(error.retry_after_seconds)))
        return InferenceError(
            f"All provider attempts failed for model '{plan.logical_model}' "
            f"(last error: {error.reason}).",
            status_code=503,
            error_type="server_error",
            code="provider_unavailable",
            trail=trail,
            attempts=attempts,
            ambiguous=False,
            last_error_kind=error.reason,
            provider=cand.provider_name if cand else None,
            provider_model=cand.provider_model if cand else None,
            headers=headers,
        )

    async def _handle_attempt_error(
        self,
        plan: RoutePlan,
        cand: RouteCandidate,
        error: ProviderError,
        attempts: int,
        retry_index: int,
        remaining: float,
    ) -> tuple[str, float]:
        policy = error.policy
        metrics.provider_errors_total.labels(
            provider=cand.provider_name,
            model=cand.provider_model,
            error_type=error.reason,
            retryable="true" if policy.retryable else "false",
        ).inc()
        logger.warning(
            "provider_attempt_failed",
            extra={
                "model": plan.logical_model,
                "provider": cand.provider_name,
                "provider_model": cand.provider_model,
                "attempt": attempts,
                "error_type": error.reason,
                "status_code": error.status_code,
                "retryable": policy.retryable,
                "ambiguous": policy.ambiguous,
            },
        )
        if policy.counts_failure:
            await self._breaker.record_failure(cand.provider_name, cand.provider_model)
            if policy.health_failure:
                self._health.report_failure(cand.provider_name, error.reason)
        else:
            await self._breaker.record_neutral(cand.provider_name, cand.provider_model)

        if not policy.allow_fallback:
            return "final", 0.0
        if (
            policy.same_target_retry
            and retry_index < self._settings.provider_max_retries
            and remaining > 0
        ):
            delay = self._retry_delay(retry_index)
            if delay < remaining:
                metrics.provider_retries_total.labels(
                    provider=cand.provider_name,
                    model=cand.provider_model,
                    reason=error.reason,
                ).inc()
                logger.info(
                    "provider_retry_scheduled",
                    extra={
                        "model": plan.logical_model,
                        "provider": cand.provider_name,
                        "provider_model": cand.provider_model,
                        "reason": error.reason,
                        "next_attempt": attempts + 1,
                        "delay_seconds": round(delay, 4),
                    },
                )
                return "retry", delay
        return "next", 0.0

    def _record_fallback(
        self,
        plan: RoutePlan,
        trail: list[dict[str, Any]],
        from_cand: RouteCandidate,
        to_cand: RouteCandidate,
        reason: str,
    ) -> None:
        entry = {
            "event": "fallback",
            "from_provider": from_cand.provider_name,
            "from_provider_model": from_cand.provider_model,
            "to_provider": to_cand.provider_name,
            "to_provider_model": to_cand.provider_model,
            "reason": reason,
            "at": self._now_iso(),
        }
        trail.append(entry)
        metrics.fallback_total.labels(
            from_provider=from_cand.provider_name,
            to_provider=to_cand.provider_name,
            reason=reason,
        ).inc()
        logger.warning(
            "fallback_selected",
            extra={
                "model": plan.logical_model,
                "from_provider": from_cand.provider_name,
                "from_provider_model": from_cand.provider_model,
                "to_provider": to_cand.provider_name,
                "to_provider_model": to_cand.provider_model,
                "reason": reason,
            },
        )
        current = otel_trace.get_current_span()
        if current is not None and current.is_recording():
            current.add_event(
                "fallback.selected",
                {
                    "from_provider": from_cand.provider_name,
                    "from_provider_model": from_cand.provider_model,
                    "to_provider": to_cand.provider_name,
                    "to_provider_model": to_cand.provider_model,
                    "reason": reason,
                },
            )

    def _note_fallback_exhausted(
        self, plan: RoutePlan, from_cand: RouteCandidate, reason: str | None
    ) -> None:
        reason = reason or "unknown"
        metrics.fallback_exhausted_total.labels(provider=from_cand.provider_name, reason=reason).inc()
        logger.warning(
            "fallback_exhausted",
            extra={
                "model": plan.logical_model,
                "provider": from_cand.provider_name,
                "provider_model": from_cand.provider_model,
                "reason": reason,
            },
        )

    async def _skip_circuit(
        self,
        plan: RoutePlan,
        cand: RouteCandidate,
        permit_state: str,
        retry_after: float,
        attempts: int,
    ) -> None:
        logger.info(
            "routing_candidate_skipped",
            extra={
                "model": plan.logical_model,
                "provider": cand.provider_name,
                "provider_model": cand.provider_model,
                "reason": "circuit_open",
                "circuit_state": permit_state,
                "retry_after_seconds": round(retry_after, 3),
                "attempts": attempts,
            },
        )

    # ------------------------------------------------------------------
    # Non-streaming execution
    # ------------------------------------------------------------------
    async def complete(
        self, plan: RoutePlan, request: ChatRequest, *, deadline: float
    ) -> CompletionOutcome:
        loop = asyncio.get_running_loop()
        trail: list[dict[str, Any]] = []
        attempts = 0
        denied_waits: list[float] = []
        last_error: ProviderError | None = None
        last_cand: RouteCandidate | None = None
        pending_from: RouteCandidate | None = None
        pending_reason: str | None = None

        for cand in plan.candidates:
            if deadline - loop.time() <= 0:
                if last_error is not None and last_cand is not None:
                    if pending_from is not None:
                        self._note_fallback_exhausted(plan, pending_from, pending_reason)
                    raise self._final_error(last_error, last_cand, trail, attempts, plan)
                raise self._deadline_error(plan, trail, attempts)

            permit = await self._breaker.before_attempt(cand.provider_name, cand.provider_model)
            if not permit.allowed:
                denied_waits.append(permit.retry_after_seconds)
                await self._skip_circuit(
                    plan, cand, permit.state, permit.retry_after_seconds, attempts
                )
                continue

            if pending_from is not None and pending_reason is not None:
                self._record_fallback(plan, trail, pending_from, cand, pending_reason)
                pending_from = None
                pending_reason = None

            try:
                adapter = self._registry.adapter_for(cand.provider_name)
            except KeyError:
                await self._breaker.record_neutral(cand.provider_name, cand.provider_model)
                last_error = ProviderError(
                    ProviderErrorKind.UNSUPPORTED,
                    "Provider adapter is unavailable",
                    provider=cand.provider_name,
                    model=request.model,
                )
                last_cand = cand
                pending_from = cand
                pending_reason = last_error.reason
                continue

            retry_index = 0
            attempt_request = replace(request, model=cand.provider_model)
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    await self._breaker.record_neutral(cand.provider_name, cand.provider_model)
                    if last_error is not None and last_cand is not None:
                        if pending_from is not None:
                            self._note_fallback_exhausted(plan, pending_from, pending_reason)
                        raise self._final_error(last_error, last_cand, trail, attempts, plan)
                    raise self._deadline_error(plan, trail, attempts)
                attempts += 1
                error: ProviderError | None = None
                result: ChatResult | None = None
                with get_tracer().start_as_current_span("provider.chat") as span:
                    span.set_attribute("gateway.provider", cand.provider_name)
                    span.set_attribute("gateway.provider_model", cand.provider_model)
                    span.set_attribute("gateway.attempt", attempts)
                    try:
                        async with asyncio.timeout(remaining):
                            result = await adapter.chat(attempt_request)
                    except ProviderError as exc:
                        error = exc
                    except TimeoutError:
                        error = ProviderError(
                            ProviderErrorKind.READ_TIMEOUT,
                            "Request deadline exceeded while awaiting provider",
                            provider=cand.provider_name,
                            model=cand.provider_model,
                        )
                    except asyncio.CancelledError:
                        await self._breaker.record_neutral(cand.provider_name, cand.provider_model)
                        raise
                    except Exception:
                        logger.exception(
                            "provider_adapter_unexpected_error",
                            extra={
                                "provider": cand.provider_name,
                                "provider_model": cand.provider_model,
                            },
                        )
                        error = ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "Provider adapter raised an unexpected error",
                            provider=cand.provider_name,
                            model=cand.provider_model,
                        )
                    if error is None and result is not None:
                        await self._breaker.record_success(cand.provider_name, cand.provider_model)
                        self._health.report_success(cand.provider_name)
                        span.set_attribute("gateway.request.success", True)
                        logger.info(
                            "provider_attempt_succeeded",
                            extra={
                                "model": plan.logical_model,
                                "provider": cand.provider_name,
                                "provider_model": cand.provider_model,
                                "attempt": attempts,
                                "streaming": False,
                            },
                        )
                        return CompletionOutcome(
                            result=result,
                            provider=cand.provider_name,
                            provider_model=cand.provider_model,
                            logical_model=plan.logical_model,
                            attempts=attempts,
                            trail=trail,
                            fallback_count=len(trail),
                        )
                    if error is None:
                        error = ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "Provider returned no result",
                            provider=cand.provider_name,
                            model=cand.provider_model,
                        )
                    span.set_attribute("gateway.error_type", error.reason)
                    span.add_event(
                        "provider.attempt.failed",
                        {"error_type": error.reason, "ambiguous": error.policy.ambiguous},
                    )

                last_error = error
                last_cand = cand
                remaining = deadline - loop.time()
                action, delay = await self._handle_attempt_error(
                    plan, cand, error, attempts, retry_index, remaining
                )
                if action == "final":
                    raise self._final_error(error, cand, trail, attempts, plan)
                if action == "retry":
                    retry_index += 1
                    if delay > 0:
                        await self._sleep(delay)
                    continue
                pending_from = cand
                pending_reason = error.reason
                break

        if last_error is not None and last_cand is not None:
            if pending_from is not None:
                self._note_fallback_exhausted(plan, pending_from, pending_reason)
            raise self._final_error(last_error, last_cand, trail, attempts, plan)
        if denied_waits:
            retry_after = min(denied_waits)
            logger.warning(
                "all_candidates_circuit_open",
                extra={"model": plan.logical_model, "candidates": len(plan.candidates)},
            )
            raise CircuitOpenError(
                "All provider candidates are temporarily unavailable (circuit open).",
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
                trail=trail,
                attempts=0,
            )
        raise ProviderUnavailableError(
            "No provider candidates are available for this model.",
            code="no_available_provider",
            trail=trail,
            attempts=0,
        )

    # ------------------------------------------------------------------
    # Streaming execution (commit after first meaningful chunk)
    # ------------------------------------------------------------------
    async def open_stream(
        self, plan: RoutePlan, request: ChatRequest, *, deadline: float
    ) -> OpenedStream:
        loop = asyncio.get_running_loop()
        trail: list[dict[str, Any]] = []
        attempts = 0
        denied_waits: list[float] = []
        last_error: ProviderError | None = None
        last_cand: RouteCandidate | None = None
        pending_from: RouteCandidate | None = None
        pending_reason: str | None = None

        for cand in plan.candidates:
            if deadline - loop.time() <= 0:
                if last_error is not None and last_cand is not None:
                    if pending_from is not None:
                        self._note_fallback_exhausted(plan, pending_from, pending_reason)
                    raise self._final_error(last_error, last_cand, trail, attempts, plan)
                raise self._deadline_error(plan, trail, attempts)

            permit = await self._breaker.before_attempt(cand.provider_name, cand.provider_model)
            if not permit.allowed:
                denied_waits.append(permit.retry_after_seconds)
                await self._skip_circuit(
                    plan, cand, permit.state, permit.retry_after_seconds, attempts
                )
                continue

            if pending_from is not None and pending_reason is not None:
                self._record_fallback(plan, trail, pending_from, cand, pending_reason)
                pending_from = None
                pending_reason = None

            try:
                adapter = self._registry.adapter_for(cand.provider_name)
            except KeyError:
                await self._breaker.record_neutral(cand.provider_name, cand.provider_model)
                last_error = ProviderError(
                    ProviderErrorKind.UNSUPPORTED,
                    "Provider adapter is unavailable",
                    provider=cand.provider_name,
                    model=request.model,
                )
                last_cand = cand
                pending_from = cand
                pending_reason = last_error.reason
                continue

            retry_index = 0
            attempt_request = replace(request, model=cand.provider_model)
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    await self._breaker.record_neutral(cand.provider_name, cand.provider_model)
                    if last_error is not None and last_cand is not None:
                        if pending_from is not None:
                            self._note_fallback_exhausted(plan, pending_from, pending_reason)
                        raise self._final_error(last_error, last_cand, trail, attempts, plan)
                    raise self._deadline_error(plan, trail, attempts)

                attempts += 1
                agen: AsyncIterator[StreamChunk] | None = None
                first_chunk: StreamChunk | None = None
                error: ProviderError | None = None
                with get_tracer().start_as_current_span("provider.stream.open") as span:
                    span.set_attribute("gateway.provider", cand.provider_name)
                    span.set_attribute("gateway.provider_model", cand.provider_model)
                    span.set_attribute("gateway.attempt", attempts)
                    try:
                        async with asyncio.timeout(remaining):
                            agen = adapter.stream_chat(attempt_request)
                            first_chunk = await self._next_meaningful(agen)
                    except ProviderError as exc:
                        error = exc
                    except StopAsyncIteration:
                        error = ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "Provider returned an empty stream",
                            provider=cand.provider_name,
                            model=cand.provider_model,
                        )
                    except TimeoutError:
                        error = ProviderError(
                            ProviderErrorKind.READ_TIMEOUT,
                            "Timed out waiting for the first streamed chunk",
                            provider=cand.provider_name,
                            model=cand.provider_model,
                        )
                    except asyncio.CancelledError:
                        if agen is not None:
                            await self._safe_aclose(agen)
                        await self._breaker.record_neutral(cand.provider_name, cand.provider_model)
                        raise
                    except Exception:
                        logger.exception(
                            "provider_stream_open_unexpected_error",
                            extra={
                                "provider": cand.provider_name,
                                "provider_model": cand.provider_model,
                            },
                        )
                        error = ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "Provider adapter raised an unexpected error while opening the stream",
                            provider=cand.provider_name,
                            model=cand.provider_model,
                        )
                    if error is None and (first_chunk is None or agen is None):
                        error = ProviderError(
                            ProviderErrorKind.INVALID_RESPONSE,
                            "Provider returned an empty stream",
                            provider=cand.provider_name,
                            model=cand.provider_model,
                        )
                    if error is not None:
                        if agen is not None:
                            await self._safe_aclose(agen)
                        span.set_attribute("gateway.error_type", error.reason)
                        span.add_event(
                            "provider.stream.open_failed",
                            {"error_type": error.reason, "ambiguous": error.policy.ambiguous},
                        )

                if error is None and agen is not None and first_chunk is not None:
                    self._health.report_success(cand.provider_name)
                    logger.info(
                        "provider_stream_committed",
                        extra={
                            "model": plan.logical_model,
                            "provider": cand.provider_name,
                            "provider_model": cand.provider_model,
                            "attempt": attempts,
                            "streaming": True,
                        },
                    )
                    return OpenedStream(
                        first_chunk=first_chunk,
                        agen=agen,
                        provider=cand.provider_name,
                        provider_model=cand.provider_model,
                        logical_model=plan.logical_model,
                        attempts=attempts,
                        trail=trail,
                        fallback_count=len(trail),
                        circuit_state=permit.state,
                    )

                assert error is not None
                last_error = error
                last_cand = cand
                remaining = deadline - loop.time()
                action, delay = await self._handle_attempt_error(
                    plan, cand, error, attempts, retry_index, remaining
                )
                if action == "final":
                    raise self._final_error(error, cand, trail, attempts, plan)
                if action == "retry":
                    retry_index += 1
                    if delay > 0:
                        await self._sleep(delay)
                    continue
                pending_from = cand
                pending_reason = error.reason
                break

        if last_error is not None and last_cand is not None:
            if pending_from is not None:
                self._note_fallback_exhausted(plan, pending_from, pending_reason)
            raise self._final_error(last_error, last_cand, trail, attempts, plan)
        if denied_waits:
            retry_after = min(denied_waits)
            raise CircuitOpenError(
                "All provider candidates are temporarily unavailable (circuit open).",
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
                trail=trail,
                attempts=0,
            )
        raise ProviderUnavailableError(
            "No provider candidates are available for this model.",
            code="no_available_provider",
            trail=trail,
            attempts=0,
        )

    async def complete_stream(self, opened: OpenedStream) -> str:
        """Record a successful stream completion (closes a half-open circuit)."""
        state = await self._breaker.record_success(opened.provider, opened.provider_model)
        self._health.report_success(opened.provider)
        return state

    async def fail_stream(self, opened: OpenedStream, error: ProviderError) -> str:
        """Record a mid-stream failure. Never restarts the stream."""
        policy = error.policy
        metrics.provider_errors_total.labels(
            provider=opened.provider,
            model=opened.provider_model,
            error_type=error.reason,
            retryable="true" if policy.retryable else "false",
        ).inc()
        logger.warning(
            "provider_stream_failed",
            extra={
                "model": opened.logical_model,
                "provider": opened.provider,
                "provider_model": opened.provider_model,
                "error_type": error.reason,
                "mid_stream": True,
            },
        )
        if policy.counts_failure:
            state = await self._breaker.record_failure(opened.provider, opened.provider_model)
            if policy.health_failure:
                self._health.report_failure(opened.provider, error.reason)
            return state
        return await self._breaker.record_neutral(opened.provider, opened.provider_model)

    async def neutral_stream(self, opened: OpenedStream) -> str:
        """Record a neutral stream ending (e.g. client disconnect)."""
        return await self._breaker.record_neutral(opened.provider, opened.provider_model)
