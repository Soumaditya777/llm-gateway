"""Chat request lifecycle: auth -> limits -> budget -> inference -> settlement."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.errors import (
    BudgetExceededError,
    GatewayError,
    InvalidRequestError,
    RateLimitExceededError,
)
from app.core.metrics import metrics
from app.core.security import sanitize_text
from app.core.tracing import get_tracer
from app.providers.base import (
    ChatRequest,
    ChatResult,
    ProviderError,
    ProviderErrorKind,
    Usage,
)
from app.providers.registry import ProviderRegistry
from app.schemas.openai import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    UsageSchema,
)
from app.services.auth import TeamContext
from app.services.budget import BudgetService, current_period
from app.services.orchestrator import InferenceOrchestrator, OpenedStream
from app.services.rate_limiter import RateLimitDecision, RateLimiter
from app.services.routing import RoutePlan, RoutingEngine
from app.services.token_estimator import (
    ActualUsage,
    estimate_input_tokens,
    resolve_usage,
)
from app.services.usage_repository import UsageRepository, UsageSettlement

logger = logging.getLogger(__name__)


@dataclass
class _RequestState:
    request_id: str
    reservation_id: str
    period: str
    created_at: datetime
    expires_at: datetime
    estimated_input_tokens: int
    reserved_tokens: int
    max_tokens: int
    base_request: ChatRequest
    rate_headers: dict[str, str]
    started_monotonic: float
    started_wall: float


def _sse(data: str) -> str:
    return f"data: {data}\n\n"


def _sse_json(payload: dict[str, Any]) -> str:
    return _sse(json.dumps(payload, separators=(",", ":")))


class ChatService:
    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        registry: ProviderRegistry,
        rate_limiter: RateLimiter,
        budget: BudgetService,
        routing: RoutingEngine,
        orchestrator: InferenceOrchestrator,
        usage_repository: UsageRepository,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._registry = registry
        self._rate_limiter = rate_limiter
        self._budget = budget
        self._routing = routing
        self._orchestrator = orchestrator
        self._usage = usage_repository

    # ------------------------------------------------------------------
    # Request setup
    # ------------------------------------------------------------------
    def _model_label(self, logical_model: str) -> str:
        return logical_model if logical_model in self._registry.known_models() else "unknown"

    def _check_model(self, logical_model: str) -> None:
        if logical_model not in self._registry.known_models():
            # Unknown models are rejected before consuming any rate-limit/budget capacity.
            from app.core.errors import ModelNotFoundError

            raise ModelNotFoundError(f"The model '{logical_model}' does not exist.")

    async def _begin(
        self, team: TeamContext, payload: ChatCompletionRequest
    ) -> _RequestState:
        settings = self._settings
        self._check_model(payload.model)
        messages = payload.to_provider_messages()
        try:
            max_tokens = payload.resolved_max_tokens(settings)
        except ValueError as exc:
            raise InvalidRequestError(str(exc), param="max_tokens") from exc

        estimated_input = estimate_input_tokens(messages, settings)
        # Reserve estimated input plus the maximum the request may generate.
        reserved_tokens = max(1, estimated_input + max_tokens)
        started_wall = time.time()
        started_monotonic = time.perf_counter()
        period = current_period()
        now = time.time()

        rate_decision: RateLimitDecision = await self._rate_limiter.acquire(
            team, reserved_tokens, now=now
        )
        if not rate_decision.allowed:
            metrics.rate_limit_exceeded_total.labels(
                team_id=str(team.id), scope=rate_decision.scope
            ).inc()
            metrics.record_request(
                team_id=str(team.id),
                model=self._model_label(payload.model),
                provider="none",
                status="rate_limited",
                streaming=payload.stream,
            )
            if rate_decision.scope == "tokens":
                message = (
                    "Token rate limit exceeded for this team. Retry after the indicated delay."
                )
            elif rate_decision.scope == "both":
                message = "Request and token rate limits exceeded for this team."
            else:
                message = "Request rate limit exceeded for this team."
            raise RateLimitExceededError(
                message,
                retry_after_seconds=rate_decision.retry_after_seconds,
                headers=rate_decision.headers(),
                param=rate_decision.scope if rate_decision.scope != "none" else None,
            )

        reservation_id = str(uuid.uuid4())
        ttl_seconds = settings.effective_reservation_ttl(streaming=payload.stream)
        created_at = datetime.now(UTC)
        expires_at = created_at + timedelta(seconds=ttl_seconds)
        budget_outcome = await self._budget.reserve(
            team_id=team.id,
            period=period,
            reservation_id=reservation_id,
            amount=reserved_tokens,
            budget_limit=team.monthly_token_budget,
            ttl_seconds=ttl_seconds,
            now=now,
        )
        if not budget_outcome.allowed:
            # Budget rejection must not consume rate-limit capacity.
            await self._rate_limiter.reconcile(team, reserved_tokens, 0, now=now)
            if budget_outcome.status == "budget_exceeded":
                metrics.budget_exceeded_total.labels(team_id=str(team.id)).inc()
                metrics.record_request(
                    team_id=str(team.id),
                    model=self._model_label(payload.model),
                    provider="none",
                    status="budget_exceeded",
                    streaming=payload.stream,
                )
                raise BudgetExceededError(
                    remaining=budget_outcome.remaining,
                    required=reserved_tokens,
                    period=period,
                )
            # Duplicate reservation ids or similar transient failures are not expected;
            # surface as unavailable without charging the team.
            raise GatewayError(
                "Budget reservation could not be completed.",
                status_code=503,
                error_type="server_error",
                code="budget_unavailable",
            )

        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        persisted = await self._usage.create_reservation(
            reservation_id=reservation_id,
            team_id=team.id,
            request_id=request_id,
            period=period,
            reserved_tokens=reserved_tokens,
            created_at=created_at,
            expires_at=expires_at,
        )
        del persisted  # best-effort durable audit row; usage settlement retries/logs

        base_request = ChatRequest(
            model=payload.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=payload.temperature,
            top_p=payload.top_p,
            stop=list(payload.stop or []),
            seed=payload.seed,
            presence_penalty=payload.presence_penalty,
            frequency_penalty=payload.frequency_penalty,
        )
        return _RequestState(
            request_id=request_id,
            reservation_id=reservation_id,
            period=period,
            created_at=created_at,
            expires_at=expires_at,
            estimated_input_tokens=estimated_input,
            reserved_tokens=reserved_tokens,
            max_tokens=max_tokens,
            base_request=base_request,
            rate_headers=rate_decision.headers(),
            started_monotonic=started_monotonic,
            started_wall=started_wall,
        )

    def _deadline(self, state: _RequestState) -> float:
        elapsed = time.perf_counter() - state.started_monotonic
        remaining = max(0.001, self._settings.request_deadline_seconds - elapsed)
        return asyncio.get_running_loop().time() + remaining

    # ------------------------------------------------------------------
    # Settlement
    # ------------------------------------------------------------------
    async def _settle(
        self,
        *,
        team: TeamContext,
        payload: ChatCompletionRequest,
        state: _RequestState,
        status: str,
        reservation_status: str,
        actual: ActualUsage,
        provider: str | None,
        provider_model: str | None,
        finish_reason: str | None,
        fallback_trail: list[dict[str, Any]],
        attempts: int,
        streaming: bool,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        completed_at = datetime.now(UTC)
        try:
            if reservation_status == "reconciled":
                await self._budget.reconcile(
                    team_id=team.id,
                    period=state.period,
                    reservation_id=state.reservation_id,
                    actual_tokens=actual.total_tokens,
                    budget_limit=team.monthly_token_budget,
                )
            else:
                await self._budget.release(
                    team_id=team.id,
                    period=state.period,
                    reservation_id=state.reservation_id,
                    budget_limit=team.monthly_token_budget,
                )
        except Exception:
            logger.exception(
                "budget_settlement_failed",
                extra={"team_id": str(team.id), "request_id": state.request_id},
            )
        try:
            await self._rate_limiter.reconcile(team, state.reserved_tokens, actual.total_tokens)
        except Exception:
            logger.exception(
                "rate_limit_reconcile_failed",
                extra={"team_id": str(team.id), "request_id": state.request_id},
            )

        settlement = UsageSettlement(
            request_id=state.request_id,
            team_id=team.id,
            api_key_id=team.api_key_id,
            period=state.period,
            model=payload.model,
            provider=provider,
            provider_model=provider_model,
            status=status,
            error_code=error_code,
            error_message=sanitize_text(error_message, limit=300) if error_message else None,
            streaming=streaming,
            finish_reason=finish_reason,
            input_tokens=actual.input_tokens,
            output_tokens=actual.output_tokens,
            total_tokens=actual.total_tokens,
            estimated_input_tokens=state.estimated_input_tokens,
            reserved_tokens=state.reserved_tokens,
            usage_source=actual.source,
            fallback_count=sum(1 for e in fallback_trail if e.get("event") == "fallback"),
            fallback_trail=fallback_trail,
            attempts=attempts,
            latency_ms=(time.perf_counter() - state.started_monotonic) * 1000.0,
            created_at=state.created_at,
            completed_at=completed_at,
        )
        try:
            await self._usage.settle(
                reservation_id=state.reservation_id,
                reservation_status=reservation_status,
                data=settlement,
            )
        except Exception:
            logger.exception(
                "usage_settlement_failed",
                extra={"team_id": str(team.id), "request_id": state.request_id},
            )

        provider_label = provider if provider and self._registry.provider(provider) else "none"
        model_label = self._model_label(payload.model)
        metrics.record_request(
            team_id=str(team.id),
            model=model_label,
            provider=provider_label,
            status=status,
            streaming=streaming,
        )
        metrics.observe_duration(
            team_id=str(team.id),
            provider=provider_label,
            model=model_label,
            streaming=streaming,
            seconds=time.perf_counter() - state.started_monotonic,
        )
        metrics.record_tokens(
            team_id=str(team.id),
            provider=provider_label,
            model=model_label,
            input_tokens=actual.input_tokens,
            output_tokens=actual.output_tokens,
        )

    async def _settle_pre_inference_failure(
        self,
        *,
        team: TeamContext,
        payload: ChatCompletionRequest,
        state: _RequestState,
        exc: Exception,
    ) -> None:
        ambiguous = bool(getattr(exc, "ambiguous", False))
        trail = list(getattr(exc, "trail", []) or [])
        attempts = int(getattr(exc, "attempts", 0) or 0)
        provider = getattr(exc, "provider", None)
        provider_model = getattr(exc, "provider_model", None)
        if ambiguous:
            actual = ActualUsage(
                input_tokens=state.estimated_input_tokens,
                output_tokens=0,
                total_tokens=state.estimated_input_tokens,
                source="estimated",
            )
            reservation_status = "reconciled"
        else:
            actual = ActualUsage(input_tokens=0, output_tokens=0, total_tokens=0, source="none")
            reservation_status = "released"
        error_code = getattr(exc, "code", None) or "request_failed"
        error_message = getattr(exc, "message", None) or str(exc)
        await self._settle(
            team=team,
            payload=payload,
            state=state,
            status="error",
            reservation_status=reservation_status,
            actual=actual,
            provider=provider,
            provider_model=provider_model,
            finish_reason=None,
            fallback_trail=trail,
            attempts=attempts,
            streaming=payload.stream,
            error_code=str(error_code),
            error_message=error_message,
        )

    async def _settle_success(
        self,
        *,
        team: TeamContext,
        payload: ChatCompletionRequest,
        state: _RequestState,
        result: ChatResult,
        provider: str,
        provider_model: str,
        trail: list[dict[str, Any]],
        attempts: int,
        streaming: bool,
        status: str = "success",
    ) -> ActualUsage:
        actual = resolve_usage(
            provider_usage=result.usage,
            content=result.content,
            estimated_input_tokens=state.estimated_input_tokens,
            settings=self._settings,
        )
        await self._settle(
            team=team,
            payload=payload,
            state=state,
            status=status,
            reservation_status="reconciled",
            actual=actual,
            provider=provider,
            provider_model=provider_model,
            finish_reason=result.finish_reason,
            fallback_trail=trail,
            attempts=attempts,
            streaming=streaming,
        )
        return actual

    # ------------------------------------------------------------------
    # Non-streaming completions
    # ------------------------------------------------------------------
    async def complete(
        self, team: TeamContext, payload: ChatCompletionRequest
    ) -> tuple[ChatCompletionResponse, dict[str, str]]:
        with get_tracer().start_as_current_span("chat.completion") as span:
            span.set_attribute("gateway.team_id", str(team.id))
            span.set_attribute("gateway.model", payload.model)
            span.set_attribute("gateway.streaming", False)
            state = await self._begin(team, payload)
            span.set_attribute("gateway.request_id", state.request_id)

            try:
                plan: RoutePlan = await self._routing.plan(team, payload.model)
                outcome = await self._orchestrator.complete(
                    plan, state.base_request, deadline=self._deadline(state)
                )
            except asyncio.CancelledError:
                await self._settle_pre_inference_cancelled(team, payload, state)
                raise
            except GatewayError as exc:
                await self._settle_pre_inference_failure(
                    team=team, payload=payload, state=state, exc=exc
                )
                span.set_attribute("gateway.error_code", getattr(exc, "code", "error"))
                raise
            except Exception as exc:
                await self._settle_pre_inference_failure(
                    team=team, payload=payload, state=state, exc=exc
                )
                raise

            actual = await self._settle_success(
                team=team,
                payload=payload,
                state=state,
                result=outcome.result,
                provider=outcome.provider,
                provider_model=outcome.provider_model,
                trail=outcome.trail,
                attempts=outcome.attempts,
                streaming=False,
            )
            response = ChatCompletionResponse(
                id=state.request_id,
                created=int(state.started_wall),
                model=payload.model,
                choices=[
                    ChatCompletionChoice(
                        message=AssistantMessage(content=outcome.result.content),
                        finish_reason=outcome.result.finish_reason or "stop",
                    )
                ],
                usage=UsageSchema(
                    prompt_tokens=actual.input_tokens,
                    completion_tokens=actual.output_tokens,
                    total_tokens=actual.total_tokens,
                ),
            )
            return response, dict(state.rate_headers)

    async def _settle_pre_inference_cancelled(
        self, team: TeamContext, payload: ChatCompletionRequest, state: _RequestState
    ) -> None:
        actual = ActualUsage(input_tokens=0, output_tokens=0, total_tokens=0, source="none")
        await self._settle(
            team=team,
            payload=payload,
            state=state,
            status="client_disconnected",
            reservation_status="released",
            actual=actual,
            provider=None,
            provider_model=None,
            finish_reason=None,
            fallback_trail=[],
            attempts=0,
            streaming=payload.stream,
            error_code="client_disconnected",
            error_message="Request was cancelled before completion.",
        )

    # ------------------------------------------------------------------
    # Streaming completions
    # ------------------------------------------------------------------
    async def stream(
        self, team: TeamContext, payload: ChatCompletionRequest
    ) -> tuple[AsyncIterator[str], dict[str, str]]:
        with get_tracer().start_as_current_span("chat.completion.stream") as span:
            span.set_attribute("gateway.team_id", str(team.id))
            span.set_attribute("gateway.model", payload.model)
            span.set_attribute("gateway.streaming", True)
            state = await self._begin(team, payload)
            span.set_attribute("gateway.request_id", state.request_id)
            try:
                plan = await self._routing.plan(team, payload.model)
                opened = await self._orchestrator.open_stream(
                    plan, state.base_request, deadline=self._deadline(state)
                )
            except asyncio.CancelledError:
                await self._settle_pre_inference_cancelled(team, payload, state)
                raise
            except GatewayError as exc:
                await self._settle_pre_inference_failure(
                    team=team, payload=payload, state=state, exc=exc
                )
                span.set_attribute("gateway.error_code", getattr(exc, "code", "error"))
                raise
            except Exception as exc:
                await self._settle_pre_inference_failure(
                    team=team, payload=payload, state=state, exc=exc
                )
                raise

            headers = dict(state.rate_headers)
            headers.update(
                {
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                }
            )
            generator = self._stream_events(
                team=team,
                payload=payload,
                state=state,
                opened=opened,
            )
            return generator, headers

    @staticmethod
    def _merge_usage(existing: Usage | None, incoming: Usage | None) -> Usage | None:
        if incoming is None:
            return existing
        if existing is None:
            return incoming
        return Usage(
            input_tokens=incoming.input_tokens if incoming.input_tokens is not None else existing.input_tokens,
            output_tokens=incoming.output_tokens if incoming.output_tokens is not None else existing.output_tokens,
        )

    def _stream_chunk_payload(
        self,
        state: _RequestState,
        model: str,
        *,
        delta: str,
        finish_reason: str | None,
    ) -> dict[str, Any]:
        return {
            "id": state.request_id,
            "object": "chat.completion.chunk",
            "created": int(state.started_wall),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": delta} if delta else {},
                    "finish_reason": finish_reason,
                }
            ],
        }

    async def _stream_events(
        self,
        *,
        team: TeamContext,
        payload: ChatCompletionRequest,
        state: _RequestState,
        opened: OpenedStream,
    ) -> AsyncIterator[str]:
        include_usage = bool(payload.stream_options and payload.stream_options.include_usage)
        content_parts: list[str] = []
        usage: Usage | None = None
        finish_reason: str | None = None
        settled = False
        idle_timeout = self._settings.stream_idle_timeout_seconds
        stream_end = (
            asyncio.get_running_loop().time() + self._settings.stream_max_duration_seconds
        )
        logical_model = payload.model

        async def settle_midstream_failure(
            *,
            error: ProviderError,
            status: str,
            error_code: str,
            error_message: str,
            record_failure: bool,
        ) -> None:
            nonlocal settled
            if record_failure:
                await self._orchestrator.fail_stream(opened, error)
            else:
                await self._orchestrator.neutral_stream(opened)
            actual = resolve_usage(
                provider_usage=usage,
                content="".join(content_parts),
                estimated_input_tokens=state.estimated_input_tokens,
                settings=self._settings,
            )
            await self._settle(
                team=team,
                payload=payload,
                state=state,
                status=status,
                reservation_status="reconciled",
                actual=actual,
                provider=opened.provider,
                provider_model=opened.provider_model,
                finish_reason=finish_reason,
                fallback_trail=opened.trail,
                attempts=opened.attempts,
                streaming=True,
                error_code=error_code,
                error_message=error_message,
            )
            settled = True

        try:
            chunk = opened.first_chunk
            while True:
                if chunk is None:
                    break
                if chunk.usage is not None:
                    usage = self._merge_usage(usage, chunk.usage)
                if chunk.delta:
                    content_parts.append(chunk.delta)
                    yield _sse_json(
                        self._stream_chunk_payload(
                            state, logical_model, delta=chunk.delta, finish_reason=None
                        )
                    )
                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason
                    yield _sse_json(
                        self._stream_chunk_payload(
                            state,
                            logical_model,
                            delta="",
                            finish_reason=finish_reason,
                        )
                    )

                remaining_total = stream_end - asyncio.get_running_loop().time()
                if remaining_total <= 0:
                    raise TimeoutError("stream_max_duration_exceeded")
                wait_for = min(idle_timeout, remaining_total)
                try:
                    async with asyncio.timeout(wait_for):
                        chunk = await anext(opened.agen)
                except StopAsyncIteration:
                    break

            if finish_reason is None:
                raise ProviderError(
                    ProviderErrorKind.INVALID_RESPONSE,
                    "Provider stream ended before sending a finish reason",
                    provider=opened.provider,
                    model=opened.provider_model,
                )

            await self._orchestrator.complete_stream(opened)
            final_result = ChatResult(
                content="".join(content_parts),
                finish_reason=finish_reason,
                usage=usage,
            )
            actual = await self._settle_success(
                team=team,
                payload=payload,
                state=state,
                result=final_result,
                provider=opened.provider,
                provider_model=opened.provider_model,
                trail=opened.trail,
                attempts=opened.attempts,
                streaming=True,
            )
            settled = True

            if include_usage:
                yield _sse_json(
                    {
                        "id": state.request_id,
                        "object": "chat.completion.chunk",
                        "created": int(state.started_wall),
                        "model": logical_model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": actual.input_tokens,
                            "completion_tokens": actual.output_tokens,
                            "total_tokens": actual.total_tokens,
                        },
                    }
                )
            yield _sse("[DONE]")
        except (asyncio.CancelledError, GeneratorExit):
            if not settled:
                error = ProviderError(
                    ProviderErrorKind.CONNECTION_LOST,
                    "Client disconnected while streaming",
                    provider=opened.provider,
                    model=opened.provider_model,
                )
                try:
                    await asyncio.shield(
                        settle_midstream_failure(
                            error=error,
                            status="client_disconnected",
                            error_code="client_disconnected",
                            error_message="Client disconnected before the stream completed.",
                            record_failure=False,
                        )
                    )
                except Exception:
                    logger.exception("stream_disconnect_settlement_failed")
            raise
        except (ProviderError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError):
                provider_error = ProviderError(
                    ProviderErrorKind.READ_TIMEOUT,
                    "Timed out waiting for the next streamed chunk",
                    provider=opened.provider,
                    model=opened.provider_model,
                )
            else:
                provider_error = exc
            logger.warning(
                "provider_stream_interrupted",
                extra={
                    "model": logical_model,
                    "provider": opened.provider,
                    "provider_model": opened.provider_model,
                    "error_type": provider_error.reason,
                    "partial_chars": sum(len(p) for p in content_parts),
                },
            )
            await settle_midstream_failure(
                error=provider_error,
                status="error",
                error_code="stream_interrupted",
                error_message=provider_error.message or "The provider stream was interrupted.",
                record_failure=True,
            )
            yield _sse_json(
                {
                    "error": {
                        "message": "The provider stream was interrupted after output began; "
                        "it was not restarted automatically to avoid duplicate inference.",
                        "type": "server_error",
                        "param": None,
                        "code": "stream_interrupted",
                    }
                }
            )
            yield _sse("[DONE]")
        except Exception:
            logger.exception(
                "stream_unexpected_error",
                extra={
                    "model": logical_model,
                    "provider": opened.provider,
                    "provider_model": opened.provider_model,
                },
            )
            if not settled:
                provider_error = ProviderError(
                    ProviderErrorKind.INVALID_RESPONSE,
                    "Unexpected gateway error while streaming",
                    provider=opened.provider,
                    model=opened.provider_model,
                )
                await settle_midstream_failure(
                    error=provider_error,
                    status="error",
                    error_code="stream_interrupted",
                    error_message="Unexpected gateway error while streaming.",
                    record_failure=True,
                )
            yield _sse_json(
                {
                    "error": {
                        "message": "The response stream was interrupted by an unexpected error.",
                        "type": "server_error",
                        "param": None,
                        "code": "stream_interrupted",
                    }
                }
            )
            yield _sse("[DONE]")
        finally:
            close = getattr(opened.agen, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    logger.debug("stream_generator_close_failed", exc_info=True)


