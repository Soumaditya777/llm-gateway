"""OpenTelemetry bootstrap and instrumentation helpers.

All spans are created via ``get_tracer()``. When tracing is disabled or no
provider is configured, OpenTelemetry's proxy tracer is a zero-cost no-op.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ParentBased, TraceIdRatioBased

if TYPE_CHECKING:  # pragma: no cover
    from fastapi import FastAPI

    from app.core.config import Settings

logger = logging.getLogger(__name__)
_configured = False
_httpx_instrumented = False


def configure_tracing(settings: Settings) -> TracerProvider | None:
    """Configure the global TracerProvider from settings. Returns it if enabled."""
    global _configured
    if not settings.otel_tracing_enabled:
        return None
    if _configured:
        return trace.get_tracer_provider()  # type: ignore[return-value]
    _configured = True

    sampler: ParentBased
    if settings.otel_traces_sampler_ratio <= 0:
        sampler = ParentBased(ALWAYS_OFF)
    else:
        sampler = ParentBased(TraceIdRatioBased(min(1.0, settings.otel_traces_sampler_ratio)))
    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "service.version": settings.version,
            "deployment.environment": settings.environment,
        }
    )
    provider = TracerProvider(resource=resource, sampler=sampler)
    endpoint = settings.otel_exporter_otlp_endpoint.strip()
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        if not endpoint.rstrip("/").endswith("/v1/traces"):
            endpoint = endpoint.rstrip("/") + "/v1/traces"
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, timeout=5))
        )
        logger.info("tracing_configured", extra={"otlp_endpoint": endpoint})
    else:
        logger.info("tracing_configured_without_exporter")
    trace.set_tracer_provider(provider)
    return provider


def get_tracer() -> trace.Tracer:
    return trace.get_tracer("llm-gateway")


def instrument_fastapi(app: FastAPI, provider: TracerProvider) -> None:
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=provider,
            excluded_urls="/metrics,^/health.*",
        )
    except Exception:  # pragma: no cover - instrumentation must never break serving
        logger.warning("fastapi_instrumentation_failed", exc_info=True)


def instrument_httpx() -> None:
    global _httpx_instrumented
    if _httpx_instrumented:
        return
    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

        HTTPXClientInstrumentor().instrument()
        _httpx_instrumented = True
    except Exception:  # pragma: no cover
        logger.warning("httpx_instrumentation_failed", exc_info=True)


def instrument_sqlalchemy(engine: object) -> None:
    try:
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

        # AsyncEngine must be instrumented via its synchronous engine facade.
        target = getattr(engine, "sync_engine", engine)
        SQLAlchemyInstrumentor().instrument(engine=target, enable_commenter=False)  # type: ignore[arg-type]
    except Exception:  # pragma: no cover
        logger.warning("sqlalchemy_instrumentation_failed", exc_info=True)
