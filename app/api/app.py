"""FastAPI application factory: composition root, middleware and error envelopes."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api.middleware import RequestContextMiddleware, SecurityHeadersMiddleware
from app.api.routes import admin, chat, health, metrics, models
from app.container import Container
from app.core.config import Settings, get_settings
from app.core.errors import GatewayError
from app.core.logging import configure_logging
from app.core.security import sanitize_text
from app.core.tracing import (
    configure_tracing,
    get_tracer,
    instrument_fastapi,
    instrument_httpx,
    instrument_sqlalchemy,
)
from app.providers.base import ProviderAdapter

logger = logging.getLogger(__name__)


def _install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_openai_dict(),
            headers=exc.headers or None,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details: list[dict[str, str]] = []
        for error in exc.errors():
            loc_parts = [
                str(part)
                for part in error.get("loc", ())
                if part not in ("body", "query", "path", "header")
            ]
            loc = ".".join(loc_parts) or "request"
            details.append({"loc": loc, "message": sanitize_text(error.get("msg", "Invalid"), limit=200)})
        first_loc = details[0]["loc"] if details else None
        message = "Invalid request."
        if details:
            message = "Invalid request: " + "; ".join(
                f"{item['loc']}: {item['message']}" for item in details[:5]
            )
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": first_loc,
                    "code": "invalid_request",
                }
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code_map = {404: "not_found", 405: "method_not_allowed", 401: "unauthorized"}
        code = code_map.get(exc.status_code, "http_error")
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": sanitize_text(detail, limit=300),
                    "type": "invalid_request_error" if exc.status_code < 500 else "server_error",
                    "param": None,
                    "code": code,
                }
            },
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled_request_error",
            extra={
                "http_path": request.url.path,
                "request_id": getattr(request.state, "request_id", None),
            },
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": "An internal gateway error occurred.",
                    "type": "server_error",
                    "param": None,
                    "code": "internal_error",
                }
            },
        )


def create_app(
    settings: Settings | None = None,
    *,
    adapter_overrides: dict[str, ProviderAdapter] | None = None,
    container: Container | None = None,
) -> FastAPI:
    """Create the gateway application.

    ``adapter_overrides`` allows deterministic fake providers in tests while
    exercising the real database, Redis and HTTP stack.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    tracer_provider = configure_tracing(settings)

    owns_container = container is None
    container = container or Container(settings, adapter_overrides=adapter_overrides)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        await container.startup()
        try:
            yield
        finally:
            if owns_container:
                await container.shutdown()

    app = FastAPI(
        title="LLM Gateway",
        description=(
            "Multi-tenant OpenAI-compatible LLM Gateway with distributed rate limiting, "
            "monthly token budgets, intelligent routing, failover and observability."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.container = container
    app.state.settings = settings

    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RequestContextMiddleware)

    app.include_router(chat.router)
    app.include_router(models.router)
    app.include_router(health.router)
    app.include_router(metrics.router)
    app.include_router(admin.router)

    _install_exception_handlers(app)

    if tracer_provider is not None:
        instrument_fastapi(app, tracer_provider)
        instrument_httpx()
        try:
            instrument_sqlalchemy(container.engine)
        except Exception:  # pragma: no cover
            logger.warning("sqlalchemy_instrumentation_failed", exc_info=True)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, Any]:
        return {
            "name": "llm-gateway",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
        }

    _ = get_tracer()  # ensure tracer module is initialised
    return app
