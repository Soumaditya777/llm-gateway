"""Liveness/readiness and provider health endpoints."""

from __future__ import annotations

import asyncio
from typing import Any, cast

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app import __version__
from app.api.deps import get_container
from app.container import Container

router = APIRouter(tags=["health"])


async def _check_database(container: Container) -> bool:
    try:
        async with asyncio.timeout(2.0):
            async with container.session_factory() as session:
                await session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def _check_redis(container: Container) -> bool:
    try:
        async with asyncio.timeout(2.0):
            return bool(await cast(Any, container.redis.ping()))
    except Exception:
        return False


@router.get("/health", summary="Gateway liveness and dependency readiness")
async def health(container: Container = Depends(get_container)) -> JSONResponse:
    db_ok, redis_ok = await asyncio.gather(
        _check_database(container), _check_redis(container)
    )
    ok = db_ok and redis_ok
    return JSONResponse(
        status_code=200 if ok else 503,
        content={
            "status": "ok" if ok else "degraded",
            "version": __version__,
            "checks": {
                "database": "ok" if db_ok else "unavailable",
                "redis": "ok" if redis_ok else "unavailable",
            },
        },
    )


@router.get("/health/providers", summary="Provider health and active routing state")
async def provider_health(
    container: Container = Depends(get_container),
) -> dict[str, object]:
    providers = [snap.to_dict() for snap in container.health.snapshots()]
    return {
        "status": "ok",
        "providers": providers,
    }
