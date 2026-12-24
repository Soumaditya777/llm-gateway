"""Prometheus scrape endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import Response

from app.api.deps import get_container
from app.container import Container
from app.core.errors import NotFoundError
from app.core.metrics import CONTENT_TYPE, metrics

router = APIRouter(tags=["observability"])


@router.get("/metrics", include_in_schema=False)
async def prometheus_metrics(container: Container = Depends(get_container)) -> Response:
    if not container.settings.metrics_enabled:
        raise NotFoundError("Metrics are disabled.")
    return Response(content=metrics.render(), headers={"Content-Type": CONTENT_TYPE})
