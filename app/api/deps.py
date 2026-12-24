"""FastAPI dependency providers."""

from __future__ import annotations

from fastapi import Header, Request

from app.container import Container
from app.core.context import team_id_var
from app.services.auth import TeamContext


def get_container(request: Request) -> Container:
    return request.app.state.container


async def get_team_context(
    request: Request,
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> TeamContext:
    container = get_container(request)
    team = await container.auth.authenticate(authorization)
    team_id_var.set(str(team.id))
    request.state.team_id = str(team.id)
    return team


async def require_admin(
    request: Request,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> None:
    get_container(request).auth.verify_admin_key(x_admin_key)
