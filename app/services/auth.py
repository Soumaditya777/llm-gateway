"""API-key authentication and admin-key verification."""

from __future__ import annotations

import hmac
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.errors import (
    AdminAuthenticationError,
    AdminDisabledError,
    AuthenticationError,
    TeamSuspendedError,
)
from app.core.security import hash_api_key, verify_api_key_hash
from app.db.models import ApiKey, Team

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TeamContext:
    """Detached snapshot of an authenticated team used by the request pipeline."""

    id: uuid.UUID
    name: str
    status: str
    monthly_token_budget: int
    rpm_quota: int
    tpm_quota: int
    allowed_models: list[str] | None
    routing_strategy: str
    api_key_id: uuid.UUID

    @classmethod
    def from_models(cls, team: Team, api_key: ApiKey) -> TeamContext:
        return cls(
            id=team.id,
            name=team.name,
            status=team.status,
            monthly_token_budget=team.monthly_token_budget,
            rpm_quota=team.rpm_quota,
            tpm_quota=team.tpm_quota,
            allowed_models=list(team.allowed_models) if team.allowed_models is not None else None,
            routing_strategy=team.routing_strategy,
            api_key_id=api_key.id,
        )


class AuthService:
    def __init__(
        self, session_factory: async_sessionmaker[AsyncSession], settings: Settings
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings

    async def authenticate(self, authorization: str | None) -> TeamContext:
        """Validate ``Authorization: Bearer <api-key>`` and return the team context."""
        if not authorization:
            raise AuthenticationError()
        scheme, _, token = authorization.partition(" ")
        token = token.strip()
        if scheme.lower() != "bearer" or not token:
            raise AuthenticationError()

        key_hash = hash_api_key(token)
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(ApiKey, Team)
                    .join(Team, ApiKey.team_id == Team.id)
                    .where(ApiKey.key_hash == key_hash)
                )
            ).first()
            if row is None:
                raise AuthenticationError()
            api_key, team = row
            if api_key.status != "active" or not verify_api_key_hash(token, api_key.key_hash):
                raise AuthenticationError()
            if team.status != "active":
                raise TeamSuspendedError()

            # Throttled last-used update (at most once per minute per key).
            now = datetime.now(UTC)
            threshold = now - timedelta(seconds=60)
            try:
                await session.execute(
                    update(ApiKey)
                    .where(
                        ApiKey.id == api_key.id,
                        or_(ApiKey.last_used_at.is_(None), ApiKey.last_used_at < threshold),
                    )
                    .values(last_used_at=now)
                )
                await session.commit()
            except Exception:  # pragma: no cover - audit update must not fail auth
                await session.rollback()
                logger.warning("api_key_last_used_update_failed")

            return TeamContext.from_models(team, api_key)

    def verify_admin_key(self, provided: str | None) -> None:
        if not self._settings.admin_api_key:
            raise AdminDisabledError()
        if not provided or not hmac.compare_digest(provided, self._settings.admin_api_key):
            raise AdminAuthenticationError()
