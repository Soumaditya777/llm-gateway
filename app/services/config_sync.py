"""Provider catalog schema, YAML loader and DB synchronisation."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import ModelConfig, Provider

logger = logging.getLogger(__name__)

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ENV_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{0,127}$")
ProviderType = Literal["ollama", "openai", "anthropic", "gemini"]


class CatalogError(ValueError):
    """Raised when the provider catalog file is missing or invalid."""


class ProviderSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: ProviderType
    base_url: str
    api_key_env: str | None = None
    enabled: bool = True
    priority: int = Field(default=100, ge=0)
    connect_timeout_seconds: float | None = Field(default=None, gt=0)
    read_timeout_seconds: float | None = Field(default=None, gt=0)
    config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        if not _NAME_PATTERN.match(value):
            raise ValueError("provider name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
        return value

    @field_validator("api_key_env")
    @classmethod
    def _valid_env(cls, value: str | None) -> str | None:
        if value is not None and not _ENV_PATTERN.match(value):
            raise ValueError("api_key_env must be an environment variable name (e.g. OPENAI_API_KEY)")
        return value

    @field_validator("base_url")
    @classmethod
    def _valid_url(cls, value: str) -> str:
        if not (value.startswith("http://") or value.startswith("https://")):
            raise ValueError("base_url must start with http:// or https://")
        return value.rstrip("/")


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1, max_length=128)
    provider: str
    provider_model: str = Field(min_length=1, max_length=128)
    priority: int = Field(default=100, ge=0)
    enabled: bool = True


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: list[ProviderSpec] = Field(min_length=1)
    models: list[ModelSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_references(self) -> Catalog:
        names = [p.name for p in self.providers]
        if len(names) != len(set(names)):
            raise ValueError("provider names must be unique")
        known = set(names)
        target_keys: set[tuple[str, str, str]] = set()
        for model in self.models:
            if model.provider not in known:
                raise ValueError(
                    f"model {model.model_name!r} references unknown provider {model.provider!r}"
                )
            key = (model.provider, model.model_name, model.provider_model)
            if key in target_keys:
                raise ValueError(f"duplicate model target: {key}")
            target_keys.add(key)
        return self


def load_catalog(path: str | Path) -> Catalog:
    file_path = Path(path)
    if not file_path.is_file():
        raise CatalogError(f"Provider catalog file not found: {file_path}")
    try:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CatalogError(f"Provider catalog {file_path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise CatalogError(f"Provider catalog {file_path} must be a mapping")
    try:
        return Catalog.model_validate(raw)
    except ValidationError as exc:
        raise CatalogError(f"Provider catalog {file_path} is invalid: {exc}") from exc


async def sync_catalog(
    session_factory: async_sessionmaker[AsyncSession], catalog: Catalog
) -> dict[str, int]:
    """Make PostgreSQL providers/model_configs match the catalog (source of truth)."""
    async with session_factory() as session:
        async with session.begin():
            existing = {
                provider.name: provider
                for provider in (await session.execute(select(Provider))).scalars().all()
            }
            catalog_names = {spec.name for spec in catalog.providers}

            # Providers removed from the catalog are disabled and their routes removed.
            for name, existing_provider in existing.items():
                if name not in catalog_names:
                    existing_provider.enabled = False
                    await session.execute(
                        delete(ModelConfig).where(ModelConfig.provider_id == existing_provider.id)
                    )

            for spec in catalog.providers:
                provider = existing.get(spec.name)
                if provider is None:
                    provider = Provider(name=spec.name)
                    session.add(provider)
                    existing[spec.name] = provider
                provider.type = spec.type
                provider.base_url = spec.base_url
                provider.api_key_env = spec.api_key_env
                provider.enabled = spec.enabled
                provider.priority = spec.priority
                provider.connect_timeout_seconds = spec.connect_timeout_seconds
                provider.read_timeout_seconds = spec.read_timeout_seconds
                provider.config = dict(spec.config)
            await session.flush()

            for spec in catalog.providers:
                provider = existing[spec.name]
                await session.execute(delete(ModelConfig).where(ModelConfig.provider_id == provider.id))
                await session.flush()
                for model in catalog.models:
                    if model.provider != spec.name:
                        continue
                    session.add(
                        ModelConfig(
                            provider_id=provider.id,
                            model_name=model.model_name,
                            provider_model=model.provider_model,
                            priority=model.priority,
                            enabled=model.enabled,
                        )
                    )
            await session.flush()

    counts = {"providers": len(catalog.providers), "models": len(catalog.models)}
    logger.info("provider_catalog_synced", extra=counts)
    return counts
