"""In-memory provider registry loaded from the database at startup."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.models import ModelConfig, Provider
from app.providers.anthropic import AnthropicAdapter
from app.providers.base import BaseHTTPProvider, ProviderAdapter
from app.providers.gemini import GeminiAdapter
from app.providers.ollama import OllamaAdapter
from app.providers.openai import OpenAIAdapter

logger = logging.getLogger(__name__)

_ADAPTER_CLASSES: dict[str, type[BaseHTTPProvider]] = {
    "ollama": OllamaAdapter,
    "openai": OpenAIAdapter,
    "anthropic": AnthropicAdapter,
    "gemini": GeminiAdapter,
}


@dataclass
class ModelTarget:
    provider_name: str
    logical_model: str
    provider_model: str
    priority: int
    enabled: bool
    id: str | None = None


@dataclass
class ProviderRuntime:
    id: str
    name: str
    type: str
    base_url: str
    api_key_env: str | None
    enabled: bool
    priority: int
    connect_timeout_seconds: float
    read_timeout_seconds: float
    config: dict[str, Any] = field(default_factory=dict)
    adapter: ProviderAdapter | None = None


def build_adapter(provider: Provider, settings: Settings) -> ProviderAdapter:
    """Instantiate the concrete adapter for a provider row. Secrets stay in env."""
    adapter_cls = _ADAPTER_CLASSES.get(provider.type)
    if adapter_cls is None:  # pragma: no cover - guarded by DB constraint
        raise ValueError(f"Unsupported provider type: {provider.type}")
    api_key = os.environ.get(provider.api_key_env) if provider.api_key_env else None
    connect_timeout = provider.connect_timeout_seconds or settings.provider_connect_timeout_seconds
    read_timeout = provider.read_timeout_seconds or settings.provider_read_timeout_seconds
    adapter = adapter_cls(
        name=provider.name,
        base_url=provider.base_url,
        api_key=api_key,
        config=provider.config or {},
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
    )
    adapter.name = provider.name
    return adapter


class ProviderRegistry:
    def __init__(self) -> None:
        self._providers: dict[str, ProviderRuntime] = {}
        self._targets: list[ModelTarget] = []
        self._targets_by_model: dict[str, list[ModelTarget]] = {}

    async def load(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        adapter_overrides: dict[str, ProviderAdapter] | None = None,
    ) -> None:
        async with session_factory() as session:
            providers = (await session.execute(select(Provider).order_by(Provider.priority, Provider.name))).scalars().all()
            rows = (
                await session.execute(
                    select(ModelConfig, Provider.name)
                    .join(Provider, ModelConfig.provider_id == Provider.id)
                    .order_by(ModelConfig.priority, ModelConfig.id)
                )
            ).all()

        runtimes: dict[str, ProviderRuntime] = {}
        for provider in providers:
            runtimes[provider.name] = ProviderRuntime(
                id=str(provider.id),
                name=provider.name,
                type=provider.type,
                base_url=provider.base_url,
                api_key_env=provider.api_key_env,
                enabled=provider.enabled,
                priority=provider.priority,
                connect_timeout_seconds=provider.connect_timeout_seconds
                or settings.provider_connect_timeout_seconds,
                read_timeout_seconds=provider.read_timeout_seconds
                or settings.provider_read_timeout_seconds,
                config=dict(provider.config or {}),
            )

        targets: list[ModelTarget] = []
        for model_config, provider_name in rows:
            targets.append(
                ModelTarget(
                    id=str(model_config.id),
                    provider_name=provider_name,
                    logical_model=model_config.model_name,
                    provider_model=model_config.provider_model,
                    priority=model_config.priority,
                    enabled=model_config.enabled,
                )
            )

        self._providers = runtimes
        self._targets = targets
        self._rebuild_model_index()

        for name, runtime in runtimes.items():
            if not runtime.enabled:
                continue
            override = (adapter_overrides or {}).get(name)
            if override is not None:
                runtime.adapter = override
                runtime.adapter.name = name
            else:
                runtime.adapter = build_adapter(
                    Provider(
                        name=runtime.name,
                        type=runtime.type,
                        base_url=runtime.base_url,
                        api_key_env=runtime.api_key_env,
                        enabled=runtime.enabled,
                        priority=runtime.priority,
                        connect_timeout_seconds=runtime.connect_timeout_seconds,
                        read_timeout_seconds=runtime.read_timeout_seconds,
                        config=runtime.config,
                    ),
                    settings,
                )
        logger.info(
            "provider_registry_loaded",
            extra={"providers": len(self._providers), "model_targets": len(self._targets)},
        )

    def _rebuild_model_index(self) -> None:
        index: dict[str, list[ModelTarget]] = {}
        for target in self._targets:
            index.setdefault(target.logical_model, []).append(target)
        self._targets_by_model = index

    def set_adapter(self, provider_name: str, adapter: ProviderAdapter) -> None:
        """Replace an adapter at runtime (used by tests for deterministic mocks)."""
        runtime = self._providers[provider_name]
        adapter.name = provider_name
        runtime.adapter = adapter

    def providers(self) -> list[ProviderRuntime]:
        return sorted(self._providers.values(), key=lambda p: (p.priority, p.name))

    def provider(self, name: str) -> ProviderRuntime | None:
        return self._providers.get(name)

    def adapter_for(self, provider_name: str) -> ProviderAdapter:
        runtime = self._providers.get(provider_name)
        if runtime is None or runtime.adapter is None or not runtime.enabled:
            raise KeyError(provider_name)
        return runtime.adapter

    def targets_for_model(self, logical_model: str) -> list[ModelTarget]:
        return list(self._targets_by_model.get(logical_model, []))

    def all_targets(self) -> list[ModelTarget]:
        return list(self._targets)

    def target_combinations(self) -> list[tuple[str, str]]:
        """Unique enabled (provider_name, provider_model) pairs."""
        seen: set[tuple[str, str]] = set()
        result: list[tuple[str, str]] = []
        for target in self._targets:
            runtime = self._providers.get(target.provider_name)
            if not target.enabled or runtime is None or not runtime.enabled:
                continue
            combo = (target.provider_name, target.provider_model)
            if combo not in seen:
                seen.add(combo)
                result.append(combo)
        return result

    def known_models(self) -> set[str]:
        return set(self._targets_by_model.keys())

    def logical_models(self, allowed_models: list[str] | None = None) -> list[str]:
        models: set[str] = set()
        for model_name, targets in self._targets_by_model.items():
            if allowed_models is not None and model_name not in allowed_models:
                continue
            for target in targets:
                runtime = self._providers.get(target.provider_name)
                if target.enabled and runtime is not None and runtime.enabled and runtime.adapter is not None:
                    models.add(model_name)
                    break
        return sorted(models)

    def provider_models(self, provider_name: str) -> list[tuple[str, str, int, bool]]:
        """(logical_model, provider_model, priority, enabled) for a provider."""
        return [
            (t.logical_model, t.provider_model, t.priority, t.enabled)
            for t in self._targets
            if t.provider_name == provider_name
        ]

    async def close(self) -> None:
        for runtime in self._providers.values():
            if runtime.adapter is not None:
                try:
                    await runtime.adapter.aclose()
                except Exception:  # pragma: no cover - best effort shutdown
                    logger.warning("provider_adapter_close_failed", extra={"provider": runtime.name})
