"""Shared fixtures: real PostgreSQL test database + real Redis DB, app harness."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.app import create_app
from app.container import Container
from app.core.config import Settings
from tests.mocks import MockProvider

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://gateway@127.0.0.1:55432/llm_gateway_test"
)
TEST_REDIS_URL = os.environ.get("TEST_REDIS_URL", "redis://127.0.0.1:6379/15")
ADMIN_KEY = "test-admin-key"
PROVIDERS_CONFIG = str(REPO_ROOT / "config" / "providers.yaml")

_TABLES = (
    "usage_records",
    "budget_reservations",
    "routing_policies",
    "model_configs",
    "providers",
    "api_keys",
    "teams",
)


def base_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": TEST_DATABASE_URL,
        "redis_url": TEST_REDIS_URL,
        "admin_api_key": ADMIN_KEY,
        "providers_config_path": PROVIDERS_CONFIG,
        "sync_provider_config_on_startup": True,
        "otel_tracing_enabled": False,
        "background_tasks_enabled": False,
        "startup_health_check": False,
        "retry_backoff_base_seconds": 0.0,
        "retry_backoff_max_seconds": 0.0,
        "request_deadline_seconds": 5.0,
        "stream_idle_timeout_seconds": 2.0,
        "stream_max_duration_seconds": 10.0,
        "health_check_interval_seconds": 3600.0,
        "reservation_sweep_interval_seconds": 3600.0,
        "budget_metrics_refresh_interval_seconds": 3600.0,
        "log_level": "CRITICAL",
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture(scope="session", autouse=True)
def _migrate_test_database() -> None:
    env = os.environ.copy()
    env["DATABASE_URL"] = TEST_DATABASE_URL
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"alembic upgrade head failed for test database:\n{result.stdout}\n{result.stderr}"
        )


async def _reset_state() -> None:
    engine = create_async_engine(TEST_DATABASE_URL)
    try:
        async with engine.begin() as connection:
            await connection.execute(
                text(f"TRUNCATE TABLE {', '.join(_TABLES)} RESTART IDENTITY CASCADE")
            )
    finally:
        await engine.dispose()
    redis = Redis.from_url(TEST_REDIS_URL, decode_responses=True)
    try:
        await redis.flushdb()
    finally:
        await redis.aclose()


@pytest_asyncio.fixture
async def clean_state() -> AsyncIterator[None]:
    await _reset_state()
    yield
    await _reset_state()


@dataclass
class Harness:
    app: Any
    container: Container
    client: httpx.AsyncClient
    settings: Settings
    mocks: dict[str, MockProvider]
    admin_headers: dict[str, str] = field(default_factory=lambda: {"X-Admin-Key": ADMIN_KEY})

    async def create_team(
        self,
        name: str = "test-team",
        *,
        budget: int = 100_000,
        rpm: int = 1000,
        tpm: int = 10_000_000,
        allowed_models: list[str] | None = None,
        strategy: str = "priority",
        key_name: str = "default",
    ) -> dict[str, Any]:
        response = await self.client.post(
            "/admin/teams",
            headers=self.admin_headers,
            json={
                "name": name,
                "monthly_token_budget": budget,
                "rpm_quota": rpm,
                "tpm_quota": tpm,
                "allowed_models": allowed_models,
                "routing_strategy": strategy,
                "key_name": key_name,
            },
        )
        assert response.status_code == 201, response.text
        data = response.json()
        api_key = data["api_key"]["api_key"]
        return {
            "team_id": data["team"]["id"],
            "api_key": api_key,
            "key_id": data["api_key"]["id"],
            "headers": {"Authorization": f"Bearer {api_key}"},
            "team": data["team"],
        }

    def payload(
        self,
        *,
        model: str = "llama3.2:1b",
        content: str = "Hello there",
        stream: bool = False,
        **extra: Any,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
        }
        if stream:
            body["stream"] = True
        body.update(extra)
        return body

    async def chat(
        self,
        headers: dict[str, str],
        *,
        model: str = "llama3.2:1b",
        content: str = "Hello there",
        **extra: Any,
    ) -> httpx.Response:
        return await self.client.post(
            "/v1/chat/completions",
            headers=headers,
            json=self.payload(model=model, content=content, **extra),
        )

    async def usage(self, team_id: str, period: str | None = None) -> dict[str, Any]:
        params = {"period": period} if period else None
        response = await self.client.get(
            f"/admin/teams/{team_id}/usage", headers=self.admin_headers, params=params
        )
        assert response.status_code == 200, response.text
        return response.json()

    async def providers(self) -> list[dict[str, Any]]:
        response = await self.client.get("/admin/providers", headers=self.admin_headers)
        assert response.status_code == 200, response.text
        return response.json()


@pytest_asyncio.fixture
async def harness_factory(
    clean_state: None,
) -> AsyncIterator[Callable[..., Any]]:
    created: list[Harness] = []

    async def _make(
        *,
        settings_overrides: dict[str, Any] | None = None,
        adapters: dict[str, MockProvider] | None = None,
    ) -> Harness:
        settings = base_settings(**(settings_overrides or {}))
        if adapters is None:
            adapters = {
                "ollama-primary": MockProvider("ollama-primary"),
                "ollama-secondary": MockProvider("ollama-secondary"),
            }
        app = create_app(settings, adapter_overrides=adapters)
        container: Container = app.state.container
        await container.startup()
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        )
        harness = Harness(
            app=app,
            container=container,
            client=client,
            settings=settings,
            mocks=adapters,
        )
        created.append(harness)
        return harness

    yield _make

    for harness in reversed(created):
        await harness.client.aclose()
        await harness.container.shutdown()


@pytest_asyncio.fixture
async def harness(harness_factory: Callable[..., Any]) -> Harness:
    return await harness_factory()
