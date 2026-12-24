"""Admin API management tests: teams, keys, policies, usage and provider diagnostics."""

from __future__ import annotations

import uuid

import pytest

from app.services.budget import current_period
from tests.conftest import Harness


@pytest.mark.integration
async def test_team_crud_and_duplicate_conflict(harness: Harness) -> None:
    created = await harness.create_team(
        "crud-team", budget=500, rpm=20, tpm=5000, allowed_models=["llama3.2:1b"]
    )
    team_id = created["team_id"]
    assert created["team"]["name"] == "crud-team"
    assert created["team"]["status"] == "active"
    assert created["team"]["monthly_token_budget"] == 500
    assert created["team"]["rpm_quota"] == 20
    assert created["team"]["tpm_quota"] == 5000
    assert created["team"]["allowed_models"] == ["llama3.2:1b"]
    assert created["team"]["routing_strategy"] == "priority"
    assert len(created["team"]["api_keys"]) == 1
    key_meta = created["team"]["api_keys"][0]
    assert key_meta["key_prefix"] == created["api_key"][: len(key_meta["key_prefix"])]
    assert "api_key" not in key_meta

    duplicate = await harness.client.post(
        "/admin/teams",
        headers=harness.admin_headers,
        json={
            "name": "crud-team",
            "monthly_token_budget": 500,
            "rpm_quota": 20,
            "tpm_quota": 5000,
        },
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "conflict"

    listed = await harness.client.get("/admin/teams", headers=harness.admin_headers)
    assert listed.status_code == 200
    assert [team["name"] for team in listed.json()] == ["crud-team"]

    fetched = await harness.client.get(f"/admin/teams/{team_id}", headers=harness.admin_headers)
    assert fetched.status_code == 200
    assert fetched.json()["id"] == team_id

    patched = await harness.client.patch(
        f"/admin/teams/{team_id}",
        headers=harness.admin_headers,
        json={
            "monthly_token_budget": 750,
            "rpm_quota": 30,
            "allowed_models": None,
            "routing_strategy": "health_aware",
        },
    )
    assert patched.status_code == 200, patched.text
    updated = patched.json()
    assert updated["monthly_token_budget"] == 750
    assert updated["rpm_quota"] == 30
    assert updated["tpm_quota"] == 5000
    assert updated["allowed_models"] is None
    assert updated["routing_strategy"] == "health_aware"
    assert updated["name"] == "crud-team"

    missing = await harness.client.get(
        f"/admin/teams/{uuid.uuid4()}", headers=harness.admin_headers
    )
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"

    invalid = await harness.client.post(
        "/admin/teams",
        headers=harness.admin_headers,
        json={"name": "bad", "monthly_token_budget": 100, "rpm_quota": 0, "tpm_quota": 100},
    )
    assert invalid.status_code == 400
    assert invalid.json()["error"]["type"] == "invalid_request_error"


@pytest.mark.integration
async def test_api_keys_are_scoped_to_their_team(harness: Harness) -> None:
    alpha = await harness.create_team("key-alpha")
    beta = await harness.create_team("key-beta")
    issued = await harness.client.post(
        f"/admin/teams/{alpha['team_id']}/keys",
        headers=harness.admin_headers,
        json={"name": "extra"},
    )
    assert issued.status_code == 201
    key_id = issued.json()["id"]
    assert issued.json()["api_key"].startswith("lgw_")

    # Revoking through the wrong team must not work.
    wrong_team = await harness.client.post(
        f"/admin/teams/{beta['team_id']}/keys/{key_id}/revoke",
        headers=harness.admin_headers,
    )
    assert wrong_team.status_code == 404

    # Revoking again is idempotent.
    revoked = await harness.client.post(
        f"/admin/teams/{alpha['team_id']}/keys/{key_id}/revoke",
        headers=harness.admin_headers,
    )
    assert revoked.status_code == 200
    assert revoked.json()["status"] == "revoked"
    assert revoked.json()["revoked_at"] is not None
    again = await harness.client.post(
        f"/admin/teams/{alpha['team_id']}/keys/{key_id}/revoke",
        headers=harness.admin_headers,
    )
    assert again.status_code == 200
    assert again.json()["revoked_at"] == revoked.json()["revoked_at"]

    # Rotation with no active keys creates a fresh one and reports 0 revoked.
    rotated = await harness.client.post(
        f"/admin/teams/{beta['team_id']}/rotate-key", headers=harness.admin_headers
    )
    assert rotated.status_code == 200
    assert rotated.json()["revoked_keys"] == 1
    assert rotated.json()["team_id"] == beta["team_id"]


@pytest.mark.integration
async def test_routing_policy_crud_validation_and_wildcard(harness: Harness) -> None:
    team = await harness.create_team("policy-team")
    team_id = team["team_id"]

    empty = await harness.client.get(
        f"/admin/teams/{team_id}/routing-policies", headers=harness.admin_headers
    )
    assert empty.status_code == 200
    assert empty.json() == []

    exact = await harness.client.put(
        f"/admin/teams/{team_id}/routing-policies/llama3.2:1b",
        headers=harness.admin_headers,
        json={"strategy": "priority", "provider_order": ["ollama-secondary"], "enabled": True},
    )
    assert exact.status_code == 200, exact.text
    assert exact.json()["logical_model"] == "llama3.2:1b"
    assert exact.json()["provider_order"] == ["ollama-secondary"]

    wildcard = await harness.client.put(
        f"/admin/teams/{team_id}/routing-policies/*",
        headers=harness.admin_headers,
        json={"strategy": "health_aware", "provider_order": [], "enabled": False},
    )
    assert wildcard.status_code == 200
    assert wildcard.json()["strategy"] == "health_aware"
    assert wildcard.json()["enabled"] is False

    # Upsert updates the existing row rather than duplicating it.
    updated = await harness.client.put(
        f"/admin/teams/{team_id}/routing-policies/llama3.2:1b",
        headers=harness.admin_headers,
        json={"strategy": "health_aware", "provider_order": [], "enabled": True},
    )
    assert updated.status_code == 200
    assert updated.json()["id"] == exact.json()["id"]

    listed = await harness.client.get(
        f"/admin/teams/{team_id}/routing-policies", headers=harness.admin_headers
    )
    assert [p["logical_model"] for p in listed.json()] == ["*", "llama3.2:1b"]

    bad_model = await harness.client.put(
        f"/admin/teams/{team_id}/routing-policies/unknown-model",
        headers=harness.admin_headers,
        json={"strategy": "priority", "provider_order": []},
    )
    assert bad_model.status_code == 400

    bad_provider = await harness.client.put(
        f"/admin/teams/{team_id}/routing-policies/llama3.2:1b",
        headers=harness.admin_headers,
        json={"strategy": "priority", "provider_order": ["ghost-provider"]},
    )
    assert bad_provider.status_code == 400
    assert "ghost-provider" in bad_provider.json()["error"]["message"]

    duplicate_provider = await harness.client.put(
        f"/admin/teams/{team_id}/routing-policies/llama3.2:1b",
        headers=harness.admin_headers,
        json={"strategy": "priority", "provider_order": ["ollama-primary", "ollama-primary"]},
    )
    assert duplicate_provider.status_code == 400

    deleted = await harness.client.delete(
        f"/admin/teams/{team_id}/routing-policies/llama3.2:1b", headers=harness.admin_headers
    )
    assert deleted.status_code == 204
    assert deleted.content == b""
    deleted_again = await harness.client.delete(
        f"/admin/teams/{team_id}/routing-policies/llama3.2:1b", headers=harness.admin_headers
    )
    assert deleted_again.status_code == 404


@pytest.mark.integration
async def test_usage_endpoint_period_validation_and_empty_team(harness: Harness) -> None:
    team = await harness.create_team("usage-empty")
    usage = await harness.usage(team["team_id"])
    assert usage["period"] == current_period()
    assert usage["team_name"] == "usage-empty"
    assert usage["usage"]["total_requests"] == 0
    assert usage["usage"]["status_counts"] == {}
    assert usage["by_model"] == []
    assert usage["recent_usage"] == []
    assert usage["budget"]["spent"] == 0
    assert usage["budget"]["remaining"] == 100_000

    other_period = await harness.usage(team["team_id"], period="2020-01")
    assert other_period["usage"]["total_requests"] == 0
    assert other_period["budget"]["spent"] == 0

    for bad_period in ("2020-13", "2020-1", "not-a-period", "2020-01-01"):
        bad = await harness.client.get(
            f"/admin/teams/{team['team_id']}/usage",
            headers=harness.admin_headers,
            params={"period": bad_period},
        )
        assert bad.status_code == 400, bad_period
        assert bad.json()["error"]["param"] == "period"

    missing = await harness.client.get(
        f"/admin/teams/{uuid.uuid4()}/usage", headers=harness.admin_headers
    )
    assert missing.status_code == 404


@pytest.mark.integration
async def test_admin_provider_diagnostics_include_health_and_breakers(harness: Harness) -> None:
    providers = await harness.providers()
    assert [p["name"] for p in providers] == ["ollama-primary", "ollama-secondary"]
    primary = providers[0]
    assert primary["type"] == "ollama"
    assert primary["base_url"] == "http://127.0.0.1:11434"
    assert primary["enabled"] is True
    assert primary["priority"] == 10
    assert primary["health"]["provider"] == "ollama-primary"
    assert primary["health"]["status"] == "unknown"
    assert primary["health"]["healthy"] is None
    assert len(primary["circuit_breakers"]) == 2
    breakers = {item["model"]: item for item in primary["circuit_breakers"]}
    assert breakers["llama3.2:1b"]["state"] == "closed"
    assert breakers["llama3.2:1b"]["failures"] == 0
    assert breakers["qwen2.5:0.5b"]["state"] == "closed"
    assert {m["logical_model"] for m in primary["models"]} == {"llama3.2:1b", "qwen2.5:0.5b"}

    for _ in range(3):
        await harness.container.breaker.record_failure("ollama-primary", "llama3.2:1b")
    await harness.container.breaker.record_failure("ollama-secondary", "llama3.2:1b")
    providers = await harness.providers()
    primary = providers[0]
    breaker = {item["model"]: item for item in primary["circuit_breakers"]}["llama3.2:1b"]
    assert breaker["state"] == "open"
    assert breaker["failures"] == 3
    assert breaker["retry_at"] is not None
    secondary = providers[1]
    secondary_breakers = {item["model"]: item for item in secondary["circuit_breakers"]}
    assert secondary_breakers["llama3.2:1b"]["state"] == "closed"
    assert secondary_breakers["llama3.2:1b"]["failures"] == 1
