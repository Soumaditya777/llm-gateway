"""Authentication, API-key lifecycle, validation and tenant isolation tests."""

from __future__ import annotations

import hashlib

import pytest
from sqlalchemy import func, select

from app.core.config import Settings
from app.core.errors import AdminAuthenticationError, AdminDisabledError
from app.db.models import ApiKey
from app.services.auth import AuthService
from tests.conftest import Harness


@pytest.mark.integration
async def test_missing_or_malformed_authorization_rejected(harness: Harness) -> None:
    for headers in ({}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer"}, {"Authorization": "Bearer lgw_wrong"}):
        response = await harness.client.post(
            "/v1/chat/completions", headers=headers, json=harness.payload()
        )
        assert response.status_code == 401
        error = response.json()["error"]
        assert error["code"] == "invalid_api_key"
        assert error["type"] == "invalid_request_error"
        assert error["message"] == "Invalid or missing API key."
    assert response.headers.get("www-authenticate") == "Bearer"


@pytest.mark.integration
async def test_key_is_hashed_and_last_used_is_recorded(harness: Harness) -> None:
    team = await harness.create_team("hashing-team")
    plaintext = team["api_key"]
    assert plaintext.startswith("lgw_")

    async with harness.container.session_factory() as session:
        key = (await session.execute(select(ApiKey))).scalar_one()
        assert key.key_hash != plaintext
        assert key.key_hash == hashlib.sha256(plaintext.encode()).hexdigest()
        assert len(key.key_hash) == 64
        assert plaintext not in key.key_prefix
        assert plaintext.startswith(key.key_prefix)
        assert key.last_used_at is None

    response = await harness.chat(team["headers"])
    assert response.status_code == 200

    async with harness.container.session_factory() as session:
        refreshed = (await session.execute(select(ApiKey))).scalar_one()
        assert refreshed.last_used_at is not None


@pytest.mark.integration
async def test_key_revocation_and_rotation(harness: Harness) -> None:
    team = await harness.create_team("rotation-team")
    old_headers = team["headers"]
    assert (await harness.chat(old_headers)).status_code == 200

    # Additional key can be issued and revoked independently.
    issued = await harness.client.post(
        f"/admin/teams/{team['team_id']}/keys",
        headers=harness.admin_headers,
        json={"name": "ci-key"},
    )
    assert issued.status_code == 201
    issued_data = issued.json()
    secondary_headers = {"Authorization": f"Bearer {issued_data['api_key']}"}
    assert (await harness.chat(secondary_headers)).status_code == 200

    revoked = await harness.client.post(
        f"/admin/teams/{team['team_id']}/keys/{issued_data['id']}/revoke",
        headers=harness.admin_headers,
    )
    assert revoked.status_code == 200
    assert revoked.json()["status"] == "revoked"
    assert (await harness.chat(secondary_headers)).status_code == 401
    assert (await harness.chat(old_headers)).status_code == 200

    rotated = await harness.client.post(
        f"/admin/teams/{team['team_id']}/rotate-key",
        headers=harness.admin_headers,
        json={"name": "rotated"},
    )
    assert rotated.status_code == 200
    rotated_data = rotated.json()
    assert rotated_data["revoked_keys"] == 1
    new_headers = {"Authorization": f"Bearer {rotated_data['api_key']['api_key']}"}
    assert (await harness.chat(old_headers)).status_code == 401
    assert (await harness.chat(new_headers)).status_code == 200


@pytest.mark.integration
async def test_suspended_team_is_rejected_then_reactivated(harness: Harness) -> None:
    team = await harness.create_team("suspendable")
    response = await harness.client.patch(
        f"/admin/teams/{team['team_id']}",
        headers=harness.admin_headers,
        json={"status": "suspended"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "suspended"

    blocked = await harness.chat(team["headers"])
    assert blocked.status_code == 403
    assert blocked.json()["error"]["code"] == "team_suspended"

    await harness.client.patch(
        f"/admin/teams/{team['team_id']}",
        headers=harness.admin_headers,
        json={"status": "active"},
    )
    assert (await harness.chat(team["headers"])).status_code == 200


@pytest.mark.integration
async def test_admin_authentication_and_disabled_mode(harness: Harness) -> None:
    no_key = await harness.client.get("/admin/teams")
    assert no_key.status_code == 401
    assert no_key.json()["error"]["code"] == "admin_unauthorized"

    wrong = await harness.client.get("/admin/teams", headers={"X-Admin-Key": "nope"})
    assert wrong.status_code == 401
    assert wrong.json()["error"]["code"] == "admin_unauthorized"

    ok = await harness.client.get("/admin/teams", headers=harness.admin_headers)
    assert ok.status_code == 200

    disabled = AuthService(harness.container.session_factory, Settings(admin_api_key=""))
    with pytest.raises(AdminDisabledError):
        disabled.verify_admin_key("anything")
    with pytest.raises(AdminAuthenticationError):
        harness.container.auth.verify_admin_key("wrong-key")


@pytest.mark.integration
async def test_models_endpoint_respects_allowed_models(harness: Harness) -> None:
    team = await harness.create_team("restricted-team", allowed_models=["llama3.2:1b"])
    response = await harness.client.get("/v1/models", headers=team["headers"])
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["llama3.2:1b"]
    assert body["data"][0]["object"] == "model"
    assert body["data"][0]["owned_by"] == "llm-gateway"

    denied = await harness.chat(team["headers"], model="qwen2.5:0.5b")
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "model_not_allowed"
    assert harness.mocks["ollama-primary"].chat_calls == 0

    usage = await harness.usage(team["team_id"])
    assert usage["budget"]["spent"] == 0
    assert usage["budget"]["reserved"] == 0
    assert usage["usage"]["failed_requests"] == 1

    unrestricted = await harness.create_team("open-team")
    all_models = await harness.client.get("/v1/models", headers=unrestricted["headers"])
    assert {m["id"] for m in all_models.json()["data"]} == {"llama3.2:1b", "qwen2.5:0.5b"}


@pytest.mark.integration
async def test_unknown_model_does_not_consume_budget(harness: Harness) -> None:
    team = await harness.create_team("unknown-model-team")
    response = await harness.chat(team["headers"], model="does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
    assert harness.mocks["ollama-primary"].chat_calls == 0
    usage = await harness.usage(team["team_id"])
    assert usage["usage"]["total_requests"] == 0
    assert usage["budget"]["spent"] == 0


@pytest.mark.integration
@pytest.mark.parametrize(
    ("payload", "expected_fragment"),
    [
        ({"model": "llama3.2:1b"}, "messages"),
        ({"model": "llama3.2:1b", "messages": []}, "messages"),
        (
            {"model": "llama3.2:1b", "messages": [{"role": "tool", "content": "x"}]},
            "role",
        ),
        (
            {
                "model": "llama3.2:1b",
                "messages": [{"role": "user", "content": "x"}],
                "n": 2,
            },
            "n=1",
        ),
        (
            {
                "model": "llama3.2:1b",
                "messages": [{"role": "user", "content": "x"}],
                "tools": [{"type": "function"}],
            },
            "Unsupported parameter",
        ),
        (
            {
                "model": "llama3.2:1b",
                "messages": [{"role": "user", "content": "x"}],
                "temperature": 3,
            },
            "temperature",
        ),
        (
            {
                "model": "llama3.2:1b",
                "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 1,
                "max_completion_tokens": 2,
            },
            "max_completion_tokens",
        ),
        (
            {
                "model": "llama3.2:1b",
                "messages": [{"role": "user", "content": "x"}],
                "stop": ["a", "b", "c", "d", "e"],
            },
            "stop",
        ),
    ],
)
async def test_invalid_requests_return_openai_error_envelope(
    harness: Harness, payload: dict, expected_fragment: str
) -> None:
    team = await harness.create_team()
    response = await harness.client.post(
        "/v1/chat/completions", headers=team["headers"], json=payload
    )
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_request"
    assert expected_fragment.lower() in error["message"].lower()


@pytest.mark.integration
async def test_max_tokens_limit_is_enforced_without_charging(harness: Harness) -> None:
    team = await harness.create_team()
    response = await harness.chat(team["headers"], max_tokens=999_999)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "invalid_request"
    assert error["param"] == "max_tokens"
    assert harness.mocks["ollama-primary"].chat_calls == 0
    usage = await harness.usage(team["team_id"])
    assert usage["usage"]["total_requests"] == 0


@pytest.mark.integration
async def test_developer_role_and_content_parts_are_normalized(harness: Harness) -> None:
    team = await harness.create_team()
    response = await harness.client.post(
        "/v1/chat/completions",
        headers=team["headers"],
        json={
            "model": "llama3.2:1b",
            "messages": [
                {"role": "developer", "content": [{"type": "text", "text": "Be terse."}]},
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            ],
            "max_completion_tokens": 32,
        },
    )
    assert response.status_code == 200, response.text
    provider_request = harness.mocks["ollama-primary"].chat_requests[0]
    assert provider_request.messages[0].role == "system"
    assert provider_request.messages[0].content == "Be terse."
    assert provider_request.messages[1].content == "Hi"
    assert provider_request.max_tokens == 32
    assert provider_request.model == "llama3.2:1b"


@pytest.mark.integration
async def test_openai_error_envelope_used_for_unknown_routes(harness: Harness) -> None:
    response = await harness.client.get("/v1/does-not-exist")
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert set(error) == {"message", "type", "param", "code"}


@pytest.mark.integration
async def test_team_isolation_in_usage_and_keys(harness: Harness) -> None:
    alpha = await harness.create_team("alpha-team")
    beta = await harness.create_team("beta-team")
    assert (await harness.chat(alpha["headers"], content="alpha secret prompt")).status_code == 200
    # Call beta's usage using alpha's admin? Admin operations are global, but runtime
    # keys cannot access admin endpoints at all.
    denied = await harness.client.get(
        f"/admin/teams/{alpha['team_id']}/usage", headers=alpha["headers"]
    )
    assert denied.status_code == 401

    alpha_usage = await harness.usage(alpha["team_id"])
    beta_usage = await harness.usage(beta["team_id"])
    assert alpha_usage["usage"]["total_requests"] == 1
    assert beta_usage["usage"]["total_requests"] == 0
    assert beta_usage["budget"]["spent"] == 0
    # Raw prompt text is never exposed by usage APIs.
    assert "alpha secret prompt" not in str(alpha_usage)

    async with harness.container.session_factory() as session:
        assert (await session.execute(select(func.count(ApiKey.id)))).scalar_one() == 2
