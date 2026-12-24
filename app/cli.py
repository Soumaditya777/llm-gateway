"""Operator CLI (``llm-gateway-admin``) for bootstrap and key management."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import uuid
from typing import Any

from app.container import Container
from app.core.config import Settings
from app.core.security import generate_admin_key
from app.schemas.admin import TeamCreateRequest
from app.services.config_sync import load_catalog, sync_catalog


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    command = args.command
    if command == "generate-admin-key":
        _print({"admin_api_key": generate_admin_key()})
        return 0

    if command == "sync-providers":
        catalog = load_catalog(settings.providers_config_path)
        container = Container(settings)
        try:
            counts = await sync_catalog(container.session_factory, catalog)
        finally:
            await container.shutdown()
        _print({"synced": counts})
        return 0

    container = Container(settings)
    try:
        if command == "create-team":
            allowed = (
                [m.strip() for m in args.allowed_models.split(",") if m.strip()]
                if args.allowed_models
                else None
            )
            team, key, plaintext = await container.admin.create_team(
                TeamCreateRequest(
                    name=args.name,
                    monthly_token_budget=args.budget,
                    rpm_quota=args.rpm,
                    tpm_quota=args.tpm,
                    allowed_models=allowed,
                    routing_strategy=args.strategy,
                    key_name=args.key_name,
                )
            )
            _print(
                {
                    "team_id": str(team.id),
                    "name": team.name,
                    "monthly_token_budget": team.monthly_token_budget,
                    "rpm_quota": team.rpm_quota,
                    "tpm_quota": team.tpm_quota,
                    "allowed_models": team.allowed_models,
                    "routing_strategy": team.routing_strategy,
                    "api_key_id": str(key.id),
                    "api_key": plaintext,
                    "warning": "Store this API key now; only its hash is retained.",
                }
            )
            return 0
        if command == "list-teams":
            teams = await container.admin.list_teams()
            _print(
                [
                    {
                        "team_id": str(team.id),
                        "name": team.name,
                        "status": team.status,
                        "monthly_token_budget": team.monthly_token_budget,
                        "rpm_quota": team.rpm_quota,
                        "tpm_quota": team.tpm_quota,
                        "allowed_models": team.allowed_models,
                        "routing_strategy": team.routing_strategy,
                        "keys": [
                            {
                                "id": str(k.id),
                                "name": k.name,
                                "key_prefix": k.key_prefix,
                                "status": k.status,
                                "created_at": k.created_at,
                                "last_used_at": k.last_used_at,
                            }
                            for k in team.api_keys
                        ],
                    }
                    for team in teams
                ]
            )
            return 0
        if command == "issue-key":
            team_id = uuid.UUID(args.team_id)
            key, plaintext = await container.admin.issue_key(team_id, args.name)
            _print(
                {
                    "team_id": str(team_id),
                    "api_key_id": str(key.id),
                    "key_prefix": key.key_prefix,
                    "api_key": plaintext,
                }
            )
            return 0
        if command == "rotate-key":
            team_id = uuid.UUID(args.team_id)
            key, plaintext, revoked = await container.admin.rotate_key(team_id, args.name)
            _print(
                {
                    "team_id": str(team_id),
                    "revoked_keys": revoked,
                    "api_key_id": str(key.id),
                    "key_prefix": key.key_prefix,
                    "api_key": plaintext,
                }
            )
            return 0
        if command == "revoke-key":
            key = await container.admin.revoke_key(
                uuid.UUID(args.team_id), uuid.UUID(args.key_id)
            )
            _print({"api_key_id": str(key.id), "status": key.status})
            return 0
        if command == "usage":
            summary = await container.admin.team_usage(
                uuid.UUID(args.team_id), period=args.period
            )
            _print(summary)
            return 0
        if command == "providers":
            await container.registry.load(container.session_factory, settings)
            _print(await container.admin.provider_statuses())
            return 0
    finally:
        await container.shutdown()
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-gateway-admin", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        return p

    p = add_common("create-team", "Create a team and its first API key")
    p.add_argument("--name", required=True)
    p.add_argument("--budget", type=int, required=True, help="Monthly token budget")
    p.add_argument("--rpm", type=int, required=True, help="Requests per minute quota")
    p.add_argument("--tpm", type=int, required=True, help="Tokens per minute quota")
    p.add_argument("--allowed-models", default=None, help="Comma-separated logical models")
    p.add_argument("--strategy", choices=["priority", "health_aware"], default="priority")
    p.add_argument("--key-name", default="default")

    add_common("list-teams", "List teams and key metadata (never plaintext keys)")
    add_common("generate-admin-key", "Generate a candidate admin API key")

    p = add_common("issue-key", "Issue an additional API key for a team")
    p.add_argument("--team-id", required=True)
    p.add_argument("--name", default="default")

    p = add_common("rotate-key", "Revoke all active keys and issue a new one")
    p.add_argument("--team-id", required=True)
    p.add_argument("--name", default="rotated")

    p = add_common("revoke-key", "Revoke a specific API key")
    p.add_argument("--team-id", required=True)
    p.add_argument("--key-id", required=True)

    p = add_common("usage", "Show monthly usage summary for a team")
    p.add_argument("--team-id", required=True)
    p.add_argument("--period", default=None, help="YYYY-MM (defaults to current month)")

    add_common("providers", "Show provider health and circuit state")

    p = add_common("sync-providers", "Synchronise config/providers.yaml into PostgreSQL")
    del p
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings()
    logging.basicConfig(level=logging.ERROR)
    try:
        return asyncio.run(_run(args, settings))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
