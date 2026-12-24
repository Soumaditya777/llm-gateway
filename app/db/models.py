"""PostgreSQL schema: teams, keys, providers, routing, budgets and usage."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class Team(TimestampMixin, Base):
    __tablename__ = "teams"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'suspended')", name="ck_teams_status"),
        CheckConstraint("monthly_token_budget >= 0", name="ck_teams_budget_non_negative"),
        CheckConstraint("rpm_quota > 0", name="ck_teams_rpm_positive"),
        CheckConstraint("tpm_quota > 0", name="ck_teams_tpm_positive"),
        CheckConstraint(
            "routing_strategy IN ('priority', 'health_aware')", name="ck_teams_routing_strategy"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(120), nullable=False, unique=True)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="active", server_default="active"
    )
    monthly_token_budget: Mapped[int] = mapped_column(BigInteger, nullable=False)
    rpm_quota: Mapped[int] = mapped_column(Integer, nullable=False)
    tpm_quota: Mapped[int] = mapped_column(Integer, nullable=False)
    allowed_models: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    routing_strategy: Mapped[str] = mapped_column(
        String(20), nullable=False, default="priority", server_default="priority"
    )

    api_keys: Mapped[list[ApiKey]] = relationship(
        back_populates="team", cascade="all, delete-orphan", lazy="selectin"
    )
    routing_policies: Mapped[list[RoutingPolicy]] = relationship(
        back_populates="team", cascade="all, delete-orphan", lazy="selectin"
    )


class ApiKey(Base):
    __tablename__ = "api_keys"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'revoked')", name="ck_api_keys_status"),
        Index("ix_api_keys_team_status", "team_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    team_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("teams.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False, default="default", server_default="default")
    key_prefix: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    key_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="active", server_default="active"
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    team: Mapped[Team] = relationship(back_populates="api_keys")


class Provider(TimestampMixin, Base):
    __tablename__ = "providers"
    __table_args__ = (
        CheckConstraint(
            "type IN ('ollama', 'openai', 'anthropic', 'gemini')", name="ck_providers_type"
        ),
        CheckConstraint("priority >= 0", name="ck_providers_priority_non_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    type: Mapped[str] = mapped_column(String(20), nullable=False)
    base_url: Mapped[str] = mapped_column(String(512), nullable=False)
    api_key_env: Mapped[str | None] = mapped_column(String(128), nullable=True)
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=100, server_default="100")
    connect_timeout_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    read_timeout_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    config: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )

    model_configs: Mapped[list[ModelConfig]] = relationship(
        back_populates="provider", cascade="all, delete-orphan", lazy="selectin"
    )


class ModelConfig(TimestampMixin, Base):
    """Maps a logical model name exposed by the gateway to a provider-side model."""

    __tablename__ = "model_configs"
    __table_args__ = (
        UniqueConstraint(
            "provider_id", "model_name", "provider_model", name="uq_model_configs_target"
        ),
        Index("ix_model_configs_model_enabled", "model_name", "enabled"),
        CheckConstraint("priority >= 0", name="ck_model_configs_priority_non_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    provider_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("providers.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    provider_model: Mapped[str] = mapped_column(String(128), nullable=False)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=100, server_default="100")
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )

    provider: Mapped[Provider] = relationship(back_populates="model_configs")


class RoutingPolicy(TimestampMixin, Base):
    """Per-team, per-model routing preference (e.g. preferred provider order)."""

    __tablename__ = "routing_policies"
    __table_args__ = (
        UniqueConstraint("team_id", "logical_model", name="uq_routing_policies_team_model"),
        CheckConstraint(
            "strategy IN ('priority', 'health_aware')", name="ck_routing_policies_strategy"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    team_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("teams.id", ondelete="CASCADE"), nullable=False, index=True
    )
    logical_model: Mapped[str] = mapped_column(String(128), nullable=False, default="*", server_default="*")
    strategy: Mapped[str] = mapped_column(
        String(20), nullable=False, default="priority", server_default="priority"
    )
    provider_order: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )

    team: Mapped[Team] = relationship(back_populates="routing_policies")


class BudgetReservation(Base):
    """Durable audit trail of Redis budget reservations (lifecycle + reconciliation)."""

    __tablename__ = "budget_reservations"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'reconciled', 'released', 'expired')",
            name="ck_budget_reservations_status",
        ),
        CheckConstraint("reserved_tokens >= 0", name="ck_budget_reservations_reserved_non_negative"),
        CheckConstraint("actual_tokens >= 0", name="ck_budget_reservations_actual_non_negative"),
        Index("ix_budget_reservations_team_period", "team_id", "period"),
        Index("ix_budget_reservations_status_expires", "status", "expires_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    team_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("teams.id", ondelete="CASCADE"), nullable=False
    )
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    period: Mapped[str] = mapped_column(String(7), nullable=False)
    reserved_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False)
    actual_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="pending", server_default="pending"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class UsageRecord(Base):
    """Durable, per-request usage history with estimated vs provider-reported distinction."""

    __tablename__ = "usage_records"
    __table_args__ = (
        CheckConstraint(
            "usage_source IN ('provider', 'estimated', 'none')", name="ck_usage_records_source"
        ),
        CheckConstraint("input_tokens >= 0 AND output_tokens >= 0", name="ck_usage_records_tokens"),
        Index("ix_usage_records_team_period", "team_id", "period"),
        Index("ix_usage_records_team_created", "team_id", "created_at"),
        Index("ix_usage_records_provider", "provider"),
        Index("ix_usage_records_model", "model"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    team_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("teams.id", ondelete="CASCADE"), nullable=False
    )
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("api_keys.id", ondelete="SET NULL"), nullable=True
    )
    period: Mapped[str] = mapped_column(String(7), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    provider_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    streaming: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    finish_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    estimated_input_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    reserved_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    usage_source: Mapped[str] = mapped_column(
        String(16), nullable=False, default="none", server_default="none"
    )
    fallback_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    fallback_trail: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
