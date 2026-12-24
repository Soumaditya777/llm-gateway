"""Typed, environment-driven configuration for the gateway."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings. Every value can be overridden with an env var."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "llm-gateway"
    environment: str = "development"
    log_level: str = "INFO"
    version: str = "1.0.0"

    # --- Persistence ---
    database_url: str = "postgresql+asyncpg://gateway:gateway@localhost:5432/llm_gateway"
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=20, ge=0)
    db_echo: bool = False
    redis_url: str = "redis://localhost:6379/0"
    redis_socket_timeout_seconds: float = 5.0

    # --- Admin / security ---
    admin_api_key: str = ""

    # --- Provider catalog ---
    providers_config_path: str = "config/providers.yaml"
    sync_provider_config_on_startup: bool = True

    # --- Reliability / routing ---
    provider_connect_timeout_seconds: float = 5.0
    provider_read_timeout_seconds: float = 60.0
    request_deadline_seconds: float = 120.0
    stream_idle_timeout_seconds: float = 60.0
    stream_max_duration_seconds: float = 300.0
    provider_max_retries: int = Field(default=2, ge=0)
    retry_backoff_base_seconds: float = 0.2
    retry_backoff_max_seconds: float = 2.0
    circuit_failure_threshold: int = Field(default=3, ge=1)
    circuit_recovery_timeout_seconds: float = 30.0
    circuit_half_open_max_calls: int = Field(default=1, ge=1)
    health_check_interval_seconds: float = 15.0
    health_check_timeout_seconds: float = 3.0
    startup_health_check: bool = True
    background_tasks_enabled: bool = True

    # --- Rate limiting ---
    rate_limit_window_seconds: float = 60.0
    rate_limit_burst_multiplier: float = 1.0

    # --- Budgeting / token estimation ---
    default_max_tokens: int = Field(default=1024, ge=1)
    max_output_tokens_limit: int = Field(default=8192, ge=1)
    input_bytes_per_token: float = 4.0
    message_overhead_tokens: int = 4
    token_estimate_safety_factor: float = 1.15
    reservation_ttl_seconds: float = 300.0
    reservation_sweep_interval_seconds: float = 15.0
    reservation_sweep_batch_size: int = Field(default=100, ge=1)

    # --- Observability ---
    metrics_enabled: bool = True
    otel_tracing_enabled: bool = True
    otel_service_name: str = "llm-gateway"
    otel_exporter_otlp_endpoint: str = ""
    otel_traces_sampler_ratio: float = 1.0

    # --- Background persistence ---
    usage_write_retries: int = Field(default=3, ge=1)
    usage_write_backoff_seconds: float = 0.1
    budget_metrics_refresh_interval_seconds: float = 15.0

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        return value.upper()

    @field_validator("database_url")
    @classmethod
    def _asyncpg_driver(cls, value: str) -> str:
        if value.startswith("postgresql://"):
            return value.replace("postgresql://", "postgresql+asyncpg://", 1)
        if value.startswith("postgres://"):
            return value.replace("postgres://", "postgresql+asyncpg://", 1)
        return value

    @field_validator("stream_idle_timeout_seconds")
    @classmethod
    def _positive_idle_timeout(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("stream_idle_timeout_seconds must be positive")
        return value

    def effective_reservation_ttl(self, *, streaming: bool) -> float:
        """Reservation lifetime (seconds) that safely covers the request deadline."""
        floor = self.request_deadline_seconds + 30.0
        if streaming:
            floor = max(floor, self.stream_max_duration_seconds + 60.0)
        return max(self.reservation_ttl_seconds, floor)


@lru_cache
def get_settings() -> Settings:
    return Settings()
