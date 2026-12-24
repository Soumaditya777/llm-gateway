"""Heuristic token estimation and actual-usage reconciliation helpers.

Provider-reported usage is always preferred. Estimates exist to (a) reserve
budget/rate-limit capacity before inference and (b) account for requests where
the provider never reported usage (partial streams, ambiguous server timeouts).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.core.config import Settings
from app.providers.base import ChatMessage, Usage


@dataclass(frozen=True)
class ActualUsage:
    input_tokens: int
    output_tokens: int
    total_tokens: int
    source: str  # "provider" | "estimated" | "none"


def _bytes_len(text: str) -> int:
    return len(text.encode("utf-8"))


def estimate_text_tokens(text: str, settings: Settings) -> int:
    if not text:
        return 0
    return max(1, math.ceil(_bytes_len(text) / settings.input_bytes_per_token))


def estimate_input_tokens(messages: list[ChatMessage], settings: Settings) -> int:
    raw: float = 2.0
    for message in messages:
        raw += settings.message_overhead_tokens + _bytes_len(message.content) / settings.input_bytes_per_token
    raw_int = math.ceil(raw)
    return max(1, math.ceil(raw_int * settings.token_estimate_safety_factor))


def estimate_output_tokens(text: str, settings: Settings) -> int:
    if not text:
        return 0
    base = math.ceil(_bytes_len(text) / settings.input_bytes_per_token)
    return max(1, math.ceil(base * settings.token_estimate_safety_factor))


def resolve_usage(
    *,
    provider_usage: Usage | None,
    content: str,
    estimated_input_tokens: int,
    settings: Settings,
) -> ActualUsage:
    """Prefer provider-reported counts; fill gaps with estimates."""
    if provider_usage is not None and provider_usage.is_complete():
        input_tokens = max(0, int(provider_usage.input_tokens or 0))
        output_tokens = max(0, int(provider_usage.output_tokens or 0))
        return ActualUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            source="provider",
        )

    if provider_usage is not None and provider_usage.input_tokens is not None:
        input_tokens = max(0, int(provider_usage.input_tokens))
    else:
        input_tokens = max(0, estimated_input_tokens)
    if provider_usage is not None and provider_usage.output_tokens is not None:
        output_tokens = max(0, int(provider_usage.output_tokens))
    else:
        output_tokens = estimate_output_tokens(content, settings)
    return ActualUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        source="estimated",
    )


def estimated_only_usage(estimated_input_tokens: int, content: str, settings: Settings) -> ActualUsage:
    input_tokens = max(0, estimated_input_tokens)
    output_tokens = estimate_output_tokens(content, settings)
    return ActualUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        source="estimated",
    )
