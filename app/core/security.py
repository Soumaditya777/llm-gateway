"""Secret handling, API key generation, hashing and log sanitisation."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets

API_KEY_PREFIX = "lgw_"
_KEY_PATTERN = re.compile(r"lgw_[A-Za-z0-9_-]{8,}")
_BEARER_PATTERN = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+")
_QUERY_KEY_PATTERN = re.compile(r"(?i)(key|api_key|token)=([^&\s]+)")


def generate_api_key() -> tuple[str, str, str]:
    """Return (plaintext_key, display_prefix, sha256_hash).

    Keys are high-entropy random tokens, so a fast hash is appropriate for
    storage/lookup. Only the last-resort admin key uses direct comparison.
    """
    plaintext = API_KEY_PREFIX + secrets.token_urlsafe(32)
    prefix = plaintext[:12]
    return plaintext, prefix, hash_api_key(plaintext)


def hash_api_key(plaintext: str) -> str:
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


def verify_api_key_hash(plaintext: str, expected_hash: str) -> bool:
    return hmac.compare_digest(hash_api_key(plaintext), expected_hash)


def generate_admin_key() -> str:
    return "lgw_admin_" + secrets.token_urlsafe(32)


def sanitize_text(value: str | None, *, limit: int = 300) -> str:
    """Redact credential-looking fragments and truncate provider messages."""
    if not value:
        return ""
    text = str(value)
    text = _KEY_PATTERN.sub("lgw_[REDACTED]", text)
    text = _BEARER_PATTERN.sub("Bearer [REDACTED]", text)
    text = _QUERY_KEY_PATTERN.sub(r"\1=[REDACTED]", text)
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text
