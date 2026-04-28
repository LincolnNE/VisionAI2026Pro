"""API key hashing and verification (peppered HMAC; raw key never stored)."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Optional


# Prefix for display and logs only
KEY_PREFIX = "vai_"


def _hash_raw(pepper: str, raw_key: str) -> str:
    return hmac.new(
        pepper.encode("utf-8"), raw_key.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def hash_api_key_pepper(raw_key: str, pepper: str) -> str:
    return _hash_raw(pepper, raw_key)


def generate_raw_key() -> str:
    """Url-safe token; we store HMAC of this, not the token."""
    body = secrets.token_urlsafe(32)
    return f"{KEY_PREFIX}{body}"


def constant_time_eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def verify_api_key_raw(pepper: str, raw_key: str, stored_hash: str) -> bool:
    if not raw_key or not stored_hash:
        return False
    return constant_time_eq(_hash_raw(pepper, raw_key), stored_hash)
