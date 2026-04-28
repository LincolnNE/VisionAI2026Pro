"""API key rotation, revocation, and scheduled cleanup."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from visionallity.key_crypto import generate_raw_key
from visionallity.store_factory import get_storage

logger = logging.getLogger(__name__)


def rotate_key(
    old_raw_key: str,
    name: Optional[str] = None,
    expires_days: Optional[int] = None,
) -> Optional[Tuple[str, str]]:
    """
    Revoke old key and create a new one for the same user with same permissions.
    Returns (new_key_id, new_raw_key) or None.
    """
    store = get_storage()
    old = store.find_key_by_raw(old_raw_key)
    if not old:
        return None
    old_rec = store.get_key_by_id(old.id)
    if not old_rec:
        return None
    store.set_key_active(old.id, False)
    new_id = str(uuid.uuid4())
    raw = generate_raw_key()
    perms = list(old_rec.permissions)
    ex = None
    if expires_days is not None:
        ex = datetime.utcnow() + timedelta(days=expires_days)
    elif old_rec.expires_at:
        ex = old_rec.expires_at
    store.create_key(
        new_id,
        raw,
        name or (old_rec.name + " (rotated)"),
        old_rec.user_id,
        perms,
        ex,
        ip_whitelist=old_rec.ip_whitelist,
        parent_key_id=old.id,
    )
    return new_id, raw


def revoke_key_id(key_id: str) -> bool:
    store = get_storage()
    return store.set_key_active(key_id, False)


def scheduled_cleanup() -> dict:
    """Mark expired keys inactive; return counts."""
    store = get_storage()
    n = store.mark_expired_keys_inactive()
    return {"expired_deactivated": n}
