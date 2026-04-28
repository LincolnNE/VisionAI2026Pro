from __future__ import annotations

import logging
from typing import Any

from visionallity.config import visionallity_config
from visionallity.firebase_store import FirebaseVisionallityStore
from visionallity.sqlite_store import SqliteStore
from config.firebase_config import firebase_config

logger = logging.getLogger(__name__)


def get_storage() -> Any:
    """Return SQLite (default) or Firestore store."""
    if visionallity_config.STORAGE_BACKEND in ("firestore", "firebase"):
        if not firebase_config.is_connected():
            logger.warning("VISIONALLITY_STORAGE=firebase but Firebase unavailable; falling back to SQLite")
            return SqliteStore(
                visionallity_config.SQLITE_PATH,
                visionallity_config.USAGE_SQLITE_PATH or None,
                key_pepper=visionallity_config.KEY_PEPPER,
            )
        return FirebaseVisionallityStore(key_pepper=visionallity_config.KEY_PEPPER)
    return SqliteStore(
        visionallity_config.SQLITE_PATH,
        visionallity_config.USAGE_SQLITE_PATH or None,
        key_pepper=visionallity_config.KEY_PEPPER,
    )
