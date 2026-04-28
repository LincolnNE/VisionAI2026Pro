"""
Environment-based configuration for visionallity.
"""

import os
from pathlib import Path

from config.config import BASE_DIR, LOGS_DIR  # project root layout


class VisionallityConfig:
    """Settings for the visionallity API management layer."""

    # Product identifier (matches plan: visionai2026pro, gateway name: visionallity)
    API_PRODUCT = os.getenv("VISIONALLITY_PRODUCT", "visionai2026pro")
    MOUNT_PATH = os.getenv("VISIONALLITY_MOUNT_PATH", "/visionallity")

    # Storage: sqlite (default) | firebase
    STORAGE_BACKEND = os.getenv("VISIONALLITY_STORAGE", "sqlite").lower().strip()
    SQLITE_PATH = os.getenv(
        "VISIONALLITY_SQLITE_PATH",
        str(BASE_DIR / "data" / "visionallity.db"),
    )
    # Optional separate path for usage logs DB (defaults to same file)
    USAGE_SQLITE_PATH = os.getenv("VISIONALLITY_USAGE_SQLITE_PATH", "")

    # Hashing: pepper from API_SECRET_KEY + optional extra
    KEY_PEPPER = os.getenv(
        "VISIONALLITY_KEY_PEPPER",
        os.getenv("API_SECRET_KEY", "change-me"),
    )

    # Rate limits (per API key, sliding window in-memory; use Redis in middleware if set)
    RATE_LIMIT_PER_MINUTE = int(os.getenv("VISIONALLITY_RATE_LIMIT_PER_MINUTE", "120"))
    REDIS_URL = os.getenv("REDIS_URL", "").strip()

    # Bootstrap first admin (one-time)
    BOOTSTRAP_TOKEN = os.getenv("VISIONALLITY_BOOTSTRAP_TOKEN", "").strip()

    # Log rotation
    LOG_DIR = Path(os.getenv("VISIONALLITY_LOG_DIR", str(LOGS_DIR / "visionallity")))
    LOG_MAX_BYTES = int(os.getenv("VISIONALLITY_LOG_MAX_BYTES", str(10 * 1024 * 1024)))
    LOG_BACKUP_COUNT = int(os.getenv("VISIONALLITY_LOG_BACKUP_COUNT", "5"))

    # Backup default path
    BACKUP_DIR = Path(os.getenv("VISIONALLITY_BACKUP_DIR", str(BASE_DIR / "data" / "backups" / "visionallity")))

    # Migrations
    MIGRATIONS_DIR = Path(
        os.getenv(
            "VISIONALLITY_MIGRATIONS_DIR",
            str(BASE_DIR / "src" / "visionallity" / "migrations"),
        )
    )


visionallity_config = VisionallityConfig()
