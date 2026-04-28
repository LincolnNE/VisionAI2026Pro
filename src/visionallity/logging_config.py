"""Rotating file logger for visionallity."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from visionallity.config import visionallity_config


def setup_visionallity_file_logging() -> None:
    visionallity_config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = visionallity_config.LOG_DIR / "visionallity.log"
    h = RotatingFileHandler(
        str(path),
        maxBytes=visionallity_config.LOG_MAX_BYTES,
        backupCount=visionallity_config.LOG_BACKUP_COUNT,
    )
    h.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root = logging.getLogger("visionallity")
    if not any(isinstance(x, RotatingFileHandler) for x in root.handlers):
        root.setLevel(logging.INFO)
        root.addHandler(h)
    return None
