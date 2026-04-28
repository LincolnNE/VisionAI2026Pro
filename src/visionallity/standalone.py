"""
Standalone ASGI app: mounts visionallity at VISIONALLITY_MOUNT_PATH (default /visionallity).
Run: uvicorn src.visionallity.standalone:app --host 0.0.0.0 --port 8090
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root and src on path
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_src = _ROOT / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from contextlib import asynccontextmanager

from fastapi import FastAPI

from visionallity.config import visionallity_config
from visionallity.maintenance import apply_pending_migrations
from visionallity.visionallity_app import create_visionallity_subapp


@asynccontextmanager
async def _lifespan(app: FastAPI):
    if visionallity_config.STORAGE_BACKEND == "sqlite":
        names = apply_pending_migrations()
        if names:
            import logging

            logging.getLogger(__name__).info("Applied migrations: %s", names)
    yield


app = FastAPI(
    title="Visionallity gateway",
    version="1.0.0",
    description="VisionAI2026Pro API with visionallity management (mounted sub-app).",
    lifespan=_lifespan,
)

sub = create_visionallity_subapp()
app.mount(visionallity_config.MOUNT_PATH, sub)
