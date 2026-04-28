"""
FastAPI sub-application: Visionallity API (visionai2026pro) mounted at MOUNT_PATH.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from visionallity import API_ID, __version__
from visionallity.config import visionallity_config
from visionallity.logging_config import setup_visionallity_file_logging
from visionallity.middleware_stack import VisionallityAuthRateMiddleware
from visionallity.routes import router

logger = logging.getLogger(__name__)


def create_visionallity_subapp() -> FastAPI:
    setup_visionallity_file_logging()
    app = FastAPI(
        title="Visionallity",
        version=__version__,
        description=(
            f"API gateway and management for {API_ID} (visionallity). "
            "Use X-API-Key; admin routes require admin:api. "
            f"Base path: {visionallity_config.MOUNT_PATH}."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    # Middleware: auth, rate limit, usage logging
    app.add_middleware(VisionallityAuthRateMiddleware)
    app.include_router(router, prefix="")
    return app


def get_mounted_visionallity() -> tuple[str, FastAPI]:
    return visionallity_config.MOUNT_PATH, create_visionallity_subapp()
