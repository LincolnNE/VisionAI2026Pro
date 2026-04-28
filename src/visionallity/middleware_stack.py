"""
Shared middleware: API key resolution, per-key rate limit, usage logging, request timing.
"""

from __future__ import annotations

import logging
import time
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

from fastapi import Request, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response, JSONResponse

from visionallity.config import visionallity_config
from visionallity.roles import Permission, is_admin_key
from visionallity.store_factory import get_storage

logger = logging.getLogger(__name__)

HEADER = "X-API-Key"
# When this app is mounted, request.url.path is relative to the mount (no prefix).

# (key_id) -> deque of monotonic timestamps for sliding window
_key_windows: Dict[str, Deque[float]] = defaultdict(deque)
_lock = threading.RLock()
_WIN_SEC = 60.0
_LIMIT = max(1, int(visionallity_config.RATE_LIMIT_PER_MINUTE))

# Exempt from API key: health + docs
PUBLIC_EXACT: Tuple[str, ...] = ("/health", "/docs", "/redoc", "/openapi.json", "/")


@dataclass
class RequestKeyContext:
    key_id: str
    user_id: str
    raw_key: str
    permissions: set

    @property
    def is_admin(self) -> bool:
        return is_admin_key(self.permissions)


def _strip_mount_prefix(path: str) -> str:
    """
    Sub-apps sometimes receive the full path including the mount; normalize to the route path.
    """
    m = visionallity_config.MOUNT_PATH.rstrip("/") or ""
    p = path.split("?")[0]
    if m and p.startswith(m + "/"):
        return p[len(m) :]
    if m and p == m:
        return "/"
    return p


def _is_public_path(path: str) -> bool:
    p = _strip_mount_prefix(path.split("?")[0])
    if p in PUBLIC_EXACT or p in ("/favicon.ico",):
        return True
    for s in PUBLIC_EXACT:
        if s != "/" and p.startswith(s + "/"):
            return True
    return False


def _get_raw_key(request: Request) -> Optional[str]:
    h = request.headers.get(HEADER) or request.headers.get("x-api-key")
    if h:
        return h.strip() or None
    qk = request.query_params.get("api_key")
    return qk.strip() if qk else None


def _client_ip(request: Request) -> str:
    if request.client:
        return request.client.host
    return "0.0.0.0"


def _per_key_check(key_id: str) -> bool:
    now = time.monotonic()
    with _lock:
        dq = _key_windows[key_id]
        while dq and (now - dq[0] > _WIN_SEC):
            dq.popleft()
        if len(dq) >= _LIMIT:
            return False
        dq.append(now)
        return True


class VisionallityAuthRateMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        path = _strip_mount_prefix(request.url.path)
        if _is_public_path(request.url.path):
            return await call_next(request)
        if path.startswith("/admin/bootstrap"):
            return await call_next(request)

        raw = _get_raw_key(request)
        if not raw:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error": "missing_api_key", "detail": "Send " + HEADER},
            )
        store = get_storage()
        vk = store.find_key_by_raw(raw)
        if not vk:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error": "invalid_api_key"},
            )
        if Permission.VISIONALLITY_USE.value not in (vk.permissions or []):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"error": "forbidden", "detail": "Key lacks visionallity:use"},
            )
        is_admin_path = path.startswith("/admin")
        if is_admin_path and not is_admin_key(set(vk.permissions or [])):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"error": "admin_required"},
            )
        if not _per_key_check(vk.id):
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"error": "rate_limited", "window_sec": 60, "limit": _LIMIT},
            )
        perms = set(vk.permissions or [])
        request.state.visionallity = RequestKeyContext(
            key_id=vk.id,
            user_id=vk.user_id,
            raw_key=raw,
            permissions=perms,
        )
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as e:  # noqa: BLE001
            ms = (time.perf_counter() - t0) * 1000.0
            try:
                store.log_usage(
                    key_id=vk.id,
                    user_id=vk.user_id,
                    key_prefix=raw[:10],
                    ip=_client_ip(request),
                    method=request.method,
                    path=path,
                    status_code=500,
                    duration_ms=ms,
                    extra={"error": str(e)[:200]},
                )
            except Exception:
                logger.exception("log_usage")
            raise
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            store.log_usage(
                key_id=vk.id,
                user_id=vk.user_id,
                key_prefix=raw[:10],
                ip=_client_ip(request),
                method=request.method,
                path=path,
                status_code=response.status_code,
                duration_ms=ms,
            )
            if response.status_code < 400:
                store.update_key_usage(vk.id, None, 1)
        except Exception:
            logger.exception("log_usage or update")
        return response
