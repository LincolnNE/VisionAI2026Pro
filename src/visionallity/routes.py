"""
HTTP routes for visionallity (mounted under MOUNT_PATH).
"""

from __future__ import annotations

import io
import logging
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field
from PIL import Image

from visionallity.config import visionallity_config
from visionallity.key_crypto import KEY_PREFIX, generate_raw_key
from visionallity.lifecycle import rotate_key, scheduled_cleanup
from visionallity.middleware_stack import RequestKeyContext
from visionallity.roles import (
    APIRole,
    ADMIN_FULL_PERMISSIONS,
    DEFAULT_USER_PERMISSIONS,
    Permission,
    is_admin_key,
    normalize_permissions,
)
from visionallity.store_factory import get_storage

logger = logging.getLogger(__name__)

router = APIRouter()


def _ctx(request: Request) -> RequestKeyContext:
    v = getattr(request.state, "visionallity", None)
    if not v:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    return v


def _require_admin(ctx: RequestKeyContext) -> None:
    if not is_admin_key(ctx.permissions):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin only")


_classifier = None


def get_classifier():
    global _classifier
    if _classifier is not None:
        return _classifier
    try:
        from models.zero_shot_classifier import ZeroShotCustomClassifier
    except ImportError:  # pragma: no cover
        from src.models.zero_shot_classifier import ZeroShotCustomClassifier
    import os

    base_words = os.getenv("BASE_WORDS_PATH", "query/base_words.txt")
    _classifier = ZeroShotCustomClassifier(base_words_path=base_words)
    return _classifier


# --- health (no auth on this path; middleware exempt) ---


@router.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "product": visionallity_config.API_PRODUCT,
        "gateway": "visionallity",
        "storage": visionallity_config.STORAGE_BACKEND,
    }


# --- admin: bootstrap (no prior key; uses VISIONALLITY_BOOTSTRAP_TOKEN) ---


class BootstrapBody(BaseModel):
    bootstrap_token: str
    admin_email: str = Field(..., min_length=3)
    display_name: str = "admin"


@router.post("/admin/bootstrap")
async def bootstrap_first_admin(body: BootstrapBody) -> dict:
    if not visionallity_config.BOOTSTRAP_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bootstrap disabled; set VISIONALLITY_BOOTSTRAP_TOKEN",
        )
    if body.bootstrap_token != visionallity_config.BOOTSTRAP_TOKEN:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid token")
    store = get_storage()
    if store.count_keys() > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Already initialized; remove keys or use admin API",
        )
    uid = f"admin_{body.admin_email.replace('@', '_at_')[:60]}"
    store.upsert_user(uid, APIRole.ADMIN.value, display_name=body.display_name, email=body.admin_email)
    perms = sorted(ADMIN_FULL_PERMISSIONS)
    kid = str(uuid.uuid4())
    raw = generate_raw_key()
    ex = datetime.utcnow() + timedelta(days=3650)
    store.create_key(kid, raw, "bootstrap-admin", uid, perms, ex, None, None)
    return {
        "ok": True,
        "user_id": uid,
        "api_key": raw,
        "warning": "Store this key securely; it is shown once.",
    }


# --- admin: users & keys ---


class CreateUserBody(BaseModel):
    user_id: str
    email: Optional[str] = None
    display_name: Optional[str] = None
    role: str = APIRole.USER.value


@router.post("/admin/users")
async def admin_create_user(body: CreateUserBody, request: Request) -> dict:
    _require_admin(_ctx(request))
    if body.role not in (APIRole.USER.value, APIRole.ADMIN.value):
        raise HTTPException(status_code=400, detail="Invalid role")
    get_storage().upsert_user(
        body.user_id, body.role, display_name=body.display_name, email=body.email
    )
    return {"ok": True, "user_id": body.user_id}


@router.get("/admin/users")
async def admin_list_users(request: Request) -> dict:
    _require_admin(_ctx(request))
    users = get_storage().list_users()
    return {
        "users": [
            {
                "id": u.id,
                "email": u.email,
                "display_name": u.display_name,
                "role": u.role,
                "is_active": u.is_active,
            }
            for u in users
        ]
    }


class PatchUserBody(BaseModel):
    is_active: bool


@router.patch("/admin/users/{user_id}")
async def admin_patch_user(user_id: str, body: PatchUserBody, request: Request) -> dict:
    _require_admin(_ctx(request))
    ok = get_storage().set_user_active(user_id, body.is_active)
    if not ok:
        raise HTTPException(status_code=404, detail="user not found")
    return {"ok": True}


class CreateKeyBody(BaseModel):
    user_id: str
    name: str
    permissions: List[str] = []
    expires_days: int = 365
    is_admin_key: bool = False
    ip_whitelist: Optional[str] = None


@router.post("/admin/keys")
async def admin_create_key(body: CreateKeyBody, request: Request) -> dict:
    _require_admin(_ctx(request))
    perms = set(normalize_permissions(body.permissions) or list(DEFAULT_USER_PERMISSIONS))
    perms.add(Permission.VISIONALLITY_USE.value)
    if body.is_admin_key:
        perms.add(Permission.ADMIN_API.value)
    ex = datetime.utcnow() + timedelta(days=body.expires_days)
    kid = str(uuid.uuid4())
    raw = generate_raw_key()
    get_storage().create_key(
        kid, raw, body.name, body.user_id, sorted(perms), ex, body.ip_whitelist, None
    )
    return {"ok": True, "key_id": kid, "api_key": raw, "expires_at": ex.isoformat() + "Z"}


@router.get("/admin/keys")
async def admin_list_keys(request: Request, user_id: Optional[str] = None) -> dict:
    _require_admin(_ctx(request))
    if not user_id:
        raise HTTPException(
            status_code=400,
            detail="Query user_id is required to list keys",
        )
    store = get_storage()
    keys = store.list_keys_for_user(user_id)
    return {
        "keys": [
            {
                "id": k.id,
                "name": k.name,
                "user_id": k.user_id,
                "is_active": k.is_active,
                "permissions": k.permissions,
                "created_at": k.created_at.isoformat() if k.created_at else None,
                "expires_at": k.expires_at.isoformat() if k.expires_at else None,
            }
            for k in keys
        ]
    }


@router.post("/admin/keys/{key_id}/revoke")
async def admin_revoke_key(key_id: str, request: Request) -> dict:
    _require_admin(_ctx(request))
    ok = get_storage().set_key_active(key_id, False)
    if not ok:
        raise HTTPException(status_code=404, detail="key not found")
    return {"ok": True}


class RotateBody(BaseModel):
    expires_days: int = 365


@router.post("/admin/keys/rotate")
async def admin_rotate(request: Request, body: RotateBody) -> dict:
    """Rotate the caller's key (uses current X-API-Key)."""
    ctx = _ctx(request)
    old_raw = ctx.raw_key
    out = rotate_key(old_raw, expires_days=body.expires_days)
    if not out:
        raise HTTPException(status_code=400, detail="rotate failed")
    new_id, new_raw = out
    return {"ok": True, "key_id": new_id, "api_key": new_raw}


@router.post("/admin/maintenance/cleanup")
async def admin_cleanup(request: Request) -> dict:
    _require_admin(_ctx(request))
    return scheduled_cleanup()


@router.post("/admin/maintenance/backup")
async def admin_backup(request: Request) -> dict:
    _require_admin(_ctx(request))
    from visionallity.maintenance import backup_sqlite
    from visionallity.config import visionallity_config

    if visionallity_config.STORAGE_BACKEND != "sqlite":
        raise HTTPException(400, "Backup only for SQLite storage")
    path = backup_sqlite()
    return {"ok": True, "path": path}


# --- public vision API (auth via middleware) ---


@router.get("/v1/categories")
async def list_categories(
    request: Request,
    search: Optional[str] = None,
    limit: int = 50,
) -> dict:
    ctx = _ctx(request)  # ensure auth
    if Permission.READ.value not in ctx.permissions:
        raise HTTPException(status_code=403, detail="read permission required")
    clf = get_classifier()
    if search:
        categories = clf.search_categories(search, top_k=limit)
    else:
        categories = clf.get_categories()[:limit]
    return {"success": True, "categories": categories, "count": len(categories)}


@router.post("/v1/classify")
async def classify(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Form(5),
) -> dict:
    ctx = _ctx(request)
    if Permission.CLASSIFY.value not in ctx.permissions:
        raise HTTPException(status_code=403, detail="classify permission required")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="image file required")

    data = await file.read()
    image = Image.open(io.BytesIO(data))
    t0 = time.time()
    clf = get_classifier()
    preds = clf.predict(image, top_k=top_k)
    return {
        "success": True,
        "image_name": file.filename,
        "processing_time": round(time.time() - t0, 3),
        "predictions": preds,
        "model": "visionallity/v1",
    }


@router.get("/v1/usage")
async def usage_self(request: Request) -> dict:
    ctx = _ctx(request)
    s = get_storage().usage_for_key(ctx.key_id, days=7)
    return s


# --- self-service: metrics for key owner (non-admin) ---


@router.get("/v1/keys/self")
async def key_info(request: Request) -> dict:
    ctx = _ctx(request)
    if is_admin_key(ctx.permissions):
        pass
    k = get_storage().get_key_by_id(ctx.key_id)
    if not k:
        raise HTTPException(404, "key not found")
    return {
        "key_id": k.id,
        "name": k.name,
        "user_id": k.user_id,
        "permissions": k.permissions,
    }
