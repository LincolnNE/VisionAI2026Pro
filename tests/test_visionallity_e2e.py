"""
E2E: bootstrap, admin vs user, auth, rate limit. Temp SQLite per test.
"""

from __future__ import annotations

import importlib
import os
import tempfile
import uuid
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from visionallity.key_crypto import generate_raw_key
from visionallity.roles import APIRole, DEFAULT_USER_PERMISSIONS, Permission


def _db_path() -> str:
    t = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    p = t.name
    t.close()
    return p


def _fake_classifier():
    m = MagicMock()
    m.get_categories.return_value = ["a", "b"]
    m.search_categories.side_effect = lambda q, top_k: ["a"]
    m.predict.return_value = [{"label": "a", "score": 0.9}]
    return m


def _reload_visionallity():
    import visionallity.config as c
    import visionallity.middleware_stack as m
    import visionallity.store_factory as s
    import visionallity.standalone as st

    for mod in (c, s, m, st):
        importlib.reload(mod)


@pytest.fixture
def vapp(monkeypatch):
    db = _db_path()
    monkeypatch.setenv("VISIONALLITY_SQLITE_PATH", db)
    monkeypatch.setenv("VISIONALLITY_STORAGE", "sqlite")
    monkeypatch.setenv("VISIONALLITY_KEY_PEPPER", "test-pepper-32-chars-minimum-ok-xxx")
    monkeypatch.setenv("VISIONALLITY_RATE_LIMIT_PER_MINUTE", "5")
    monkeypatch.setenv("VISIONALLITY_BOOTSTRAP_TOKEN", "bootstrap-test-token-123")
    monkeypatch.setenv("VISIONALLITY_MOUNT_PATH", "/visionallity")
    _reload_visionallity()
    from visionallity import standalone

    return standalone.app, db


@pytest.mark.asyncio
async def test_bootstrap_admin_isolation_user_access(vapp):
    app, db = vapp
    m = "/visionallity"
    try:
        transport = ASGITransport(app=app)
        base = "http://test"
        async with AsyncClient(transport=transport, base_url=base) as ac:
            r0 = await ac.get(f"{m}/health")
            assert r0.status_code == 200
            r = await ac.post(
                f"{m}/admin/bootstrap",
                json={
                    "bootstrap_token": "bootstrap-test-token-123",
                    "admin_email": "a@example.com",
                    "display_name": "Admin",
                },
            )
            assert r.status_code == 200, r.text
            admin_key = r.json()["api_key"]
            r2 = await ac.get(
                f"{m}/admin/users",
                headers={"X-API-Key": admin_key},
            )
            assert r2.status_code == 200
        from visionallity.store_factory import get_storage

        store = get_storage()
        uid = "u_" + uuid.uuid4().hex[:8]
        store.upsert_user(uid, APIRole.USER.value, display_name="U", email="u@ex.com")
        kid = str(uuid.uuid4())
        raw = generate_raw_key()
        perms = sorted(
            set(DEFAULT_USER_PERMISSIONS)
            | {Permission.CLASSIFY.value, Permission.READ.value}
        )
        store.create_key(
            kid, raw, "ukey", uid, perms, datetime.utcnow() + timedelta(days=30), None, None
        )
        async with AsyncClient(transport=transport, base_url=base) as ac:
            r3 = await ac.get(
                f"{m}/admin/users",
                headers={"X-API-Key": raw},
            )
            assert r3.status_code == 403
            with patch("visionallity.routes.get_classifier", new=_fake_classifier):
                r4 = await ac.get(
                    f"{m}/v1/categories",
                    headers={"X-API-Key": raw},
                )
                assert r4.status_code == 200, r4.text
            r5 = await ac.get(f"{m}/v1/categories")
            assert r5.status_code == 401
    finally:
        if os.path.isfile(db):
            os.unlink(db)


@pytest.mark.asyncio
async def test_rate_limit_429(monkeypatch):
    db = _db_path()
    monkeypatch.setenv("VISIONALLITY_SQLITE_PATH", db)
    monkeypatch.setenv("VISIONALLITY_STORAGE", "sqlite")
    monkeypatch.setenv("VISIONALLITY_KEY_PEPPER", "pepper-rl-2-x-xxxxxxxxxxxxxx")
    monkeypatch.setenv("VISIONALLITY_RATE_LIMIT_PER_MINUTE", "2")
    monkeypatch.setenv("VISIONALLITY_MOUNT_PATH", "/visionallity")
    _reload_visionallity()
    import visionallity.middleware_stack as ms

    ms._LIMIT = 2
    from visionallity.standalone import app
    from visionallity.store_factory import get_storage

    m = "/visionallity"
    store = get_storage()
    uid = "ru_" + uuid.uuid4().hex[:8]
    store.upsert_user(uid, APIRole.USER.value)
    kid = str(uuid.uuid4())
    raw = generate_raw_key()
    perms = sorted(
        set(DEFAULT_USER_PERMISSIONS)
        | {Permission.CLASSIFY.value, Permission.READ.value}
    )
    store.create_key(
        kid, raw, "rkey", uid, perms, datetime.utcnow() + timedelta(days=1), None, None
    )
    transport = ASGITransport(app=app)
    base = "http://test"
    try:
        async with AsyncClient(transport=transport, base_url=base) as ac:
            with patch("visionallity.routes.get_classifier", new=_fake_classifier):
                for _ in range(2):
                    r = await ac.get(
                        f"{m}/v1/categories",
                        headers={"X-API-Key": raw},
                    )
                    assert r.status_code == 200, r.text
                r3 = await ac.get(
                    f"{m}/v1/categories",
                    headers={"X-API-Key": raw},
                )
                assert r3.status_code == 429, r3.text
    finally:
        if os.path.isfile(db):
            os.unlink(db)
