"""
Optional Firestore backing store for visionallity (same logical model as SQLite).
Document collections: visionallity_users, visionallity_api_keys, visionallity_usage
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from visionallity.key_crypto import hash_api_key_pepper, verify_api_key_raw
from visionallity.sqlite_store import KeyRecord, UserRecord, ValidatedKey
from config.firebase_config import firebase_config

logger = logging.getLogger(__name__)

USERS = "visionallity_users"
KEYS = "visionallity_api_keys"
USAGE = "visionallity_usage"


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _parse_dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def _is_expired(expires_at: Optional[datetime]) -> bool:
    if not expires_at:
        return False
    now = datetime.now(timezone.utc) if expires_at.tzinfo else datetime.utcnow()
    ex = expires_at
    if ex.tzinfo is None:
        ex = ex.replace(tzinfo=timezone.utc) if now.tzinfo else ex
    return (now if now.tzinfo is None else now) > (ex if not ex.tzinfo or now.tzinfo is None else ex)


class FirebaseVisionallityStore:
    SCHEMA_VERSION = 1

    def __init__(self, key_pepper: str):
        self._pepper = key_pepper
        self._db = firebase_config.get_db()
        if not self._db:
            raise RuntimeError("Firebase Firestore not available")

    def upsert_user(
        self,
        user_id: str,
        role: str,
        display_name: Optional[str] = None,
        email: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = _now_iso()
        ref = self._db.collection(USERS).document(user_id)
        data = {
            "id": user_id,
            "email": email,
            "display_name": display_name,
            "role": role,
            "is_active": True,
            "updated_at": now,
        }
        snap = ref.get()
        if not snap.exists:
            data["created_at"] = now
        if extra is not None:
            data["extra"] = extra
        ref.set(data, merge=True)

    def get_user(self, user_id: str) -> Optional[UserRecord]:
        d = self._db.collection(USERS).document(user_id).get()
        if not d.exists:
            return None
        x = d.to_dict() or {}
        return UserRecord(
            id=x.get("id", user_id),
            email=x.get("email"),
            display_name=x.get("display_name"),
            role=x.get("role", "user"),
            is_active=bool(x.get("is_active", True)),
            created_at=_parse_dt(x.get("created_at")) or datetime.utcnow(),
            updated_at=_parse_dt(x.get("updated_at")) or datetime.utcnow(),
            extra=json.dumps(x.get("extra")) if isinstance(x.get("extra"), dict) else (x.get("extra") or ""),
        )

    def list_users(self) -> List[UserRecord]:
        out: List[UserRecord] = []
        for d in self._db.collection(USERS).order_by("created_at").stream():
            x = d.to_dict() or {}
            out.append(
                UserRecord(
                    id=d.id,
                    email=x.get("email"),
                    display_name=x.get("display_name"),
                    role=x.get("role", "user"),
                    is_active=bool(x.get("is_active", True)),
                    created_at=_parse_dt(x.get("created_at")) or datetime.utcnow(),
                    updated_at=_parse_dt(x.get("updated_at")) or datetime.utcnow(),
                    extra="",
                )
            )
        return out

    def set_user_active(self, user_id: str, active: bool) -> bool:
        ref = self._db.collection(USERS).document(user_id)
        if not ref.get().exists:
            return False
        ref.set({"is_active": active, "updated_at": _now_iso()}, merge=True)
        return True

    def create_key(
        self,
        key_id: str,
        raw_key: str,
        name: str,
        user_id: str,
        permissions: List[str],
        expires_at: Optional[datetime],
        ip_whitelist: Optional[str] = None,
        parent_key_id: Optional[str] = None,
    ) -> str:
        h = hash_api_key_pepper(raw_key, self._pepper)
        now = _now_iso()
        ex = None
        if expires_at:
            ex = (
                expires_at.replace(tzinfo=timezone.utc).isoformat()
                if not expires_at.tzinfo
                else expires_at.isoformat()
            )
        doc = {
            "id": key_id,
            "key_hash": h,
            "name": name,
            "user_id": user_id,
            "permissions": permissions,
            "is_active": True,
            "created_at": now,
            "expires_at": ex,
            "last_used": None,
            "last_rotated_at": None,
            "usage_count": 0,
            "parent_key_id": parent_key_id,
            "ip_whitelist": ip_whitelist,
        }
        # Use key_hash as doc id for O(1) index by hash; keep logical id in field
        self._db.collection(KEYS).document(h).set(doc)
        return h

    @staticmethod
    def _row_to_key(data: dict, key_hash: str) -> KeyRecord:
        return KeyRecord(
            id=data.get("id", key_hash),
            key_hash=data.get("key_hash", key_hash),
            name=data.get("name", ""),
            user_id=data.get("user_id", ""),
            permissions=list(data.get("permissions") or []),
            is_active=bool(data.get("is_active", True)),
            created_at=_parse_dt(data.get("created_at")) or datetime.utcnow(),
            expires_at=_parse_dt(data.get("expires_at")),
            last_used=_parse_dt(data.get("last_used")),
            last_rotated_at=_parse_dt(data.get("last_rotated_at")),
            usage_count=int(data.get("usage_count", 0)),
            parent_key_id=data.get("parent_key_id"),
            ip_whitelist=data.get("ip_whitelist"),
        )

    def get_key_by_id(self, key_id: str) -> Optional[KeyRecord]:
        for d in self._db.collection(KEYS).where("id", "==", key_id).limit(1).stream():
            return self._row_to_key(d.to_dict() or {}, d.id)
        return None

    def find_key_by_raw(self, raw_key: str) -> Optional[ValidatedKey]:
        if not raw_key:
            return None
        h = hash_api_key_pepper(raw_key, self._pepper)
        ref = self._db.collection(KEYS).document(h).get()
        if not ref.exists:
            return None
        data = ref.to_dict() or {}
        if not verify_api_key_raw(self._pepper, raw_key, data.get("key_hash", h)):
            return None
        ex = _parse_dt(data.get("expires_at"))
        if _is_expired(ex):
            return None
        u = self.get_user(data.get("user_id", ""))
        if u and not u.is_active:
            return None
        if not data.get("is_active", True):
            return None
        return ValidatedKey(
            id=data.get("id", ""),
            user_id=data.get("user_id", ""),
            name=data.get("name", ""),
            permissions=list(data.get("permissions") or []),
            is_active=bool(data.get("is_active", True)),
            created_at=_parse_dt(data.get("created_at")) or datetime.utcnow(),
            expires_at=ex,
            key_hash=data.get("key_hash", h),
            last_used=_parse_dt(data.get("last_used")),
            usage_count=int(data.get("usage_count", 0)),
        )

    def list_keys_for_user(self, user_id: str) -> List[KeyRecord]:
        out: List[KeyRecord] = []
        for d in self._db.collection(KEYS).where("user_id", "==", user_id).stream():
            out.append(self._row_to_key(d.to_dict() or {}, d.id))
        return out

    def set_key_active(self, key_id: str, active: bool) -> bool:
        k = self.get_key_by_id(key_id)
        if not k:
            return False
        ref = self._db.collection(KEYS).document(k.key_hash)
        ref.set({"is_active": active}, merge=True)
        return True

    def update_key_usage(
        self, key_id: str, last_used: Optional[datetime] = None, inc: int = 1
    ) -> None:
        k = self.get_key_by_id(key_id)
        if not k:
            return
        ref = self._db.collection(KEYS).document(k.key_hash)
        data = ref.get()
        d = (data.to_dict() or {}) if data.exists else {}
        cnt = int(d.get("usage_count", 0)) + inc
        ref.set(
            {
                "last_used": (last_used or datetime.utcnow()).replace(microsecond=0).isoformat() + "Z",
                "usage_count": cnt,
            },
            merge=True,
        )

    def mark_expired_keys_inactive(self) -> int:
        n = 0
        for d in self._db.collection(KEYS).where("is_active", "==", True).stream():
            x = d.to_dict() or {}
            ex = _parse_dt(x.get("expires_at"))
            if ex and _is_expired(ex):
                self._db.collection(KEYS).document(d.id).set({"is_active": False}, merge=True)
                n += 1
        return n

    def count_keys(self) -> int:
        n = 0
        for _ in self._db.collection(KEYS).stream():
            n += 1
        return n

    def log_usage(
        self,
        key_id: str,
        user_id: Optional[str],
        key_prefix: str,
        ip: str,
        method: str,
        path: str,
        status_code: int,
        duration_ms: float = 0.0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._db.collection(USAGE).add(
            {
                "key_id": key_id,
                "user_id": user_id,
                "key_prefix": key_prefix,
                "ip": ip,
                "method": method,
                "path": path,
                "status_code": status_code,
                "ts": _now_iso(),
                "duration_ms": duration_ms,
                "extra": extra,
            }
        )

    def usage_for_key(self, key_id: str, days: int = 7) -> Dict[str, Any]:
        out = []
        for d in self._db.collection(USAGE).where("key_id", "==", key_id).limit(200).stream():
            out.append({"id": d.id, **(d.to_dict() or {})})
        return {"rows": out, "count": len(out)}

    def get_schema_version(self) -> int:
        d = self._db.collection("visionallity_meta").document("schema").get()
        if d.exists and d.to_dict():
            return int(d.to_dict().get("version", self.SCHEMA_VERSION))
        self._db.collection("visionallity_meta").document("schema").set({"version": self.SCHEMA_VERSION})
        return self.SCHEMA_VERSION

    def export_sqlite(self, target_path: str) -> str:
        raise NotImplementedError("Use SQLite backend for file export, or use Firebase console backup")
