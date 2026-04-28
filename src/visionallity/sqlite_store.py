"""
SQLite storage for users, API keys (hashed), permissions, and usage logs.
Schema version tracked for migrations.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Tuple

from visionallity.key_crypto import hash_api_key_pepper, verify_api_key_raw


@dataclass
class UserRecord:
    id: str
    email: Optional[str]
    display_name: Optional[str]
    role: str
    is_active: bool
    created_at: datetime
    updated_at: datetime
    extra: str


@dataclass
class KeyRecord:
    id: str
    key_hash: str
    name: str
    user_id: str
    permissions: List[str]
    is_active: bool
    created_at: datetime
    expires_at: Optional[datetime]
    last_used: Optional[datetime]
    last_rotated_at: Optional[datetime]
    usage_count: int
    parent_key_id: Optional[str]  # rotation chain
    ip_whitelist: Optional[str]


@dataclass
class ValidatedKey:
    id: str
    user_id: str
    name: str
    permissions: List[str]
    is_active: bool
    created_at: datetime
    expires_at: Optional[datetime]
    key_hash: str
    last_used: Optional[datetime]
    usage_count: int


def _now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _parse_dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


class SqliteStore:
    SCHEMA_VERSION = 1

    def __init__(self, path: str, usage_path: Optional[str] = None, key_pepper: str = "default"):
        self._path = path
        self._usage_path = usage_path or path
        self._pepper = key_pepper
        self._lock = threading.RLock()
        d = os.path.dirname(os.path.abspath(self._path))
        os.makedirs(d, exist_ok=True)
        if self._usage_path != self._path:
            d2 = os.path.dirname(os.path.abspath(self._usage_path))
            os.makedirs(d2, exist_ok=True)
        self._init()

    @contextmanager
    def _conn(self, main: bool = True) -> Iterator[sqlite3.Connection]:
        path = self._path if main else self._usage_path
        conn = sqlite3.connect(path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
        finally:
            conn.close()

    def _init(self) -> None:
        with self._lock:
            with self._conn(True) as c:
                c.executescript(
                    """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    id INTEGER PRIMARY KEY,
                    version INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT,
                    display_name TEXT,
                    role TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    extra TEXT
                );
                CREATE TABLE IF NOT EXISTS api_key_records (
                    id TEXT PRIMARY KEY,
                    key_hash TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    permissions TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    last_used TEXT,
                    last_rotated_at TEXT,
                    usage_count INTEGER NOT NULL DEFAULT 0,
                    parent_key_id TEXT,
                    ip_whitelist TEXT,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_keys_user ON api_key_records (user_id);
                CREATE INDEX IF NOT EXISTS idx_keys_hash ON api_key_records (key_hash);
                """
                )
                c.commit()
        # usage in same or separate file
        with self._lock:
            with self._conn(False) as c:
                c.executescript(
                    """
                CREATE TABLE IF NOT EXISTS api_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key_id TEXT NOT NULL,
                    api_key_hash_prefix TEXT,
                    user_id TEXT,
                    ip_address TEXT,
                    method TEXT,
                    path TEXT,
                    status_code INTEGER,
                    ts TEXT NOT NULL,
                    duration_ms REAL,
                    extra TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_usage_key_ts
                  ON api_usage (key_id, ts);
                """
                )
                c.commit()
        with self._lock:
            with self._conn(True) as c:
                cur = c.execute("SELECT version FROM schema_migrations ORDER BY id DESC LIMIT 1;")
                row = cur.fetchone()
                if row is None:
                    c.execute(
                        "INSERT INTO schema_migrations (version) VALUES (?);",
                        (self.SCHEMA_VERSION,),
                    )
                    c.commit()

    # --- users ---
    def upsert_user(
        self,
        user_id: str,
        role: str,
        display_name: Optional[str] = None,
        email: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        ts = _now()
        extra_s = json.dumps(extra) if extra is not None else None
        with self._lock:
            with self._conn(True) as c:
                c.execute(
                    """
                INSERT INTO users (id, email, display_name, role, is_active, created_at, updated_at, extra)
                VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                  email=excluded.email,
                  display_name=excluded.display_name,
                  role=excluded.role,
                  updated_at=excluded.updated_at,
                  extra=COALESCE(excluded.extra, users.extra)
                """,
                    (user_id, email, display_name, role, ts, ts, extra_s),
                )
                c.commit()

    def get_user(self, user_id: str) -> Optional[UserRecord]:
        with self._lock:
            with self._conn(True) as c:
                row = c.execute("SELECT * FROM users WHERE id = ?;", (user_id,)).fetchone()
        if not row:
            return None
        return UserRecord(
            id=row["id"],
            email=row["email"],
            display_name=row["display_name"],
            role=row["role"],
            is_active=bool(row["is_active"]),
            created_at=_parse_dt(row["created_at"]) or datetime.utcnow(),
            updated_at=_parse_dt(row["updated_at"]) or datetime.utcnow(),
            extra=row["extra"] or "",
        )

    def list_users(self) -> List[UserRecord]:
        with self._lock:
            with self._conn(True) as c:
                rows = c.execute("SELECT * FROM users ORDER BY created_at;").fetchall()
        out: List[UserRecord] = []
        for row in rows:
            out.append(
                UserRecord(
                    id=row["id"],
                    email=row["email"],
                    display_name=row["display_name"],
                    role=row["role"],
                    is_active=bool(row["is_active"]),
                    created_at=_parse_dt(row["created_at"]) or datetime.utcnow(),
                    updated_at=_parse_dt(row["updated_at"]) or datetime.utcnow(),
                    extra=row["extra"] or "",
                )
            )
        return out

    def set_user_active(self, user_id: str, active: bool) -> bool:
        with self._lock:
            with self._conn(True) as c:
                cur = c.execute(
                    "UPDATE users SET is_active = ?, updated_at = ? WHERE id = ?",
                    (1 if active else 0, _now(), user_id),
                )
                c.commit()
                return cur.rowcount > 0

    # --- keys ---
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
        with self._lock:
            with self._conn(True) as c:
                c.execute(
                    """
                INSERT INTO api_key_records (
                    id, key_hash, name, user_id, permissions, is_active,
                    created_at, expires_at, last_used, last_rotated_at, usage_count,
                    parent_key_id, ip_whitelist
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, NULL, NULL, 0, ?, ?)
                """,
                    (
                        key_id,
                        h,
                        name,
                        user_id,
                        json.dumps(permissions),
                        _now(),
                        expires_at.replace(microsecond=0).isoformat() if expires_at else None,
                        parent_key_id,
                        ip_whitelist,
                    ),
                )
                c.commit()
        return h

    def _row_to_key(self, row: sqlite3.Row) -> KeyRecord:
        return KeyRecord(
            id=row["id"],
            key_hash=row["key_hash"],
            name=row["name"],
            user_id=row["user_id"],
            permissions=json.loads(row["permissions"] or "[]"),
            is_active=bool(row["is_active"]),
            created_at=_parse_dt(row["created_at"]) or datetime.utcnow(),
            expires_at=_parse_dt(row["expires_at"]),
            last_used=_parse_dt(row["last_used"]),
            last_rotated_at=_parse_dt(row["last_rotated_at"]),
            usage_count=int(row["usage_count"] or 0),
            parent_key_id=row["parent_key_id"],
            ip_whitelist=row["ip_whitelist"],
        )

    def find_key_by_raw(self, raw_key: str) -> Optional[ValidatedKey]:
        if not raw_key:
            return None
        h = hash_api_key_pepper(raw_key, self._pepper)
        with self._lock:
            with self._conn(True) as c:
                row = c.execute(
                    "SELECT * FROM api_key_records WHERE key_hash = ? AND is_active = 1",
                    (h,),
                ).fetchone()
        if not row:
            # Defensive: linear scan is wrong for production; we rely on unique hash index
            return None
        return self._validate_row(row, raw_key)

    def get_key_by_id(self, key_id: str) -> Optional[KeyRecord]:
        with self._lock:
            with self._conn(True) as c:
                row = c.execute("SELECT * FROM api_key_records WHERE id = ?;", (key_id,)).fetchone()
        if not row:
            return None
        return self._row_to_key(row)

    @staticmethod
    def _is_expired(expires_at: Optional[datetime]) -> bool:
        if not expires_at:
            return False
        now = datetime.utcnow()
        ex = expires_at.replace(tzinfo=None) if expires_at.tzinfo else expires_at
        return now > ex

    def _validate_row(self, row: sqlite3.Row, raw_key: str) -> Optional[ValidatedKey]:
        if not verify_api_key_raw(self._pepper, raw_key, row["key_hash"]):
            return None
        ex = _parse_dt(row["expires_at"])
        if self._is_expired(ex):
            return None
        u = self.get_user(row["user_id"])
        if u and not u.is_active:
            return None
        return ValidatedKey(
            id=row["id"],
            user_id=row["user_id"],
            name=row["name"],
            permissions=json.loads(row["permissions"] or "[]"),
            is_active=bool(row["is_active"]),
            created_at=_parse_dt(row["created_at"]) or datetime.utcnow(),
            expires_at=ex,
            key_hash=row["key_hash"],
            last_used=_parse_dt(row["last_used"]),
            usage_count=int(row["usage_count"] or 0),
        )

    def list_keys_for_user(self, user_id: str) -> List[KeyRecord]:
        with self._lock:
            with self._conn(True) as c:
                rows = c.execute(
                    "SELECT * FROM api_key_records WHERE user_id = ? ORDER BY created_at DESC;",
                    (user_id,),
                ).fetchall()
        return [self._row_to_key(r) for r in rows]

    def set_key_active(self, key_id: str, active: bool) -> bool:
        with self._lock:
            with self._conn(True) as c:
                cur = c.execute(
                    "UPDATE api_key_records SET is_active = ? WHERE id = ?",
                    (1 if active else 0, key_id),
                )
                c.commit()
                return cur.rowcount > 0

    def update_key_usage(
        self, key_id: str, last_used: Optional[datetime] = None, inc: int = 1
    ) -> None:
        ts = last_used or datetime.utcnow()
        ts_s = ts.replace(microsecond=0).isoformat() + "Z"
        with self._lock:
            with self._conn(True) as c:
                c.execute(
                    "UPDATE api_key_records SET last_used = ?, usage_count = usage_count + ? WHERE id = ?",
                    (ts_s, inc, key_id),
                )
                c.commit()

    def count_keys(self) -> int:
        with self._lock:
            with self._conn(True) as c:
                n = c.execute("SELECT COUNT(*) AS c FROM api_key_records;").fetchone()["c"]
        return int(n or 0)

    def mark_expired_keys_inactive(self) -> int:
        n = 0
        with self._lock:
            with self._conn(True) as c:
                now = _now()
                cur = c.execute(
                    """
                UPDATE api_key_records
                SET is_active = 0
                WHERE is_active = 1 AND expires_at IS NOT NULL AND datetime(expires_at) < datetime(?)
                """,
                    (now,),
                )
                c.commit()
                n = cur.rowcount
        return n

    # usage logging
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
        with self._lock:
            with self._conn(False) as c:
                c.execute(
                    """
                INSERT INTO api_usage (
                    key_id, api_key_hash_prefix, user_id, ip_address, method, path, status_code, ts, duration_ms, extra
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        key_id,
                        key_prefix,
                        user_id,
                        ip,
                        method,
                        path,
                        status_code,
                        _now(),
                        duration_ms,
                        json.dumps(extra) if extra else None,
                    ),
                )
                c.commit()

    def usage_for_key(self, key_id: str, days: int = 7) -> Dict[str, Any]:
        # Store ts as sortable ISO strings; keep query simple
        with self._lock:
            with self._conn(False) as c:
                rows = c.execute(
                    """
                SELECT * FROM api_usage
                WHERE key_id = ?
                ORDER BY id DESC
                LIMIT 500
                """,
                    (key_id,),
                ).fetchall()
        return {
            "rows": [dict(r) for r in rows],
            "count": len(rows),
        }

    def export_sqlite(self, target_path: str) -> str:
        import shutil
        dst = os.path.abspath(target_path)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with self._lock:
            shutil.copy2(self._path, dst)
        return dst

    def get_schema_version(self) -> int:
        with self._lock:
            with self._conn(True) as c:
                row = c.execute("SELECT version FROM schema_migrations ORDER BY id DESC LIMIT 1;").fetchone()
        return int(row[0] if row else 0)
