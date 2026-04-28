"""
Database backup, restore, and schema migration helpers (SQLite).
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List

from visionallity.config import visionallity_config
from visionallity.sqlite_store import SqliteStore


def backup_sqlite(target_path: str | None = None) -> str:
    """Copy visionallity SQLite DB to a timestamped file under BACKUP_DIR."""
    visionallity_config.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    dst = target_path or str(visionallity_config.BACKUP_DIR / f"visionallity_{ts}.db")
    store = SqliteStore(
        visionallity_config.SQLITE_PATH,
        visionallity_config.USAGE_SQLITE_PATH or None,
        key_pepper=visionallity_config.KEY_PEPPER,
    )
    return store.export_sqlite(dst)


def restore_sqlite(backup_path: str) -> str:
    """Replace current DB with a backup file (overwrites)."""
    src = os.path.abspath(backup_path)
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    dst = os.path.abspath(visionallity_config.SQLITE_PATH)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def list_migrations() -> List[Path]:
    d = visionallity_config.MIGRATIONS_DIR
    if not d.is_dir():
        return []
    return sorted(d.glob("*.sql"))


def apply_pending_migrations() -> List[str]:
    """
    Run .sql files in MIGRATIONS_DIR in name order, once per file (tracked in schema_migrations).
    For advanced use; default schema is created in SqliteStore.
    """
    applied: List[str] = []
    if visionallity_config.STORAGE_BACKEND != "sqlite":
        return applied
    path = os.path.abspath(visionallity_config.SQLITE_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations_log (id INTEGER PRIMARY KEY, name TEXT UNIQUE, applied_at TEXT);"
        )
        for sql_file in list_migrations():
            name = sql_file.name
            cur = conn.execute("SELECT 1 FROM schema_migrations_log WHERE name = ?;", (name,))
            if cur.fetchone():
                continue
            script = sql_file.read_text(encoding="utf-8")
            conn.executescript(script)
            conn.execute(
                "INSERT INTO schema_migrations_log (name, applied_at) VALUES (?, ?);",
                (name, datetime.utcnow().isoformat() + "Z"),
            )
            conn.commit()
            applied.append(name)
    finally:
        conn.close()
    return applied
