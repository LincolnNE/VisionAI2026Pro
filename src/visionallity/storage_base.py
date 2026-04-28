from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from visionallity.sqlite_store import KeyRecord, UserRecord, ValidatedKey


@runtime_checkable
class KeyStorage(Protocol):
    def upsert_user(
        self,
        user_id: str,
        role: str,
        display_name: Optional[str] = None,
        email: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None: ...

    def get_user(self, user_id: str) -> Optional[UserRecord]: ...
    def list_users(self) -> List[UserRecord]: ...
    def set_user_active(self, user_id: str, active: bool) -> bool: ...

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
    ) -> str: ...

    def find_key_by_raw(self, raw_key: str) -> Optional[ValidatedKey]: ...
    def get_key_by_id(self, key_id: str) -> Optional[KeyRecord]: ...
    def list_keys_for_user(self, user_id: str) -> List[KeyRecord]: ...
    def set_key_active(self, key_id: str, active: bool) -> bool: ...
    def update_key_usage(
        self, key_id: str, last_used: Optional[datetime] = None, inc: int = 1
    ) -> None: ...

    def mark_expired_keys_inactive(self) -> int: ...
    def count_keys(self) -> int: ...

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
    ) -> None: ...

    def usage_for_key(self, key_id: str, days: int = 7) -> Dict[str, Any]: ...
    def get_schema_version(self) -> int: ...
    def export_sqlite(self, target_path: str) -> str: ...  # only sqlite supports
