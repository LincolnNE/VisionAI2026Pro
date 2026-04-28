"""
Normalized API key roles and permission strings for shared validation.
"""

from __future__ import annotations

from enum import Enum
from typing import AbstractSet, FrozenSet, List, Optional


class APIRole(str, Enum):
    """Application role stored on users and implied by some API key flows."""

    USER = "user"
    ADMIN = "admin"


# Permission scopes attached to API keys (comma or list in storage).
class Permission(str, Enum):
    READ = "read"
    CLASSIFY = "classify"
    CATEGORIES_WRITE = "categories:write"
    FEEDBACK = "feedback"
    # Admin key should include this to call admin HTTP routes.
    ADMIN_API = "admin:api"
    VISIONALLITY_USE = "visionallity:use"


# Default permissions for new user keys (public API).
DEFAULT_USER_PERMISSIONS: FrozenSet[str] = frozenset(
    {Permission.READ.value, Permission.CLASSIFY.value, Permission.VISIONALLITY_USE.value}
)

# All permissions an admin key may hold (for documentation / validation of admin operations).
ADMIN_FULL_PERMISSIONS: FrozenSet[str] = frozenset(
    {
        Permission.READ.value,
        Permission.CLASSIFY.value,
        Permission.CATEGORIES_WRITE.value,
        Permission.FEEDBACK.value,
        Permission.ADMIN_API.value,
        Permission.VISIONALLITY_USE.value,
    }
)


def normalize_permissions(raw: Optional[List[str]]) -> List[str]:
    if not raw:
        return []
    return sorted({p.strip() for p in raw if p and p.strip()})


def is_admin_key(permissions: AbstractSet[str]) -> bool:
    return Permission.ADMIN_API.value in permissions
