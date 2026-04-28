# Visionallity / visionai2026pro API architecture

This document describes the **visionallity** gateway: admin API key lifecycle, permission model, storage, and how clients authenticate.

## Product identifiers

- **API product id**: `visionai2026pro` (config: `VISIONALLITY_PRODUCT`)
- **Gateway name**: `visionallity` (code package `src/visionallity`)
- **Default mount path**: `/visionallity` (config: `VISIONALLITY_MOUNT_PATH`)

## Authentication

- **Header**: `X-API-Key: <raw key once issued>`
- **Raw keys** are shown **once** at creation; only a **peppered HMAC-SHA256** of the raw key is stored.
- **Pepper**: `VISIONALLITY_KEY_PEPPER` (defaults to `API_SECRET_KEY`).

## Roles and permissions

- **User role** (`users.role`): `user` | `admin` (for account semantics).
- **Key permissions** (scopes on the API key record) include:
  - `read` – list categories
  - `classify` – image classification
  - `visionallity:use` – **required** for all protected routes under the gateway
  - `admin:api` – access `/admin/*` (except one-time `POST /admin/bootstrap` when `VISIONALLITY_BOOTSTRAP_TOKEN` is set)

## Storage backends

- **SQLite (default)**: `VISIONALLITY_SQLITE_PATH` (default: `data/visionallity.db` in project)
  - Tables: `users`, `api_key_records`, `api_usage`, `schema_migrations` (+ optional `schema_migrations_log` for file migrations)
- **Firebase / Firestore (optional)**: `VISIONALLITY_STORAGE=firebase` – collections `visionallity_users`, `visionallity_api_keys`, `visionallity_usage`

## SQLite schema (summary)

| Table | Purpose |
|-------|---------|
| `users` | `id`, `email`, `display_name`, `role`, `is_active`, timestamps |
| `api_key_records` | `id`, `key_hash` (unique), `user_id`, `name`, `permissions` (JSON), `expires_at`, `is_active`, usage, `parent_key_id` (rotation) |
| `api_usage` | per-request log: `key_id`, path, method, status, `ts`, `duration_ms` |
| `schema_migrations` | current schema version |

## Operations

- **Bootstrap first admin** (no keys in DB, token required): `POST {mount}/admin/bootstrap` with `bootstrap_token` matching `VISIONALLITY_BOOTSTRAP_TOKEN`
- **Create user**: `POST {mount}/admin/users`
- **Create key**: `POST {mount}/admin/keys` (set `is_admin_key` for admin API access)
- **Revoke key**: `POST {mount}/admin/keys/{key_id}/revoke`
- **Rotate (caller’s key)**: `POST {mount}/admin/keys/rotate`
- **Cleanup expired keys**: `POST {mount}/admin/maintenance/cleanup`
- **Backup DB (SQLite)**: `POST {mount}/admin/maintenance/backup`
- **Public API** (key + `visionallity:use`): `GET {mount}/v1/categories`, `POST {mount}/v1/classify`

## Rate limiting and logging

- **Per-API-key** sliding window in process memory (60s), limit `VISIONALLITY_RATE_LIMIT_PER_MINUTE` (default 120).
- **Request logging** in `api_usage` with status and duration; rotating file log under `VISIONALLITY_LOG_DIR`.

## Authentication flow (sequence)

```mermaid
sequenceDiagram
  participant C as Client
  participant M as Auth middleware
  participant S as Storage
  C->>M: Request + X-API-Key
  M->>S: HMAC(key) lookup
  S-->>M: key record or miss
  alt missing / expired / no visionallity:use
    M-->>C: 401/403/429
  else ok
    M->>M: check admin for /admin/*
    M->>C: forward; log usage
  end
```

## OpenAPI

Interactive docs: `{origin}{mount}/docs` and `{origin}{mount}/openapi.json` on the sub-application when served via `src.visionallity.standalone:app` (root app exposes health at `/` and mounts visionallity at the configured path).
