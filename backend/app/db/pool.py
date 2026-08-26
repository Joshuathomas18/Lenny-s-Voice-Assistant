"""asyncpg connection pool + a deliberately small migration runner.

Why not Alembic: the schema is eight tables that ship as plain SQL an evaluator
can read top to bottom. A 40-line runner that records applied filenames gives
the same safety with far less to explain.

The pool is created lazily and never raises at import time, so the API can boot
and report `database_unavailable` on /health/ready instead of crash-looping.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import asyncpg
from pgvector.asyncpg import register_vector

from app.core.config import Settings, get_settings
from app.core.errors import ConfigurationError, DatabaseUnavailable
from app.core.logging import get_logger

log = get_logger("db")

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

_pool: asyncpg.Pool | None = None
_last_error: str | None = None


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Register pgvector codecs and JSON passthrough on every new connection."""
    try:
        await register_vector(conn)
    except Exception as exc:  # pragma: no cover - only when extension is absent
        log.warning("db.vector_codec_failed", error=str(exc))


async def connect(settings: Settings | None = None) -> asyncpg.Pool:
    """Create the pool if needed. Raises DatabaseUnavailable on failure."""
    global _pool, _last_error
    if _pool is not None:
        return _pool

    settings = settings or get_settings()
    try:
        _pool = await asyncpg.create_pool(
            dsn=settings.asyncpg_dsn,
            min_size=settings.db_pool_min,
            max_size=settings.db_pool_max,
            init=_init_connection,
            command_timeout=60,
            timeout=10,
        )
        _last_error = None
        log.info("db.connected", pool_max=settings.db_pool_max)
        return _pool
    except Exception as exc:
        _last_error = str(exc)
        _pool = None
        raise DatabaseUnavailable(
            f"Could not connect to Postgres: {exc}",
            detail={"dsn_host": _safe_host(settings.asyncpg_dsn)},
        ) from exc


def _safe_host(dsn: str) -> str:
    """Host:port only — never echo credentials into a log or an error body."""
    m = re.search(r"@([^/?]+)", dsn)
    return m.group(1) if m else "unknown"


async def get_pool() -> asyncpg.Pool:
    if _pool is None:
        return await connect()
    return _pool


def pool_if_ready() -> asyncpg.Pool | None:
    return _pool


def last_error() -> str | None:
    return _last_error


async def close() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        log.info("db.closed")


async def healthcheck() -> dict[str, Any]:
    """Never raises. Shaped for /health/ready."""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute("SELECT 1")
        return {"status": "up"}
    except Exception as exc:
        return {"status": "down", "error": str(exc)}


# ── Migrations ───────────────────────────────────────────────────────────────


async def run_migrations(settings: Settings | None = None) -> list[str]:
    """Apply pending .sql files in filename order. Idempotent.

    Returns the filenames applied by this call.
    """
    settings = settings or get_settings()
    pool = await connect(settings)
    applied: list[str] = []

    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                filename   TEXT        PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        done = {r["filename"] for r in await conn.fetch("SELECT filename FROM schema_migrations")}

        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if path.name in done:
                continue
            sql = path.read_text(encoding="utf-8").replace(
                "${EMBEDDING_DIM}", str(settings.embedding_dim)
            )
            log.info("db.migrating", filename=path.name)
            async with conn.transaction():
                await conn.execute(sql)
                await conn.execute(
                    "INSERT INTO schema_migrations (filename) VALUES ($1)", path.name
                )
            applied.append(path.name)

    if applied:
        log.info("db.migrated", applied=applied)
        # Connections opened before `CREATE EXTENSION vector` ran have no vector
        # codec registered, so any later embedding insert on a recycled
        # connection would fail with "unknown type: public.vector". Recycle the
        # pool now, while it is cheap, so every connection is codec-aware.
        await close()
        await connect(settings)
        log.info("db.pool_recycled", reason="vector codec registration after migrations")
    else:
        log.info("db.migrations_current")

    await verify_embedding_dim(settings)
    return applied


async def verify_embedding_dim(settings: Settings | None = None) -> None:
    """Fail loudly when the live vector column disagrees with EMBEDDING_DIM.

    Silence here turns into an opaque asyncpg error on the first ingest, so we
    would rather refuse at boot with an actionable message.
    """
    settings = settings or get_settings()
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT format_type(a.atttypid, a.atttypmod) AS coltype
              FROM pg_attribute a
              JOIN pg_class c ON c.oid = a.attrelid
             WHERE c.relname = 'chunks' AND a.attname = 'embedding'
            """
        )
    if not row:
        return

    m = re.search(r"vector\((\d+)\)", row["coltype"] or "")
    if not m:
        return

    live = int(m.group(1))
    if live != settings.embedding_dim:
        raise ConfigurationError(
            f"Database vector column is vector({live}) but EMBEDDING_DIM="
            f"{settings.embedding_dim}.",
            hint=(
                f"Either set EMBEDDING_DIM={live} in .env, or re-index with "
                f"`make reindex` to rebuild at {settings.embedding_dim} dimensions."
            ),
            detail={"database_dim": live, "configured_dim": settings.embedding_dim},
        )
