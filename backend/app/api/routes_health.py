"""Health endpoints.

Two, with different jobs:

* `/health` — liveness. Cheap, no dependencies. Docker restarts on this, so it
  must not fail because Postgres blinked.
* `/health/ready` — readiness. Actually probes the database, the chat provider,
  the embedding provider and the index, and returns 503 when the system cannot
  serve a grounded answer. This is the endpoint to look at when something is
  wrong: each component reports its own status, error and remediation hint.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Response

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db import pool as db
from app.llm.factory import build_embedding_provider, get_chat_provider

log = get_logger("health")
router = APIRouter(tags=["health"])

SERVICE = "lenny-growth-assistant-api"
VERSION = "0.1.0"


@router.get("/health", summary="Liveness — is the process up?")
async def health() -> dict[str, Any]:
    return {"status": "ok", "service": SERVICE, "version": VERSION}


async def _index_stats() -> dict[str, Any]:
    """Corpus counts. Tolerates a database that has not been migrated yet."""
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT (SELECT count(*) FROM documents)                          AS documents,
                       (SELECT count(*) FROM chunks)                             AS chunks,
                       (SELECT count(*) FROM chunks WHERE embedding IS NOT NULL) AS embedded,
                       (SELECT max(finished_at) FROM ingestion_runs
                         WHERE status = 'succeeded')                             AS last_ingest
                """
            )
        embedded = row["embedded"] or 0
        chunks = row["chunks"] or 0
        if chunks == 0:
            status = "empty"
        elif embedded < chunks:
            status = "degraded"  # lexical search works, vector search partial
        else:
            status = "up"
        return {
            "status": status,
            "documents": row["documents"] or 0,
            "chunks": chunks,
            "chunks_embedded": embedded,
            "last_successful_ingest": row["last_ingest"].isoformat() if row["last_ingest"] else None,
            **(
                {"hint": "Corpus is empty. Run `make ingest` or POST /api/ingest."}
                if chunks == 0
                else {}
            ),
        }
    except Exception as exc:
        return {"status": "unknown", "error": str(exc)}


@router.get("/health/ready", summary="Readiness — can we serve a grounded answer?")
async def ready(response: Response) -> dict[str, Any]:
    settings = get_settings()

    async def _safe(coro: Any, label: str) -> dict[str, Any]:
        try:
            return await asyncio.wait_for(coro, timeout=12.0)
        except TimeoutError:
            return {"status": "down", "error": f"{label} health check timed out"}
        except Exception as exc:
            return {"status": "down", "error": str(exc)}

    chat = get_chat_provider(settings)
    embedder = build_embedding_provider(settings)

    database, index, chat_health, embed_health = await asyncio.gather(
        _safe(db.healthcheck(), "database"),
        _safe(_index_stats(), "index"),
        _safe(chat.health(), "chat provider"),
        _safe(embedder.health(), "embedding provider"),
    )

    components = {
        "database": database,
        "index": index,
        "chat_provider": {"provider": chat.name, "model": chat.model, **chat_health},
        "embedding_provider": {
            "provider": embedder.name,
            "model": embedder.model,
            **embed_health,
        },
    }

    warnings: list[str] = []
    if mismatch := settings.embedding_dim_mismatch:
        warnings.append(mismatch)
    if db.last_error():
        warnings.append(f"Last database error: {db.last_error()}")

    # Grounded answers need the DB, a populated index and a chat model.
    # A down embedding provider is degraded-not-dead: lexical search still runs.
    critical_ok = (
        database.get("status") == "up"
        and index.get("status") in ("up", "degraded")
        and chat_health.get("status") in ("up", "degraded")
    )
    degraded = any(c.get("status") == "degraded" for c in components.values()) or bool(warnings)

    status = "ready" if critical_ok and not degraded else "degraded" if critical_ok else "not_ready"
    if not critical_ok:
        response.status_code = 503

    return {
        "status": status,
        "service": SERVICE,
        "version": VERSION,
        "components": components,
        "warnings": warnings,
    }
