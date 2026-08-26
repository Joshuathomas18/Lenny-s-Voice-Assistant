"""Artifacts, retrieval inspection, and ingestion control.

`/api/search` exists for the evaluator rather than the end user: it exposes the
raw retrieval result — fused score, cosine similarity, which strategy matched,
and whether the grounding gate passed — so a questionable answer can be traced
to its evidence instead of argued about.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Query
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db import pool as db
from app.db import repo
from app.rag.ingest import run_ingestion
from app.rag.search import hybrid_search

log = get_logger("api.artifacts")
router = APIRouter(prefix="/api", tags=["artifacts", "retrieval"])


class ArtifactResponse(BaseModel):
    id: str
    session_id: str
    message_id: int | None = None
    kind: str
    title: str
    content: str
    version: int
    word_count: int | None = None
    sanitized: bool
    scrub_notes: list[str] = Field(default_factory=list)
    created_at: str


@router.get("/sessions/{session_id}/artifacts", response_model=list[ArtifactResponse])
async def list_artifacts(session_id: str) -> list[ArtifactResponse]:
    await repo.get_session(session_id)
    return [ArtifactResponse(**a) for a in await repo.list_artifacts(session_id)]


@router.get("/artifacts/{artifact_id}", response_model=ArtifactResponse)
async def get_artifact(artifact_id: str) -> ArtifactResponse:
    return ArtifactResponse(**await repo.get_artifact(artifact_id))


# ── Retrieval inspection ──────────────────────────────────────────────────────


@router.get("/search")
async def search(
    q: str = Query(min_length=2, max_length=500),
    k: int = Query(8, ge=1, le=30),
    full_text: bool = Query(False, description="Include full chunk text, not a preview."),
) -> dict[str, Any]:
    result = await hybrid_search(q, top_k=k)
    settings = get_settings()
    return {
        "query": q,
        "grounded": result.grounded,
        "gate": {
            "max_similarity": result.max_similarity,
            "min_similarity": settings.retrieval_min_similarity,
            "lexical_hits": result.lexical_hits,
            "verdict": "answer" if result.grounded else "abstain",
        },
        "strategies": result.strategies,
        "hits": [
            {
                "rank": h.rank,
                "score": round(h.score, 6),
                "similarity": round(h.similarity, 4) if h.similarity is not None else None,
                "matched_by": h.matched_by,
                "title": h.title,
                "guest": h.guest,
                "speaker": h.speaker,
                "ts_start": h.ts_start,
                "source_url": h.post_url,
                "source_type": h.source_type,
                "chunk_id": h.chunk_id,
                "text": h.text if full_text else h.text[:320] + ("…" if len(h.text) > 320 else ""),
            }
            for h in result.hits
        ],
    }


# ── Ingestion ─────────────────────────────────────────────────────────────────


class IngestRequest(BaseModel):
    reset: bool = False
    limit: int | None = Field(default=None, ge=1, le=1000)
    include_newsletters: bool | None = None


@router.post("/ingest", status_code=202)
async def trigger_ingest(body: IngestRequest, background: BackgroundTasks) -> dict[str, Any]:
    """Kick off ingestion in the background.

    Returns 202 immediately: a full corpus pass takes minutes on local CPU
    embeddings, which is far longer than any sensible HTTP timeout. Progress is
    tracked in `ingestion_runs` and visible via GET /api/ingest/status.
    """
    settings = get_settings()

    async def _run() -> None:
        try:
            report = await run_ingestion(
                settings,
                reset=body.reset,
                limit=body.limit,
                include_newsletters=body.include_newsletters,
            )
            log.info("ingest.background_complete", **report.as_dict())
        except Exception as exc:
            log.error("ingest.background_failed", error=str(exc))

    background.add_task(_run)
    return {
        "status": "accepted",
        "message": "Ingestion started. Poll GET /api/ingest/status for progress.",
        "reset": body.reset,
    }


@router.get("/ingest/status")
async def ingest_status() -> dict[str, Any]:
    pool = await db.get_pool()
    run = await pool.fetchrow(
        """
        SELECT id, started_at, finished_at, status, docs_seen, docs_added, docs_updated,
               docs_skipped, chunks_written, embed_model, error
          FROM ingestion_runs ORDER BY id DESC LIMIT 1
        """
    )
    counts = await pool.fetchrow(
        """
        SELECT (SELECT count(*) FROM documents) AS documents,
               (SELECT count(*) FROM chunks) AS chunks,
               (SELECT count(*) FROM chunks WHERE embedding IS NOT NULL) AS embedded
        """
    )
    return {
        "index": {
            "documents": counts["documents"],
            "chunks": counts["chunks"],
            "chunks_embedded": counts["embedded"],
            "fully_embedded": counts["chunks"] == counts["embedded"],
        },
        "latest_run": (
            {
                "id": run["id"],
                "status": run["status"],
                "started_at": run["started_at"].isoformat() if run["started_at"] else None,
                "finished_at": run["finished_at"].isoformat() if run["finished_at"] else None,
                "docs_seen": run["docs_seen"],
                "docs_added": run["docs_added"],
                "docs_updated": run["docs_updated"],
                "docs_skipped": run["docs_skipped"],
                "chunks_written": run["chunks_written"],
                "embed_model": run["embed_model"],
                "error": run["error"],
            }
            if run
            else None
        ),
    }
