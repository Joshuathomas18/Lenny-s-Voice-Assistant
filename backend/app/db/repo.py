"""Data access for chat, citations and artifacts.

Plain SQL in one module rather than an ORM spread across model classes: every
query an evaluator needs to understand is visible here, and the hybrid search in
`app/rag/search.py` was never going to be expressible through an ORM anyway.

Session isolation is enforced at the query level — history is always fetched
`WHERE session_id = $1`, and there is no code path that reads messages without a
session filter. That is the mechanism behind "each session maintains independent
context", and it is what `tests/test_sessions.py` pins.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any
from uuid import UUID

from app.core.errors import NotFound
from app.db import pool as db
from app.llm.base import Message


@dataclass(slots=True)
class SessionRow:
    id: str
    title: str
    user_label: str | None
    provider: str | None
    model: str | None
    metadata: dict
    created_at: str
    updated_at: str
    message_count: int = 0

    @classmethod
    def from_record(cls, r: Any) -> SessionRow:
        meta = r["metadata"]
        keys = r.keys()
        return cls(
            id=str(r["id"]),
            title=r["title"],
            user_label=r["user_label"],
            provider=r["provider"],
            model=r["model"],
            metadata=json.loads(meta) if isinstance(meta, str) else (meta or {}),
            created_at=r["created_at"].isoformat(),
            updated_at=r["updated_at"].isoformat(),
            message_count=r["message_count"] if "message_count" in keys else 0,
        )

    def as_dict(self) -> dict:
        """`slots=True` dataclasses have no __dict__, so expose one explicitly."""
        return asdict(self)


# ── Sessions ────────────────────────────────────────────────────────────────


async def create_session(
    *,
    title: str = "New chat",
    user_label: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    metadata: dict | None = None,
) -> SessionRow:
    pool = await db.get_pool()
    row = await pool.fetchrow(
        """
        INSERT INTO sessions (title, user_label, provider, model, metadata)
        VALUES ($1, $2, $3, $4, $5::jsonb)
        RETURNING id, title, user_label, provider, model, metadata, created_at, updated_at
        """,
        title,
        user_label,
        provider,
        model,
        json.dumps(metadata or {}),
    )
    return SessionRow.from_record(row)


async def list_sessions(limit: int = 50, offset: int = 0) -> list[SessionRow]:
    pool = await db.get_pool()
    rows = await pool.fetch(
        """
        SELECT s.id, s.title, s.user_label, s.provider, s.model, s.metadata,
               s.created_at, s.updated_at,
               (SELECT count(*) FROM messages m WHERE m.session_id = s.id) AS message_count
          FROM sessions s
         ORDER BY s.updated_at DESC
         LIMIT $1 OFFSET $2
        """,
        limit,
        offset,
    )
    return [SessionRow.from_record(r) for r in rows]


async def get_session(session_id: str | UUID) -> SessionRow:
    pool = await db.get_pool()
    row = await pool.fetchrow(
        """
        SELECT s.id, s.title, s.user_label, s.provider, s.model, s.metadata,
               s.created_at, s.updated_at,
               (SELECT count(*) FROM messages m WHERE m.session_id = s.id) AS message_count
          FROM sessions s
         WHERE s.id = $1
        """,
        _uuid(session_id),
    )
    if row is None:
        raise NotFound(f"Session {session_id} does not exist.")
    return SessionRow.from_record(row)


async def delete_session(session_id: str | UUID) -> None:
    pool = await db.get_pool()
    deleted = await pool.execute("DELETE FROM sessions WHERE id = $1", _uuid(session_id))
    if deleted.endswith(" 0"):
        raise NotFound(f"Session {session_id} does not exist.")


async def rename_session_if_default(session_id: str | UUID, first_user_message: str) -> None:
    """Give a new session a human title from its opening question."""
    title = first_user_message.strip().splitlines()[0][:70] or "New chat"
    pool = await db.get_pool()
    await pool.execute(
        "UPDATE sessions SET title = $2, updated_at = now() WHERE id = $1 AND title = 'New chat'",
        _uuid(session_id),
        title,
    )


async def touch_session(session_id: str | UUID, *, provider: str, model: str) -> None:
    pool = await db.get_pool()
    await pool.execute(
        """
        UPDATE sessions SET updated_at = now(), provider = $2, model = $3 WHERE id = $1
        """,
        _uuid(session_id),
        provider,
        model,
    )


# ── Messages ────────────────────────────────────────────────────────────────


async def add_message(
    session_id: str | UUID,
    *,
    role: str,
    content: str,
    skill: str | None = None,
    grounded: bool | None = None,
    provider: str | None = None,
    model: str | None = None,
    runtime: str | None = None,
    prompt_tokens: int | None = None,
    output_tokens: int | None = None,
    latency_ms: int | None = None,
    metadata: dict | None = None,
) -> int:
    pool = await db.get_pool()
    return await pool.fetchval(
        """
        INSERT INTO messages (session_id, role, content, skill, grounded, provider, model,
                              runtime, prompt_tokens, output_tokens, latency_ms, metadata)
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12::jsonb)
        RETURNING id
        """,
        _uuid(session_id),
        role,
        content,
        skill,
        grounded,
        provider,
        model,
        runtime,
        prompt_tokens,
        output_tokens,
        latency_ms,
        json.dumps(metadata or {}),
    )


async def get_messages(session_id: str | UUID, limit: int = 200) -> list[dict]:
    """Full turn history with citations attached, oldest first."""
    pool = await db.get_pool()
    rows = await pool.fetch(
        """
        SELECT id, role, content, skill, grounded, provider, model, runtime,
               prompt_tokens, output_tokens, latency_ms, metadata, created_at
          FROM messages
         WHERE session_id = $1
         ORDER BY id
         LIMIT $2
        """,
        _uuid(session_id),
        limit,
    )
    if not rows:
        return []

    ids = [r["id"] for r in rows]
    cites = await pool.fetch(
        """
        SELECT message_id, marker, title, guest, speaker, ts_start, source_url,
               source_type, score, rank, chunk_id, document_id
          FROM citations
         WHERE message_id = ANY($1::bigint[])
         ORDER BY message_id, rank
        """,
        ids,
    )
    by_message: dict[int, list[dict]] = {}
    for c in cites:
        # `.keys()` is required, not redundant: `in` on an asyncpg Record tests
        # its *values*, so the usual `key in record` idiom would be wrong here.
        by_message.setdefault(c["message_id"], []).append(
            {k: c[k] for k in c.keys() if k != "message_id"}  # noqa: SIM118
        )

    out = []
    for r in rows:
        meta = r["metadata"]
        out.append(
            {
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "skill": r["skill"],
                "grounded": r["grounded"],
                "provider": r["provider"],
                "model": r["model"],
                "runtime": r["runtime"],
                "prompt_tokens": r["prompt_tokens"],
                "output_tokens": r["output_tokens"],
                "latency_ms": r["latency_ms"],
                "metadata": json.loads(meta) if isinstance(meta, str) else (meta or {}),
                "created_at": r["created_at"].isoformat(),
                "citations": by_message.get(r["id"], []),
            }
        )
    return out


async def get_history_for_model(
    session_id: str | UUID, *, max_turns: int = 8
) -> list[Message]:
    """Recent turns as provider-agnostic messages.

    Only the last `max_turns` exchanges are replayed. A local 3B model has a
    modest context window that retrieved transcript context must fit into, and
    old turns are the cheapest thing to drop. Retrieval, not chat history, is
    what carries the knowledge here.
    """
    pool = await db.get_pool()
    rows = await pool.fetch(
        """
        SELECT role, content FROM (
            SELECT role, content, id
              FROM messages
             WHERE session_id = $1 AND role IN ('user', 'assistant')
             ORDER BY id DESC
             LIMIT $2
        ) recent ORDER BY id
        """,
        _uuid(session_id),
        max_turns * 2,
    )
    return [Message(role=r["role"], content=r["content"]) for r in rows]


# ── Citations ───────────────────────────────────────────────────────────────


async def add_citations(message_id: int, citations: list[dict]) -> None:
    """Persist citation rows built from retrieved chunks.

    These come from `SearchHit.as_citation`, never from model output, which is
    why a citation cannot point at a source that was not retrieved.
    """
    if not citations:
        return
    pool = await db.get_pool()
    await pool.executemany(
        """
        INSERT INTO citations (message_id, chunk_id, document_id, marker, title, guest,
                               speaker, ts_start, source_url, source_type, score, rank)
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
        """,
        [
            (
                message_id,
                c.get("chunk_id"),
                c.get("document_id"),
                c.get("marker", "S?"),
                c.get("title", "Unknown source"),
                c.get("guest"),
                c.get("speaker"),
                c.get("ts_start"),
                c.get("source_url"),
                c.get("source_type"),
                c.get("score"),
                c.get("rank"),
            )
            for c in citations
        ],
    )


# ── Artifacts ───────────────────────────────────────────────────────────────


async def add_artifact(
    session_id: str | UUID,
    *,
    kind: str,
    title: str,
    content: str,
    message_id: int | None = None,
    word_count: int | None = None,
    sanitized: bool = False,
    scrub_notes: list[str] | None = None,
) -> dict:
    """Insert an artifact, versioning by title within the session.

    Regenerating "Landing page" keeps the previous version rather than
    overwriting it, so a demo can show iteration without losing the earlier
    result.
    """
    pool = await db.get_pool()
    version = await pool.fetchval(
        "SELECT coalesce(max(version), 0) + 1 FROM artifacts WHERE session_id = $1 AND title = $2",
        _uuid(session_id),
        title,
    )
    row = await pool.fetchrow(
        """
        INSERT INTO artifacts (session_id, message_id, kind, title, content, version,
                               word_count, sanitized, scrub_notes)
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9::jsonb)
        RETURNING id, session_id, message_id, kind, title, content, version,
                  word_count, sanitized, scrub_notes, created_at
        """,
        _uuid(session_id),
        message_id,
        kind,
        title,
        content,
        version,
        word_count,
        sanitized,
        json.dumps(scrub_notes or []),
    )
    return _artifact_dict(row)


async def list_artifacts(session_id: str | UUID) -> list[dict]:
    pool = await db.get_pool()
    rows = await pool.fetch(
        """
        SELECT id, session_id, message_id, kind, title, content, version,
               word_count, sanitized, scrub_notes, created_at
          FROM artifacts
         WHERE session_id = $1
         ORDER BY created_at DESC
        """,
        _uuid(session_id),
    )
    return [_artifact_dict(r) for r in rows]


async def get_artifact(artifact_id: str | UUID) -> dict:
    pool = await db.get_pool()
    row = await pool.fetchrow(
        """
        SELECT id, session_id, message_id, kind, title, content, version,
               word_count, sanitized, scrub_notes, created_at
          FROM artifacts WHERE id = $1
        """,
        _uuid(artifact_id),
    )
    if row is None:
        raise NotFound(f"Artifact {artifact_id} does not exist.")
    return _artifact_dict(row)


def _artifact_dict(r: Any) -> dict:
    notes = r["scrub_notes"]
    return {
        "id": str(r["id"]),
        "session_id": str(r["session_id"]),
        "message_id": r["message_id"],
        "kind": r["kind"],
        "title": r["title"],
        "content": r["content"],
        "version": r["version"],
        "word_count": r["word_count"],
        "sanitized": r["sanitized"],
        "scrub_notes": json.loads(notes) if isinstance(notes, str) else (notes or []),
        "created_at": r["created_at"].isoformat(),
    }


def _uuid(value: str | UUID) -> UUID:
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (ValueError, AttributeError, TypeError) as exc:
        raise NotFound(f"'{value}' is not a valid identifier.") from exc
