"""Ingestion: corpus markdown -> documents + embedded chunks.

Properties worth stating, because they are what make re-running safe:

* **Idempotent.** A document's body is hashed. Unchanged content is skipped, so
  `make ingest` twice does not duplicate anything and costs almost nothing.
* **Resumable.** Each document commits in its own transaction. A network drop
  half way through leaves the earlier documents indexed and usable.
* **Honest about partial failure.** If embedding fails, chunks are still written
  without vectors. Lexical search keeps working and `/health/ready` reports
  `index: degraded` with the embedded/total counts, rather than pretending the
  index is whole.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import httpx

from app.core.config import Settings, get_settings
from app.core.logging import Timer, get_logger
from app.db import pool as db
from app.llm.base import EmbeddingProvider
from app.llm.factory import build_embedding_provider
from app.rag.chunk import chunk_turns
from app.rag.corpus import CorpusEntry, fetch_document, load_index
from app.rag.parse import parse_document

log = get_logger("ingest")

EMBED_BATCH = 16
EMBED_CONCURRENCY = 4


@dataclass
class IngestReport:
    run_id: int | None = None
    docs_seen: int = 0
    docs_added: int = 0
    docs_updated: int = 0
    docs_skipped: int = 0
    chunks_written: int = 0
    embed_failures: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "docs_seen": self.docs_seen,
            "docs_added": self.docs_added,
            "docs_updated": self.docs_updated,
            "docs_skipped": self.docs_skipped,
            "chunks_written": self.chunks_written,
            "embed_failures": self.embed_failures,
            "errors": self.errors[:10],
        }


def content_hash(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _coerce_date(value: Any) -> date | None:
    """asyncpg wants a real `date` for a date column.

    A `::date` cast in SQL does not help: asyncpg type-checks the Python object
    before the statement reaches Postgres. Upstream gives us "2026-08-23".
    """
    if value is None or isinstance(value, date):
        return value if isinstance(value, date) else None
    if isinstance(value, datetime):
        return value.date()
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        log.warning("ingest.unparsable_date", value=text[:32])
        return None


async def _embed_chunks(
    embedder: EmbeddingProvider, texts: list[str], report: IngestReport
) -> list[list[float] | None]:
    """Embed in batches, a few batches at a time.

    Local CPU embedding is the slowest step in ingestion by an order of
    magnitude. Ollama serves concurrent requests happily, so a small amount of
    parallelism cuts wall-clock time substantially; it is capped low to avoid
    saturating the evaluator's machine during a demo.

    A failed batch yields `None` vectors rather than aborting the run, so a
    flaky embedder degrades the index instead of destroying it.
    """
    batches = [texts[i : i + EMBED_BATCH] for i in range(0, len(texts), EMBED_BATCH)]
    if not batches:
        return []

    semaphore = asyncio.Semaphore(EMBED_CONCURRENCY)

    async def run(batch: list[str]) -> list[list[float] | None]:
        async with semaphore:
            try:
                return list(await embedder.embed(batch))
            except Exception as exc:
                report.embed_failures += len(batch)
                msg = f"embedding batch failed: {exc}"
                if msg not in report.errors:
                    report.errors.append(msg)
                log.warning("ingest.embed_failed", count=len(batch), error=str(exc))
                return [None] * len(batch)

    results = await asyncio.gather(*(run(b) for b in batches))
    return [vec for batch_result in results for vec in batch_result]


async def ingest_entry(
    entry: CorpusEntry,
    *,
    settings: Settings,
    embedder: EmbeddingProvider,
    client: httpx.AsyncClient,
    report: IngestReport,
    force: bool = False,
) -> None:
    raw = await fetch_document(entry, settings, client=client)
    digest = content_hash(raw)
    pool = await db.get_pool()

    async with pool.acquire() as conn:
        existing = await conn.fetchrow(
            "SELECT id, content_hash FROM documents WHERE source_type = $1 AND slug = $2",
            entry.source_type,
            entry.slug,
        )
        if existing and existing["content_hash"] == digest and not force:
            report.docs_skipped += 1
            return

    doc = parse_document(raw)
    chunks = chunk_turns(
        doc.turns,
        target_tokens=settings.chunk_target_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    if not chunks:
        report.errors.append(f"{entry.filename}: produced no chunks")
        log.warning("ingest.no_chunks", file=entry.filename)
        return

    # index.json is authoritative for metadata; frontmatter fills any gaps.
    title = entry.title or doc.title
    guest = entry.guest or doc.guest
    post_url = entry.post_url or doc.post_url
    description = entry.description or doc.meta.get("description")
    published = entry.date or doc.meta.get("date")
    word_count = entry.word_count or doc.meta.get("word_count")

    vectors = await _embed_chunks(embedder, [c.text for c in chunks], report)

    async with pool.acquire() as conn, conn.transaction():
        doc_id = await conn.fetchval(
            """
                INSERT INTO documents (source_type, slug, title, guest, published_on,
                                       post_url, description, word_count, content_hash,
                                       ingested_at)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9, now())
                ON CONFLICT (source_type, slug) DO UPDATE SET
                    title = EXCLUDED.title,
                    guest = EXCLUDED.guest,
                    published_on = EXCLUDED.published_on,
                    post_url = EXCLUDED.post_url,
                    description = EXCLUDED.description,
                    word_count = EXCLUDED.word_count,
                    content_hash = EXCLUDED.content_hash,
                    ingested_at = now()
                RETURNING id
                """,
            entry.source_type,
            entry.slug,
            title,
            guest,
            _coerce_date(published),
            post_url,
            description,
            int(word_count) if word_count else None,
            digest,
        )

        # Replace wholesale: chunk boundaries shift when content changes, so
        # merging old and new chunks would leave orphaned text behind.
        await conn.execute("DELETE FROM chunks WHERE document_id = $1", doc_id)

        await conn.executemany(
            """
                INSERT INTO chunks (document_id, ordinal, speaker, ts_start, ts_start_sec,
                                    ts_end, text, token_count, embedding)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                """,
            [
                (
                    doc_id,
                    c.ordinal,
                    c.speaker,
                    c.ts_start,
                    c.ts_start_sec,
                    c.ts_end,
                    c.text,
                    c.token_count,
                    vec,
                )
                # strict: a chunk/vector count mismatch means the embedder
                # returned the wrong number of vectors, and silently truncating
                # would store chunks against the wrong embeddings.
                for c, vec in zip(chunks, vectors, strict=True)
            ],
        )

    report.chunks_written += len(chunks)
    if existing:
        report.docs_updated += 1
    else:
        report.docs_added += 1

    log.info(
        "ingest.document",
        file=entry.filename,
        title=title[:60],
        chunks=len(chunks),
        embedded=sum(1 for v in vectors if v is not None),
        action="updated" if existing else "added",
    )


async def run_ingestion(
    settings: Settings | None = None,
    *,
    reset: bool = False,
    limit: int | None = None,
    include_newsletters: bool | None = None,
    refresh_index: bool = False,
) -> IngestReport:
    settings = settings or get_settings()
    report = IngestReport()

    if mismatch := settings.embedding_dim_mismatch:
        log.warning("ingest.embedding_dim_mismatch", detail=mismatch)

    embedder = build_embedding_provider(settings)
    pool = await db.get_pool()

    if reset:
        # documents CASCADE to chunks; citations null out their chunk_id.
        async with pool.acquire() as conn:
            await conn.execute("TRUNCATE documents CASCADE")
        log.warning("ingest.reset", detail="cleared documents and chunks")

    entries = await load_index(settings, refresh=refresh_index)

    if include_newsletters is None:
        include_newsletters = settings.ingest_include_newsletters
    if not include_newsletters:
        entries = [e for e in entries if e.source_type == "podcast"]

    effective_limit = settings.ingest_limit if limit is None else limit
    if effective_limit and effective_limit > 0:
        entries = entries[:effective_limit]

    report.docs_seen = len(entries)

    run_id = await pool.fetchval(
        "INSERT INTO ingestion_runs (embed_model) VALUES ($1) RETURNING id",
        embedder.model,
    )
    report.run_id = run_id

    status = "succeeded"
    try:
        with Timer("ingest", log, documents=len(entries)) as t:
            async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
                for entry in entries:
                    try:
                        await ingest_entry(
                            entry,
                            settings=settings,
                            embedder=embedder,
                            client=client,
                            report=report,
                            force=reset,
                        )
                    except Exception as exc:
                        report.errors.append(f"{entry.filename}: {exc}")
                        log.error("ingest.document_failed", file=entry.filename, error=str(exc))
            t.add(chunks=report.chunks_written, skipped=report.docs_skipped)
    except Exception as exc:
        status = "failed"
        report.errors.append(str(exc))
        raise
    finally:
        await pool.execute(
            """
            UPDATE ingestion_runs
               SET finished_at = now(), status = $2, docs_seen = $3, docs_added = $4,
                   docs_updated = $5, docs_skipped = $6, chunks_written = $7, error = $8
             WHERE id = $1
            """,
            run_id,
            status if not report.errors else ("succeeded" if status == "succeeded" else "failed"),
            report.docs_seen,
            report.docs_added,
            report.docs_updated,
            report.docs_skipped,
            report.chunks_written,
            "; ".join(report.errors[:5]) or None,
        )

    log.info("ingest.complete", **report.as_dict())
    return report
