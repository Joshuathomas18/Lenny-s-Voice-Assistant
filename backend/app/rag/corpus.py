"""Fetch the Lenny corpus.

Transcripts are pulled at build/ingest time and cached under `data/raw/`, never
committed: the upstream repo carries `NOASSERTION` licensing, so redistributing
it inside this submission would be presumptuous. The cache means ingestion is
offline-repeatable after the first run.

Source of truth for *what* to fetch is the repo's own `index.json`, so a corpus
refresh upstream is picked up without editing code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import get_logger

log = get_logger("corpus")

RAW_BASE = "https://raw.githubusercontent.com"


class CorpusUnavailable(AppError):
    code = "corpus_unavailable"
    status_code = 503
    hint = "Check network access to raw.githubusercontent.com, or pre-seed data/raw/."


@dataclass(slots=True)
class CorpusEntry:
    filename: str          # "podcasts/adam-mosseri.md"
    source_type: str       # "podcast" | "newsletter"
    title: str | None = None
    guest: str | None = None
    date: str | None = None
    post_url: str | None = None
    description: str | None = None
    word_count: int | None = None

    @property
    def slug(self) -> str:
        return Path(self.filename).stem


def raw_url(settings: Settings, path: str) -> str:
    return f"{RAW_BASE}/{settings.transcript_repo}/{settings.transcript_ref}/{path}"


def cache_path(settings: Settings, path: str) -> Path:
    return Path(settings.data_dir) / "raw" / path


def _entries_from_index(index: dict) -> list[CorpusEntry]:
    out: list[CorpusEntry] = []
    for key, source_type in (("podcasts", "podcast"), ("newsletters", "newsletter")):
        for item in index.get(key) or []:
            filename = item.get("filename")
            if not filename:
                continue
            out.append(
                CorpusEntry(
                    filename=filename,
                    source_type=source_type,
                    title=item.get("title"),
                    guest=item.get("guest"),
                    date=item.get("date"),
                    post_url=item.get("post_url"),
                    description=item.get("description"),
                    word_count=item.get("word_count"),
                )
            )
    return out


async def load_index(settings: Settings | None = None, *, refresh: bool = False) -> list[CorpusEntry]:
    """Read index.json from cache, or fetch it."""
    settings = settings or get_settings()
    cached = cache_path(settings, "index.json")

    if cached.exists() and not refresh:
        index = json.loads(cached.read_text(encoding="utf-8"))
        log.info("corpus.index_cached", path=str(cached))
        return _entries_from_index(index)

    url = raw_url(settings, "index.json")
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            index = resp.json()
    except Exception as exc:
        if cached.exists():
            log.warning("corpus.index_fetch_failed_using_cache", error=str(exc))
            return _entries_from_index(json.loads(cached.read_text(encoding="utf-8")))
        raise CorpusUnavailable(f"Could not fetch corpus index from {url}: {exc}") from exc

    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(index, indent=2), encoding="utf-8")
    entries = _entries_from_index(index)
    log.info("corpus.index_fetched", entries=len(entries), schema=index.get("schema_version"))
    return entries


async def fetch_document(
    entry: CorpusEntry,
    settings: Settings | None = None,
    *,
    client: httpx.AsyncClient | None = None,
    refresh: bool = False,
) -> str:
    """Return raw markdown for one entry, using the on-disk cache when possible."""
    settings = settings or get_settings()
    cached = cache_path(settings, entry.filename)

    if cached.exists() and not refresh:
        return cached.read_text(encoding="utf-8")

    url = raw_url(settings, entry.filename)
    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=60.0, follow_redirects=True)
    try:
        resp = await client.get(url)
        resp.raise_for_status()
        text = resp.text
    except Exception as exc:
        if cached.exists():
            log.warning("corpus.doc_fetch_failed_using_cache", file=entry.filename, error=str(exc))
            return cached.read_text(encoding="utf-8")
        raise CorpusUnavailable(f"Could not fetch {entry.filename}: {exc}") from exc
    finally:
        if owns_client:
            await client.aclose()

    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(text, encoding="utf-8")
    return text
