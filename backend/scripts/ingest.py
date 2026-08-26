"""Ingest the corpus.

    python -m scripts.ingest                  # incremental (safe to re-run)
    python -m scripts.ingest --limit 5        # quick smoke test
    python -m scripts.ingest --reset          # wipe and rebuild
    python -m scripts.ingest --podcasts-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db import pool as db
from app.rag.ingest import run_ingestion

log = get_logger("scripts.ingest")


async def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest Lenny's Podcast transcripts.")
    ap.add_argument("--reset", action="store_true", help="Wipe documents/chunks first.")
    ap.add_argument("--limit", type=int, default=None, help="Only ingest the first N documents.")
    ap.add_argument("--podcasts-only", action="store_true", help="Skip newsletters.")
    ap.add_argument("--refresh-index", action="store_true", help="Re-download index.json.")
    args = ap.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)

    try:
        await db.run_migrations(settings)
        report = await run_ingestion(
            settings,
            reset=args.reset,
            limit=args.limit,
            include_newsletters=False if args.podcasts_only else None,
            refresh_index=args.refresh_index,
        )
    except Exception as exc:
        log.error("ingest.aborted", error=str(exc), error_type=type(exc).__name__)
        print(f"\nIngestion failed: {exc}", file=sys.stderr)
        return 1
    finally:
        await db.close()

    print("\n" + json.dumps(report.as_dict(), indent=2))
    if report.embed_failures:
        print(
            f"\nWARNING: {report.embed_failures} chunks have no embedding. "
            "Lexical search still works; vector search is partial. "
            "Fix the embedding provider and re-run with --reset.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
