"""Structured logging.

Every log line carries a `request_id`, and inside a chat turn also `session_id`,
`stage` and `duration_ms`. That is what makes a bad answer diagnosable after the
fact: you can see which stage was slow, what retrieval scored, which provider
served the call, and whether a fallback fired.

`LOG_FORMAT=console` for humans, `json` for log shippers.
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from contextvars import ContextVar
from typing import Any

import structlog

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_session_id: ContextVar[str | None] = ContextVar("session_id", default=None)


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def bind_request_id(value: str) -> None:
    _request_id.set(value)


def bind_session_id(value: str | None) -> None:
    _session_id.set(value)


def current_request_id() -> str | None:
    return _request_id.get()


def _inject_context(_logger: Any, _name: str, event_dict: dict) -> dict:
    rid = _request_id.get()
    sid = _session_id.get()
    if rid:
        event_dict.setdefault("request_id", rid)
    if sid:
        event_dict.setdefault("session_id", sid)
    return event_dict


def configure_logging(level: str = "INFO", fmt: str = "console") -> None:
    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        _inject_context,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if fmt == "json":
        processors.append(structlog.processors.EventRenamer("message"))
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty()))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping().get(level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )

    # Route uvicorn/asyncpg through the same handler so output stays uniform.
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=level.upper())
    for noisy in ("uvicorn.access", "uvicorn.error", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(
            logging.WARNING if level.upper() != "DEBUG" else logging.DEBUG
        )


def get_logger(name: str = "app") -> structlog.BoundLogger:
    return structlog.get_logger(name)


class Timer:
    """Measure a pipeline stage and log it once, with its outcome.

        with Timer("retrieve", log, query=q) as t:
            hits = await search(q)
            t.add(hits=len(hits))
    """

    def __init__(self, stage: str, logger: structlog.BoundLogger | None = None, **fields: Any):
        self.stage = stage
        self.log = logger or get_logger()
        self.fields = dict(fields)
        self.duration_ms = 0.0
        self._start = 0.0

    def add(self, **fields: Any) -> None:
        self.fields.update(fields)

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.duration_ms = round((time.perf_counter() - self._start) * 1000, 2)
        if exc is None:
            self.log.info("stage.ok", stage=self.stage, duration_ms=self.duration_ms, **self.fields)
        else:
            self.log.error(
                "stage.failed",
                stage=self.stage,
                duration_ms=self.duration_ms,
                error=str(exc),
                error_type=type(exc).__name__,
                **self.fields,
            )
        return False
