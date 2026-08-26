"""FastAPI application entrypoint.

Startup deliberately does not abort on a database failure. A crash-looping
container tells an operator almost nothing, whereas a live process serving
`/health/ready` with `database: down` and a remediation hint tells them exactly
what to fix. The startup error is retained and reported there.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_artifacts, routes_config, routes_health, routes_sessions
from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import (
    Timer,
    bind_request_id,
    configure_logging,
    get_logger,
    new_request_id,
)
from app.db import pool as db
from app.llm import http as llm_http

log = get_logger("app")

# Surfaced on /health/ready when migrations could not run.
STARTUP_ERRORS: list[str] = []


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)

    log.info(
        "app.starting",
        env=settings.app_env,
        provider=settings.llm_provider,
        model=settings.chat_model,
        agent_runtime=settings.resolved_agent_runtime,
        embedding_model=settings.embed_model,
        embedding_dim=settings.embedding_dim,
    )

    if mismatch := settings.embedding_dim_mismatch:
        log.warning("app.embedding_dim_mismatch", detail=mismatch)

    try:
        with Timer("migrate", log) as t:
            applied = await db.run_migrations(settings)
            t.add(applied=applied or "none")
    except Exception as exc:
        STARTUP_ERRORS.append(str(exc))
        log.error(
            "app.migrations_failed",
            error=str(exc),
            hint="API is up but not ready. See GET /health/ready.",
        )

    log.info("app.started", port=settings.port)
    try:
        yield
    finally:
        log.info("app.stopping")
        await llm_http.close_client()
        await db.close()
        log.info("app.stopped")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)

    app = FastAPI(
        title="The Lenny Growth Assistant",
        description=(
            "Grounded product and growth answers from Lenny's Podcast transcripts, "
            "with a Ship 30 for 30 essay skill and sandboxed artifact generation."
        ),
        version=routes_health.VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Attach a request id to every log line and response.

        An evaluator reporting a bad answer can quote the header, and every log
        line for that turn — routing, retrieval scores, provider, timings — can
        be pulled out by that single id.
        """
        rid = request.headers.get("x-request-id") or new_request_id()
        bind_request_id(rid)
        started = time.perf_counter()

        response = await call_next(request)

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = rid
        # /health is polled by Docker every 10s; logging it would bury real traffic.
        if request.url.path != "/health":
            log.info(
                "request.completed",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=duration_ms,
            )
        return response

    register_exception_handlers(app)
    app.include_router(routes_health.router)
    app.include_router(routes_config.router)
    app.include_router(routes_sessions.router)
    app.include_router(routes_artifacts.router)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": routes_health.SERVICE,
            "docs": "/docs",
            "health": "/health",
            "readiness": "/health/ready",
            "config": "/api/config",
        }

    return app


app = create_app()
