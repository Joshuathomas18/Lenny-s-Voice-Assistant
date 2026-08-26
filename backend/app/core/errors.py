"""One error shape for the whole API.

    {
      "error": {
        "code": "provider_unavailable",
        "message": "Ollama is not reachable at http://localhost:11434",
        "hint": "Start Ollama with `ollama serve`, then retry.",
        "detail": {...},
        "request_id": "9f2c1ab34cd0"
      }
    }

`code` is stable and machine-readable; `message` explains; `hint` tells the
operator what to actually do. The frontend keys off `code`, never off prose.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import current_request_id, get_logger

log = get_logger("errors")


class AppError(Exception):
    """Base for every error we raise deliberately."""

    code = "internal_error"
    status_code = 500
    hint: str | None = None

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        detail: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.detail = detail or {}
        if hint is not None:
            self.hint = hint

    def to_payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            body["hint"] = self.hint
        if self.detail:
            body["detail"] = self.detail
        rid = current_request_id()
        if rid:
            body["request_id"] = rid
        return {"error": body}


class ConfigurationError(AppError):
    code = "configuration_error"
    status_code = 500


class DatabaseUnavailable(AppError):
    code = "database_unavailable"
    status_code = 503
    hint = "Start Postgres (`docker compose up db`) and check DATABASE_URL."


class ProviderUnavailable(AppError):
    """Model provider cannot be reached, or has no credentials."""

    code = "provider_unavailable"
    status_code = 503


class ProviderTimeout(AppError):
    code = "provider_timeout"
    status_code = 504
    hint = "Raise LLM_TIMEOUT_SECONDS, or switch to a smaller local model."


class ProviderError(AppError):
    """Provider answered, but with an error we cannot recover from."""

    code = "provider_error"
    status_code = 502


class NotFound(AppError):
    code = "not_found"
    status_code = 404


class ValidationFailed(AppError):
    code = "validation_failed"
    status_code = 422


class IndexEmpty(AppError):
    code = "index_empty"
    status_code = 503
    hint = "Ingest the corpus first: `make ingest` (or POST /api/ingest)."


class UnsafeArtifact(AppError):
    """Generated artifact failed the security scrub and was not persisted."""

    code = "unsafe_artifact"
    status_code = 422


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_request: Request, exc: AppError) -> JSONResponse:
        level = log.warning if exc.status_code < 500 else log.error
        level(
            "request.error",
            code=exc.code,
            status_code=exc.status_code,
            error=exc.message,
            **({"detail": exc.detail} if exc.detail else {}),
        )
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @app.exception_handler(RequestValidationError)
    async def _validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # Pydantic errors can carry non-JSON-serialisable context; coerce to str.
        errors = [
            {
                "field": ".".join(str(p) for p in e.get("loc", ())),
                "message": e.get("msg", ""),
                "type": e.get("type", ""),
            }
            for e in exc.errors()
        ]
        log.warning("request.invalid", errors=errors)
        err = ValidationFailed("Request body failed validation.", detail={"errors": errors})
        return JSONResponse(status_code=err.status_code, content=err.to_payload())

    @app.exception_handler(StarletteHTTPException)
    async def _http(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(
            exc.status_code, f"http_{exc.status_code}"
        )
        payload = AppError(str(exc.detail))
        payload.code = code
        payload.status_code = exc.status_code
        return JSONResponse(status_code=exc.status_code, content=payload.to_payload())

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, exc: Exception) -> JSONResponse:
        log.exception("request.unhandled", error=str(exc), error_type=type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content=AppError("An unexpected internal error occurred.").to_payload(),
        )
