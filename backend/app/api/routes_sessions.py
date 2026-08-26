"""Sessions, messages and the streaming chat endpoint.

Streaming design: the stream carries *stage* events (`routed`, `retrieved`,
`generating`) and then one final `message` event, rather than individual tokens.

That is a deliberate trade-off. Token streaming would require each skill to
expose an incremental generator, which conflicts with the parts that make this
product trustworthy — the abstention gate inspects retrieval before any
generation starts, and the essay skill validates a complete draft and may revise
it. Both need the whole answer in hand. Stage events keep the UI responsive
during the slow part (local inference on CPU) without pretending a validated
answer can be emitted a token at a time.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.agent.progress import ProgressReporter
from app.agent.runtime import build_runtime
from app.agent.skills import SkillResult
from app.core.config import get_settings
from app.core.errors import AppError, ValidationFailed
from app.core.logging import bind_session_id, current_request_id, get_logger
from app.db import repo
from app.llm.factory import get_chat_provider

log = get_logger("api.sessions")
router = APIRouter(prefix="/api", tags=["chat"])


# ── Contracts ─────────────────────────────────────────────────────────────────


class CreateSessionRequest(BaseModel):
    title: str = Field(default="New chat", max_length=200)
    user_label: str | None = Field(default=None, max_length=120)
    metadata: dict = Field(default_factory=dict)


class SessionResponse(BaseModel):
    id: str
    title: str
    user_label: str | None
    provider: str | None
    model: str | None
    metadata: dict
    created_at: str
    updated_at: str
    message_count: int = 0


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=8000)
    # Escape hatch for the UI's explicit "write an essay" / "make artifact"
    # buttons, so a user action is never overridden by the classifier.
    intent: Literal["qa", "essay", "artifact", "meta"] | None = None


class CitationModel(BaseModel):
    marker: str
    title: str
    guest: str | None = None
    speaker: str | None = None
    ts_start: str | None = None
    source_url: str | None = None
    source_type: str | None = None
    score: float | None = None
    rank: int | None = None
    chunk_id: int | None = None
    document_id: int | None = None


class MessageResponse(BaseModel):
    id: int
    role: str
    content: str
    skill: str | None = None
    grounded: bool | None = None
    provider: str | None = None
    model: str | None = None
    runtime: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    metadata: dict = Field(default_factory=dict)
    created_at: str
    citations: list[CitationModel] = Field(default_factory=list)


# ── Session CRUD ──────────────────────────────────────────────────────────────


@router.post("/sessions", response_model=SessionResponse, status_code=201)
async def create_session(body: CreateSessionRequest) -> SessionResponse:
    s = get_settings()
    row = await repo.create_session(
        title=body.title,
        user_label=body.user_label,
        provider=s.llm_provider,
        model=s.chat_model,
        metadata=body.metadata,
    )
    log.info("session.created", session_id=row.id)
    return SessionResponse(**row.as_dict())


@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions(
    limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)
) -> list[SessionResponse]:
    rows = await repo.list_sessions(limit=limit, offset=offset)
    return [SessionResponse(**r.as_dict()) for r in rows]


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str) -> SessionResponse:
    row = await repo.get_session(session_id)
    return SessionResponse(**row.as_dict())


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(session_id: str) -> None:
    await repo.delete_session(session_id)
    log.info("session.deleted", session_id=session_id)


@router.get("/sessions/{session_id}/messages", response_model=list[MessageResponse])
async def get_messages(session_id: str) -> list[MessageResponse]:
    await repo.get_session(session_id)  # 404 before returning an empty list
    rows = await repo.get_messages(session_id)
    return [MessageResponse(**r) for r in rows]


# ── Streaming chat ────────────────────────────────────────────────────────────


def _sse(event: str, data: dict[str, Any]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data, default=str)}


@router.post("/sessions/{session_id}/messages")
async def send_message(session_id: str, body: SendMessageRequest, request: Request):
    """Send a turn and stream the assistant's reply as Server-Sent Events.

    Events: `accepted`, `stage`, `message`, `artifact`, `done`, `error`.
    The turn is persisted before streaming begins, so a client that disconnects
    mid-answer still has a complete, reloadable conversation.
    """
    session = await repo.get_session(session_id)
    bind_session_id(session.id)

    content = body.content.strip()
    if not content:
        raise ValidationFailed("Message content cannot be empty.")

    request_id = current_request_id()

    async def stream() -> AsyncIterator[dict[str, str]]:
        user_message_id: int | None = None
        try:
            user_message_id = await repo.add_message(session.id, role="user", content=content)
            await repo.rename_session_if_default(session.id, content)
            yield _sse(
                "accepted",
                {
                    "session_id": session.id,
                    "user_message_id": user_message_id,
                    "request_id": request_id,
                },
            )

            settings = get_settings()
            runtime = build_runtime(settings)
            history = await repo.get_history_for_model(session.id)
            # Drop the turn we just stored so it is not duplicated in the prompt.
            if history and history[-1].role == "user":
                history = history[:-1]

            yield _sse("stage", {"stage": "routing", "runtime": runtime.name})

            # Run the agent as a task so the client keeps receiving heartbeats
            # while a local model spends 10-120s working. Without this the
            # connection looks dead to proxies and to the browser.
            #
            # The reporter carries real phase transitions out of the skill —
            # retrieving, drafting, checking, revising — so a two-minute essay
            # shows what it is doing instead of a single frozen "thinking".
            progress = ProgressReporter()
            task = asyncio.create_task(
                runtime.run(
                    content,
                    history=history,
                    forced_intent=body.intent,
                    progress=progress,
                )
            )

            elapsed = 0.0
            current_stage = "routing"
            current_detail: str | None = None

            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=1.0)

                # Forward any phase changes first, so the label is current before
                # the next elapsed tick goes out.
                for stage in await progress.drain():
                    current_stage = stage.key
                    current_detail = stage.detail
                    yield _sse(
                        "stage", {**stage.as_dict(), "elapsed_s": round(elapsed, 1)}
                    )

                if done:
                    break

                elapsed += 1.0
                if await request.is_disconnected():
                    task.cancel()
                    log.info("stream.client_disconnected", elapsed_s=elapsed)
                    return

                # Heartbeat on the current phase every 2s, so the elapsed counter
                # advances without spamming a frame every second.
                if int(elapsed) % 2 == 0:
                    payload: dict[str, Any] = {
                        "stage": current_stage,
                        "elapsed_s": round(elapsed, 1),
                    }
                    if current_detail:
                        payload["detail"] = current_detail
                    yield _sse("stage", payload)

            # Anything emitted between the last poll and completion.
            for stage in await progress.drain():
                yield _sse("stage", {**stage.as_dict(), "elapsed_s": round(elapsed, 1)})

            result: SkillResult = task.result()
            yield _sse("stage", {"stage": "saving", "elapsed_s": round(elapsed, 1)})

            assistant_message_id = await repo.add_message(
                session.id,
                role="assistant",
                content=result.text,
                skill=result.skill,
                grounded=result.grounded,
                provider=result.provider,
                model=result.model,
                runtime=runtime.name,
                prompt_tokens=result.prompt_tokens,
                output_tokens=result.output_tokens,
                latency_ms=result.latency_ms,
                metadata={"retrieval": result.retrieval} if result.retrieval else {},
            )
            await repo.add_citations(assistant_message_id, result.citations)
            await repo.touch_session(
                session.id, provider=result.provider, model=result.model
            )

            yield _sse(
                "message",
                {
                    "id": assistant_message_id,
                    "role": "assistant",
                    "content": result.text,
                    "skill": result.skill,
                    "grounded": result.grounded,
                    "citations": result.citations,
                    "provider": result.provider,
                    "model": result.model,
                    "runtime": runtime.name,
                    "latency_ms": result.latency_ms,
                    "prompt_tokens": result.prompt_tokens,
                    "output_tokens": result.output_tokens,
                    "retrieval": result.retrieval,
                },
            )

            if result.artifact is not None:
                stored = await repo.add_artifact(
                    session.id,
                    kind=result.artifact.kind,
                    title=result.artifact.title,
                    content=result.artifact.content,
                    message_id=assistant_message_id,
                    word_count=result.artifact.word_count,
                    sanitized=result.artifact.sanitized,
                    scrub_notes=result.artifact.scrub_notes,
                )
                yield _sse("artifact", stored)

            yield _sse("done", {"session_id": session.id})

        except asyncio.CancelledError:
            raise
        except AppError as exc:
            log.warning("stream.app_error", code=exc.code, error=exc.message)
            yield _sse("error", exc.to_payload()["error"])
        except Exception as exc:
            log.exception("stream.unhandled", error=str(exc))
            yield _sse(
                "error",
                {
                    "code": "internal_error",
                    "message": "The assistant failed to complete this turn.",
                    "request_id": request_id,
                },
            )

    return EventSourceResponse(stream(), ping=15)


# ── Direct skill invocation ───────────────────────────────────────────────────


class EssayRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    session_id: str | None = None


@router.post("/skills/essay")
async def generate_essay(body: EssayRequest) -> dict[str, Any]:
    """Non-streaming Ship 30 essay generation.

    Useful for scripted evaluation and for testing the skill without a session.
    Persists into a session when one is supplied.
    """
    settings = get_settings()
    from app.agent import skills as skill_mod

    provider = get_chat_provider(settings)
    result = await skill_mod.ship30_essay(body.topic, provider, settings=settings)

    payload: dict[str, Any] = {
        "topic": body.topic,
        "grounded": result.grounded,
        "content": result.text,
        "citations": result.citations,
        "provider": result.provider,
        "model": result.model,
        "latency_ms": result.latency_ms,
        "retrieval": result.retrieval,
    }

    if body.session_id:
        await repo.get_session(body.session_id)
        message_id = await repo.add_message(
            body.session_id,
            role="assistant",
            content=result.text,
            skill=result.skill,
            grounded=result.grounded,
            provider=result.provider,
            model=result.model,
            runtime="local",
            latency_ms=result.latency_ms,
        )
        await repo.add_citations(message_id, result.citations)
        if result.artifact:
            payload["artifact"] = await repo.add_artifact(
                body.session_id,
                kind=result.artifact.kind,
                title=result.artifact.title,
                content=result.artifact.content,
                message_id=message_id,
                word_count=result.artifact.word_count,
            )
    elif result.artifact:
        payload["artifact"] = {
            "kind": result.artifact.kind,
            "title": result.artifact.title,
            "content": result.artifact.content,
            "word_count": result.artifact.word_count,
        }

    return payload
