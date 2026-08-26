"""Shared fixtures.

Design choice: the model provider is faked, never mocked at the HTTP layer. The
fake implements the real `ChatProvider` interface, so tests exercise the same code
path production uses and a change to that interface breaks the tests loudly
instead of silently passing against a stale mock.

Tests needing Postgres are marked `db` and *skip* rather than fail when it is
absent, so `pytest` stays useful on a machine without the database while still
covering it in a full run.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

import pytest

from app.core.config import Settings
from app.llm.base import ChatProvider, ChatResult, EmbeddingProvider, Message, ToolSpec


class FakeChatProvider(ChatProvider):
    """Scripted provider that records how it was called."""

    name = "fake"

    def __init__(self, responses: list[str] | None = None, *, fail_with: Exception | None = None):
        self.model = "fake-model"
        self._responses = list(responses or ["A grounded answer citing [S1] and [S2]."])
        self._fail_with = fail_with
        self.calls: list[dict[str, Any]] = []

    @property
    def call_count(self) -> int:
        return len(self.calls)

    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult:
        self.calls.append(
            {
                "messages": messages,
                "system": next((m.content for m in messages if m.role == "system"), ""),
                "user": next((m.content for m in messages if m.role == "user"), ""),
                "json_mode": json_mode,
                "temperature": temperature,
            }
        )
        if self._fail_with is not None:
            raise self._fail_with
        text = self._responses.pop(0) if self._responses else "…"
        return ChatResult(
            text=text,
            provider=self.name,
            model=self.model,
            prompt_tokens=100,
            output_tokens=len(text.split()),
        )

    async def chat_stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        result = await self.chat(messages, temperature=temperature, max_tokens=max_tokens)
        yield result.text

    async def health(self) -> dict[str, Any]:
        return {"status": "up", "model": self.model}


class FakeEmbeddings(EmbeddingProvider):
    name = "fake"

    def __init__(self, dimension: int = 768, *, fail: bool = False):
        self.model = "fake-embed"
        self.dimension = dimension
        self.fail = fail

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("embedding provider is down")
        # Deterministic, non-zero, and dimension-correct.
        return [[((i + len(t)) % 7) / 7 or 0.1 for i in range(self.dimension)] for t in texts]

    async def health(self) -> dict[str, Any]:
        return {"status": "down" if self.fail else "up", "model": self.model}


@pytest.fixture
def settings() -> Settings:
    return Settings(
        app_env="test",
        log_level="ERROR",
        retrieval_top_k=5,
        retrieval_min_similarity=0.54,
        essay_target_words=1250,
        essay_min_words=1100,
        essay_max_words=1400,
    )


@pytest.fixture
def fake_provider() -> FakeChatProvider:
    return FakeChatProvider()


@pytest.fixture(autouse=True)
async def _reset_db_pool():
    """Discard the cached connection pool around every test.

    `app.db.pool` caches its pool in a module global — correct for a long-lived
    server, wrong under pytest-asyncio, which runs each test on a fresh event
    loop. A pool held from a previous test is bound to a closed loop, and asyncpg
    then fails deep inside asyncio with errors that look nothing like the real
    cause ("'NoneType' object has no attribute 'connect'").

    Resetting before *and* after means every test builds its own pool on its own
    loop, whether it reaches the database through a fixture or through the API.
    """
    from app.db import pool as db

    with contextlib.suppress(Exception):
        await db.close()
    yield
    with contextlib.suppress(Exception):
        await db.close()


@pytest.fixture
async def db_pool():
    """Yield a live pool, or skip the test when Postgres is unreachable.

    The pool is torn down and rebuilt around every test because pytest-asyncio
    gives each test its own event loop, while `app.db.pool` caches the pool in a
    module global. Reusing it would hand the next test a pool bound to a closed
    loop — which fails in confusing ways that look like connectivity problems.
    """
    from app.db import pool as db

    await db.close()  # discard anything bound to a previous test's loop
    try:
        pool = await db.connect()
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
            has_tables = await conn.fetchval("SELECT to_regclass('sessions') IS NOT NULL")
        if not has_tables:
            pytest.skip("database reachable but not migrated; run `python -m scripts.ingest`")
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"PostgreSQL unavailable: {type(exc).__name__}: {exc}")

    try:
        yield pool
    finally:
        # Teardown noise, not a failure: on Windows the Proactor loop can close
        # before asyncpg finishes tearing down its sockets, which surfaces as
        # "Event loop is closed". The pool is being discarded anyway.
        with contextlib.suppress(Exception):
            await db.close()


@pytest.fixture
async def client():
    """ASGI test client.

    Bypasses the lifespan on purpose: startup runs migrations, and a test run
    should not mutate schema as a side effect. The pool connects lazily anyway.
    """
    import httpx

    from app.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
