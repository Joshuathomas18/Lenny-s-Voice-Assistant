"""Persistence and session isolation.

Session isolation is a headline requirement — "each session must maintain
independent context" — so it is tested as a property of the data layer rather
than trusted to convention: history reads are always filtered by session, and
these tests fail loudly if that ever stops being true.
"""

from __future__ import annotations

import pytest

from app.core.errors import NotFound
from app.db import repo

pytestmark = pytest.mark.db


async def test_session_round_trip(db_pool):
    created = await repo.create_session(title="Round trip", provider="ollama", model="llama3.2:3b")
    try:
        fetched = await repo.get_session(created.id)
        assert fetched.id == created.id
        assert fetched.title == "Round trip"
        assert fetched.model == "llama3.2:3b"
        assert fetched.message_count == 0
    finally:
        await repo.delete_session(created.id)


async def test_deleted_session_raises_not_found(db_pool):
    session = await repo.create_session(title="Temporary")
    await repo.delete_session(session.id)
    with pytest.raises(NotFound):
        await repo.get_session(session.id)


async def test_deleting_a_missing_session_raises(db_pool):
    with pytest.raises(NotFound):
        await repo.delete_session("00000000-0000-0000-0000-000000000000")


async def test_messages_and_citations_round_trip(db_pool):
    session = await repo.create_session(title="Citations")
    try:
        await repo.add_message(session.id, role="user", content="How do I find PMF?")
        assistant_id = await repo.add_message(
            session.id,
            role="assistant",
            content="Elena Verna says demand precedes supply [S1].",
            skill="grounded_qa",
            grounded=True,
            provider="ollama",
            model="llama3.2:3b",
            runtime="local",
            latency_ms=22900,
        )
        await repo.add_citations(
            assistant_id,
            [
                {
                    "marker": "S1",
                    "title": "Elena Verna 4.0",
                    "guest": "Elena Verna",
                    "speaker": "Elena Verna",
                    "ts_start": "01:03:31",
                    "source_url": "https://example.com/p/elena",
                    "score": 0.0328,
                    "rank": 1,
                    "chunk_id": None,
                    "document_id": None,
                }
            ],
        )

        messages = await repo.get_messages(session.id)
        assert [m["role"] for m in messages] == ["user", "assistant"]

        answer = messages[1]
        assert answer["grounded"] is True
        assert answer["skill"] == "grounded_qa"
        assert answer["latency_ms"] == 22900
        assert len(answer["citations"]) == 1
        assert answer["citations"][0]["marker"] == "S1"
        assert answer["citations"][0]["ts_start"] == "01:03:31"
    finally:
        await repo.delete_session(session.id)


async def test_two_sessions_do_not_leak_context(db_pool):
    """The isolation guarantee, tested directly."""
    a = await repo.create_session(title="Session A")
    b = await repo.create_session(title="Session B")
    try:
        await repo.add_message(a.id, role="user", content="secret belonging to A")
        await repo.add_message(b.id, role="user", content="secret belonging to B")

        a_messages = await repo.get_messages(a.id)
        b_messages = await repo.get_messages(b.id)

        assert len(a_messages) == 1 and len(b_messages) == 1
        assert "A" in a_messages[0]["content"] and "B" not in a_messages[0]["content"]
        assert "B" in b_messages[0]["content"] and "A" not in b_messages[0]["content"]

        a_history = await repo.get_history_for_model(a.id)
        assert len(a_history) == 1
        assert "belonging to A" in a_history[0].content
    finally:
        await repo.delete_session(a.id)
        await repo.delete_session(b.id)


async def test_history_for_model_is_truncated_and_ordered(db_pool):
    """Old turns are dropped first: retrieval carries the knowledge, not chat scroll."""
    session = await repo.create_session(title="Long chat")
    try:
        for i in range(12):
            await repo.add_message(session.id, role="user", content=f"question {i}")
            await repo.add_message(session.id, role="assistant", content=f"answer {i}")

        history = await repo.get_history_for_model(session.id, max_turns=3)
        assert len(history) == 6
        assert "question 9" in history[0].content  # oldest kept turn
        assert "answer 11" in history[-1].content  # most recent
    finally:
        await repo.delete_session(session.id)


async def test_deleting_a_session_cascades_to_messages(db_pool):
    session = await repo.create_session(title="Cascade")
    message_id = await repo.add_message(session.id, role="user", content="bye")
    await repo.delete_session(session.id)

    async with db_pool.acquire() as conn:
        remaining = await conn.fetchval("SELECT count(*) FROM messages WHERE id = $1", message_id)
    assert remaining == 0


async def test_first_message_titles_the_session(db_pool):
    session = await repo.create_session()  # defaults to "New chat"
    try:
        assert session.title == "New chat"
        await repo.rename_session_if_default(session.id, "How do growth loops compound?")
        assert (await repo.get_session(session.id)).title == "How do growth loops compound?"
    finally:
        await repo.delete_session(session.id)


async def test_an_existing_title_is_never_overwritten(db_pool):
    session = await repo.create_session(title="Hand-picked title")
    try:
        await repo.rename_session_if_default(session.id, "should not replace it")
        assert (await repo.get_session(session.id)).title == "Hand-picked title"
    finally:
        await repo.delete_session(session.id)


async def test_artifacts_version_within_a_session(db_pool):
    """Regenerating the same artifact keeps history rather than overwriting."""
    session = await repo.create_session(title="Artifacts")
    try:
        first = await repo.add_artifact(
            session.id, kind="html", title="Landing page", content="<h1>v1</h1>"
        )
        second = await repo.add_artifact(
            session.id, kind="html", title="Landing page", content="<h1>v2</h1>"
        )
        other = await repo.add_artifact(
            session.id, kind="markdown", title="Brief", content="# Brief"
        )

        assert first["version"] == 1
        assert second["version"] == 2
        assert other["version"] == 1

        listed = await repo.list_artifacts(session.id)
        assert len(listed) == 3
        assert (await repo.get_artifact(second["id"]))["content"] == "<h1>v2</h1>"
    finally:
        await repo.delete_session(session.id)


async def test_artifact_records_what_was_scrubbed(db_pool):
    session = await repo.create_session(title="Scrubbed")
    try:
        stored = await repo.add_artifact(
            session.id,
            kind="html",
            title="Risky page",
            content="<p>clean</p>",
            sanitized=True,
            scrub_notes=["script_tag", "event_handler"],
        )
        assert stored["sanitized"] is True
        assert stored["scrub_notes"] == ["script_tag", "event_handler"]
    finally:
        await repo.delete_session(session.id)


async def test_missing_artifact_raises_not_found(db_pool):
    with pytest.raises(NotFound):
        await repo.get_artifact("00000000-0000-0000-0000-000000000000")
