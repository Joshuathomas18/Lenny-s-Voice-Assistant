"""Parsing and chunking.

What matters here is that a chunk keeps its provenance. If a chunk loses its
speaker or its timestamp, every citation built from it becomes unverifiable, so
these tests guard the property the whole grounding story rests on.
"""

from __future__ import annotations

from app.rag.chunk import chunk_turns, estimate_tokens
from app.rag.parse import parse_document, parse_turns, ts_to_seconds

TRANSCRIPT = """---
title: "Adam Mosseri: AI is a tailwind"
date: "2026-07-09"
type: "podcast"
guest: "Adam Mosseri"
post_url: "https://www.lennysnewsletter.com/p/adam-mosseri"
word_count: 120
---
**Adam Mosseri** (00:00:00):
Taste matters a ton when building things is easy.
**Lenny Rachitsky** (00:00:23):
What does the algorithm know that people miss?
**Adam Mosseri** (01:02:45):
People assume a far more detailed semantic understanding than exists.
"""

NEWSLETTER = """---
title: "An AI glossary"
type: "newsletter"
---
# Evals
Evals are how you measure quality.

## Prompt injection
Untrusted input that steers a model.
"""


def test_frontmatter_and_turns_are_parsed():
    doc = parse_document(TRANSCRIPT)
    assert doc.title == "Adam Mosseri: AI is a tailwind"
    assert doc.source_type == "podcast"
    assert doc.guest == "Adam Mosseri"
    assert doc.post_url.endswith("adam-mosseri")
    assert len(doc.turns) == 3
    assert doc.turns[0].speaker == "Adam Mosseri"
    assert doc.turns[0].ts == "00:00:00"
    assert doc.turns[2].ts_sec == 3765


def test_turn_text_excludes_the_speaker_header():
    turns = parse_turns(TRANSCRIPT)
    assert "**Adam Mosseri**" not in turns[0].text
    assert turns[0].text.startswith("Taste matters")


def test_labelled_text_carries_attribution_to_the_model():
    turns = parse_turns(TRANSCRIPT)
    assert turns[0].labelled.startswith("Adam Mosseri (00:00:00):")


def test_newsletter_falls_back_to_heading_sections():
    doc = parse_document(NEWSLETTER)
    assert doc.source_type == "newsletter"
    assert len(doc.turns) >= 2
    # No speakers or timestamps: citations for newsletters name the post instead.
    assert all(t.speaker is None and t.ts is None for t in doc.turns)


def test_missing_frontmatter_is_tolerated():
    doc = parse_document("**Someone** (00:00:01):\nJust content.\n")
    assert doc.meta == {}
    assert len(doc.turns) == 1


def test_ts_to_seconds_handles_both_formats():
    assert ts_to_seconds("01:02:03") == 3723
    assert ts_to_seconds("02:03") == 123
    assert ts_to_seconds(None) is None
    assert ts_to_seconds("garbage") is None


def test_chunks_preserve_speaker_and_start_timestamp():
    doc = parse_document(TRANSCRIPT)
    chunks = chunk_turns(doc.turns, target_tokens=500, overlap_tokens=0)
    assert chunks
    first = chunks[0]
    assert first.speaker == "Adam Mosseri"
    assert first.ts_start == "00:00:00"
    assert first.ts_start_sec == 0
    assert first.ordinal == 0


def test_chunking_respects_the_token_budget_and_overlaps():
    doc = parse_document(TRANSCRIPT)
    # Force a split: each turn is far above this budget.
    chunks = chunk_turns(doc.turns, target_tokens=12, overlap_tokens=8)
    assert len(chunks) > 1
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.text.strip() for c in chunks)


def test_overlap_cannot_loop_forever():
    """A pathological overlap budget must still terminate.

    If the carry-over equalled the whole chunk, the packer would re-emit the same
    chunk indefinitely. This pins the guard that prevents it.
    """
    turns = parse_turns(TRANSCRIPT)
    chunks = chunk_turns(turns, target_tokens=1, overlap_tokens=10_000)
    assert 0 < len(chunks) <= len(turns) + 1


def test_empty_input_produces_no_chunks():
    assert chunk_turns([]) == []


def test_token_estimate_is_monotonic():
    assert estimate_tokens("a") >= 1
    assert estimate_tokens("x" * 400) > estimate_tokens("x" * 40)
