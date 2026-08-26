"""Routing and the grounding gate.

The grounding tests are the most important in the suite. They assert the property
that makes this product trustworthy: when the corpus does not support an answer,
the model is *never asked*. That is verified by asserting the fake provider was
not called at all — an assertion a prompt-based guardrail could not satisfy.
"""

from __future__ import annotations

import pytest

from app.agent import skills
from app.agent.prompts import (
    ABSTENTION_MESSAGE,
    count_words,
    used_markers,
    validate_essay,
)
from app.rag.search import SearchHit, SearchResult, _is_grounded, build_context_block
from tests.conftest import FakeChatProvider

# ── Routing ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Write a Ship 30 essay on growth loops", "essay"),
        ("write me an essay about pricing", "essay"),
        ("draft a blog post about onboarding", "essay"),
        ("Make a landing page for my product", "artifact"),
        ("build an HTML one-pager on retention", "artifact"),
        ("give me a checklist template", "artifact"),
        ("who are you", "meta"),
        ("what can you do?", "meta"),
    ],
)
def test_heuristic_router_catches_explicit_requests(text, expected):
    assert skills.route_heuristic(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "How do I find product-market fit?",
        "What did Tony Fadell say about hardware?",
        "why do growth loops stall",
    ],
)
def test_plain_questions_are_not_claimed_by_heuristics(text):
    # These must fall through to the question path, not be misread as artifacts.
    assert skills.route_heuristic(text) in (None, "qa")


async def test_router_uses_the_model_only_when_ambiguous(settings):
    provider = FakeChatProvider(['{"intent": "artifact"}'])
    intent, decided_by = await skills.route(
        "Something long and ambiguous that avoids every keyword we look for, "
        "written as a statement rather than a question, and padded well past the "
        "short-input threshold so the classifier is actually consulted here.",
        provider,
        settings=settings,
    )
    assert decided_by == "model"
    assert intent == "artifact"
    assert provider.call_count == 1


async def test_router_skips_the_model_for_obvious_intents(settings):
    provider = FakeChatProvider()
    intent, decided_by = await skills.route("write an essay on retention", provider, settings=settings)
    assert (intent, decided_by) == ("essay", "heuristic")
    assert provider.call_count == 0, "heuristics must not spend a model call"


async def test_router_failure_degrades_to_qa(settings):
    provider = FakeChatProvider(fail_with=RuntimeError("model exploded"))
    intent, decided_by = await skills.route(
        "A statement with no keywords at all, long enough to reach the classifier "
        "path and therefore long enough to trigger the failure we are testing.",
        provider,
        settings=settings,
    )
    assert (intent, decided_by) == ("qa", "fallback")


# ── The grounding gate ────────────────────────────────────────────────────────


RRF_RANK1 = 1 / 61  # a rank-1 hit in a single list, with the default RRF_K=60


def _hit(similarity: float | None, matched_by: list[str], chunk_id: int = 1) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=1,
        text="some transcript text",
        title="Episode",
        source_type="podcast",
        guest="Guest",
        speaker="Guest",
        ts_start="00:01:00",
        post_url="https://example.com/p/ep",
        published_on=None,
        score=RRF_RANK1,
        rank=1,
        matched_by=matched_by,
        similarity=similarity,
    )


def test_gate_rejects_low_similarity_with_no_lexical_match(settings):
    hits = [_hit(0.42, ["vector"])]
    assert _is_grounded(hits=hits, max_similarity=0.42, lexical_hits=0, settings=settings) is False


def test_gate_accepts_high_similarity(settings):
    hits = [_hit(0.71, ["vector"])]
    assert _is_grounded(hits=hits, max_similarity=0.71, lexical_hits=0, settings=settings) is True


def test_gate_accepts_a_lexical_match_even_at_low_similarity(settings):
    """websearch_to_tsquery ANDs its terms, so a match means every content word
    appeared — strong evidence, and it rescues exact-phrase questions."""
    hits = [_hit(0.30, ["lexical"])]
    assert _is_grounded(hits=hits, max_similarity=0.30, lexical_hits=1, settings=settings) is True


def test_gate_rejects_when_nothing_was_retrieved(settings):
    assert _is_grounded(hits=[], max_similarity=None, lexical_hits=0, settings=settings) is False


def test_gate_without_embeddings_requires_a_lexical_match(settings):
    """Losing the embedding provider must make grounding stricter, never looser."""
    hits = [_hit(None, ["lexical"])]
    assert _is_grounded(hits=hits, max_similarity=None, lexical_hits=1, settings=settings) is True
    assert _is_grounded(hits=hits, max_similarity=None, lexical_hits=0, settings=settings) is False


def test_rrf_score_alone_cannot_distinguish_relevance(settings):
    """Regression guard for the original design flaw.

    Vector search always returns nearest neighbours, so its top hit always scores
    1/(RRF_K+1) whether the question is on-topic or nonsense. Two hits with
    identical RRF scores but different similarity must be judged differently —
    proving the gate reads similarity, not rank.
    """
    identical_rrf = 1 / (settings.rrf_k + 1)
    on_topic = _hit(0.70, ["vector"])
    off_topic = _hit(0.43, ["vector"])
    assert on_topic.score == pytest.approx(off_topic.score)
    assert on_topic.score == pytest.approx(identical_rrf, abs=1e-6)

    assert _is_grounded(hits=[on_topic], max_similarity=0.70, lexical_hits=0, settings=settings) is True
    assert _is_grounded(hits=[off_topic], max_similarity=0.43, lexical_hits=0, settings=settings) is False


# ── Abstention is enforced in code, not by the prompt ─────────────────────────


async def test_qa_abstains_without_calling_the_model(monkeypatch, settings):
    async def no_results(*_args, **_kwargs):
        return SearchResult(
            hits=[], strategies=["lexical", "vector"], top_score=0.0, grounded=False,
            query="capital of Mongolia", max_similarity=0.41, lexical_hits=0,
        )

    monkeypatch.setattr(skills, "hybrid_search", no_results)
    provider = FakeChatProvider()
    result = await skills.grounded_qa("capital of Mongolia", provider, settings=settings)

    assert result.grounded is False
    assert result.text == ABSTENTION_MESSAGE
    assert result.citations == []
    assert provider.call_count == 0, "the model must not be asked when evidence is missing"


async def test_essay_also_abstains_without_calling_the_model(monkeypatch, settings):
    async def no_results(*_args, **_kwargs):
        return SearchResult(
            hits=[], strategies=["vector"], top_score=0.0, grounded=False,
            query="sourdough", max_similarity=0.40, lexical_hits=0,
        )

    monkeypatch.setattr(skills, "hybrid_search", no_results)
    provider = FakeChatProvider()
    result = await skills.ship30_essay("sourdough baking", provider, settings=settings)

    assert result.grounded is False
    assert result.artifact is None
    assert provider.call_count == 0


async def test_qa_reports_only_the_sources_it_cited(monkeypatch, settings):
    hits = [_hit(0.80, ["vector", "lexical"], chunk_id=i) for i in range(1, 4)]

    async def some_results(*_args, **_kwargs):
        return SearchResult(
            hits=hits, strategies=["vector"], top_score=0.03, grounded=True,
            query="pmf", max_similarity=0.80, lexical_hits=3,
        )

    monkeypatch.setattr(skills, "hybrid_search", some_results)
    provider = FakeChatProvider(["Only the first source matters here [S1]."])
    result = await skills.grounded_qa("how to find pmf", provider, settings=settings)

    assert result.grounded is True
    assert [c["marker"] for c in result.citations] == ["S1"]
    assert provider.call_count == 1


# ── Context block and citation contract ───────────────────────────────────────


def test_context_markers_align_one_to_one_with_citations():
    hits = [_hit(0.7, ["vector"], chunk_id=i) for i in range(1, 4)]
    context, citations = build_context_block(hits)
    assert [c["marker"] for c in citations] == ["S1", "S2", "S3"]
    for marker in ("[S1]", "[S2]", "[S3]"):
        assert marker in context
    # Citations carry provenance, not model prose.
    assert citations[0]["chunk_id"] == 1
    assert citations[0]["ts_start"] == "00:01:00"


def test_context_block_respects_its_character_budget():
    hits = [_hit(0.7, ["vector"], chunk_id=i) for i in range(1, 40)]
    context, citations = build_context_block(hits, max_chars=200)
    assert len(context) < 600
    assert 0 < len(citations) < 39


def test_used_markers_extraction():
    assert used_markers("Claim one [S1]. Claim two [S12]. Repeat [S1].") == {"S1", "S12"}
    assert used_markers("No citations here.") == set()


# ── Ship 30 spec validation ───────────────────────────────────────────────────


def test_validate_essay_flags_a_structurally_poor_draft():
    check = validate_essay("Just one flat paragraph with no structure at all.")
    assert check.has_h1 is False
    assert "missing H1 title" in check.problems
    assert any("citations" in p for p in check.problems)


def test_validate_essay_passes_a_well_formed_draft():
    essay = """# How growth loops actually compound

A hook that sets up tension.

## The first idea
Evidence from a guest [S1].

- point one
- point two

## The second idea
More evidence [S2].

## The third idea
Still more [S3].
"""
    check = validate_essay(essay)
    assert check.has_h1 is True
    assert check.headings == 3
    assert check.bullets == 2
    assert check.distinct_citations == 3
    assert check.problems == []


def test_word_count_ignores_markdown_and_code():
    assert count_words("# Title\n\n**bold** word") == 3
    assert count_words("text\n```\nignored code block here\n```\nmore") == 2
