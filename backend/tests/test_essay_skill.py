"""Ship 30 essay skill: markdown normalisation and revision acceptance.

Both behaviours here exist because of a bug seen in production logs: a revision
pass grew an essay from 703 to 872 words — closer to the 1,250 target, so it was
accepted — while silently dropping every heading and every citation. The stored
artifact had no H1, zero sections and zero markers.

Word count was the only acceptance criterion. It is now the tie-breaker, and
structure comes first.
"""

from __future__ import annotations

import pytest

from app.agent import prompts, skills
from app.rag.search import SearchHit, SearchResult
from tests.conftest import FakeChatProvider

WELL_FORMED = """# How growth loops compound

A hook that creates tension.

## The first idea
Evidence from a guest [S1].

- point one
- point two

## The second idea
More evidence [S2].

## The third idea
Still more [S3].
"""

# What the 3B model actually returned: bold lines instead of headings, no markers.
STRUCTURELESS = """**The Evolution of Growth: From Small Bets to AI-Driven Optimization**

As we navigate the ever-changing landscape of growth, it is essential to
understand the evolving dynamics that shape our strategies.

**Small bets win**

Teams that ship small win more often.
"""


# ── Markdown normalisation ────────────────────────────────────────────────────


def test_bold_first_line_is_promoted_to_h1():
    out = prompts.normalise_essay_markdown(STRUCTURELESS)
    assert out.startswith("# The Evolution of Growth")
    check = prompts.validate_essay(out)
    assert check.has_h1 is True


def test_later_bold_only_lines_become_h2():
    out = prompts.normalise_essay_markdown(STRUCTURELESS)
    assert "## Small bets win" in out


def test_existing_headings_are_left_alone():
    assert prompts.normalise_essay_markdown(WELL_FORMED) == WELL_FORMED


def test_inline_bold_inside_a_sentence_is_untouched():
    """Only whole-line bold is a heading. Emphasis mid-sentence must survive."""
    text = "Charge for **value**, not seats. That is the **whole** point."
    assert prompts.normalise_essay_markdown(text) == text


def test_bold_line_with_trailing_colon_is_handled():
    out = prompts.normalise_essay_markdown("**Why this matters:**")
    assert out == "# Why this matters"


def test_normalisation_does_not_invent_a_second_h1():
    out = prompts.normalise_essay_markdown("# Real title\n\n**A section**\n")
    assert out.count("\n# ") == 0
    assert "## A section" in out


# ── Revision acceptance ───────────────────────────────────────────────────────


def _hit(chunk_id: int) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=1,
        text="transcript text about growth loops",
        title="Episode",
        source_type="podcast",
        guest="Guest",
        speaker="Guest",
        ts_start="00:10:00",
        post_url="https://example.com/p/ep",
        published_on=None,
        score=0.03,
        rank=chunk_id,
        matched_by=["vector", "lexical"],
        similarity=0.78,
    )


@pytest.fixture
def grounded_search(monkeypatch):
    async def _search(*_args, **_kwargs):
        return SearchResult(
            hits=[_hit(i) for i in range(1, 9)],
            strategies=["lexical", "vector"],
            top_score=0.03,
            grounded=True,
            query="growth loops",
            max_similarity=0.78,
            lexical_hits=4,
        )

    monkeypatch.setattr(skills, "hybrid_search", _search)


async def test_revision_that_destroys_structure_is_rejected(grounded_search, settings):
    """The exact production bug, pinned.

    Draft: short but well-formed. Revision: longer, so closer to target on words —
    but structureless. The draft must win.
    """
    short_draft = WELL_FORMED.replace("A hook that creates tension.", "Short.")
    provider = FakeChatProvider([short_draft, STRUCTURELESS * 6])

    result = await skills.ship30_essay("growth loops", provider, settings=settings)

    assert provider.call_count == 2, "a revision pass should have been attempted"
    assert result.artifact is not None
    # The well-formed draft survived.
    assert result.artifact.content.startswith("# How growth loops compound")
    assert "## The first idea" in result.artifact.content
    assert "[S1]" in result.artifact.content


async def test_revision_that_improves_length_and_keeps_structure_is_accepted(
    grounded_search, settings
):
    padding = "\n\nMore grounded detail about loops [S2]. " * 60
    better = WELL_FORMED + padding
    provider = FakeChatProvider([WELL_FORMED, better])

    result = await skills.ship30_essay("growth loops", provider, settings=settings)

    assert result.artifact is not None
    assert result.artifact.word_count > prompts.count_words(WELL_FORMED)
    assert "## The first idea" in result.artifact.content


async def test_essay_artifact_carries_a_title_and_word_count(grounded_search, settings):
    provider = FakeChatProvider([WELL_FORMED, WELL_FORMED])
    result = await skills.ship30_essay("growth loops", provider, settings=settings)

    assert result.artifact is not None
    assert result.artifact.kind == "essay"
    assert result.artifact.title == "How growth loops compound"
    assert result.artifact.word_count > 0
    assert result.grounded is True


async def test_essay_reports_only_cited_sources(grounded_search, settings):
    provider = FakeChatProvider([WELL_FORMED, WELL_FORMED])
    result = await skills.ship30_essay("growth loops", provider, settings=settings)
    markers = {c["marker"] for c in result.citations}
    assert markers <= {"S1", "S2", "S3"}
    assert markers, "an essay citing S1-S3 must surface those sources"


async def test_revision_failure_falls_back_to_the_draft(grounded_search, settings):
    """A dead provider mid-revision must not lose the draft we already have."""
    from app.core.errors import ProviderTimeout

    class OneShot(FakeChatProvider):
        async def chat(self, messages, **kwargs):
            if self.call_count >= 1:
                self.calls.append({"revision": True})
                raise ProviderTimeout("model stalled")
            return await super().chat(messages, **kwargs)

    provider = OneShot([WELL_FORMED.replace("A hook that creates tension.", "Short.")])
    result = await skills.ship30_essay("growth loops", provider, settings=settings)

    assert result.artifact is not None
    assert "## The first idea" in result.artifact.content
