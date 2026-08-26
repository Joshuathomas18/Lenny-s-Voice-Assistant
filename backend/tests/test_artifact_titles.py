"""Artifact title derivation.

These came from a visibly broken title in the UI: "Make an HTML page with a
script..." rendered as "N html page with a script...". Two bugs in one line —
ordered regex alternation matching the "a" inside "an", and `str.capitalize()`
lowercasing the remainder of the string.
"""

from __future__ import annotations

import pytest

from app.agent.skills import _extract_title, _title_from_request


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        # The reported bug: "an" must not be eaten as "a" + leftover "n".
        ("Make an HTML page with a script that shows an alert", "HTML page with a script that shows an alert"),
        ("Make a one-page HTML brief on pricing", "One-page HTML brief on pricing"),
        ("Build the landing page for our product", "Landing page for our product"),
        ("create an infographic about retention", "Infographic about retention"),
        # Acronyms keep their casing — capitalize() used to destroy these.
        ("make an API reference table", "API reference table"),
        ("generate a PRD outline", "PRD outline"),
        # No leading verb at all: leave the text alone apart from the first letter.
        ("pricing strategy one-pager", "Pricing strategy one-pager"),
        # Politeness prefixes.
        ("please create a checklist for onboarding", "Checklist for onboarding"),
        ("can you build a dashboard mockup", "Dashboard mockup"),
        # Trailing punctuation is trimmed.
        ("Make a summary table.", "Summary table"),
        ("design a hero section?", "Hero section"),
    ],
)
def test_titles_are_readable(request_text: str, expected: str):
    assert _title_from_request(request_text) == expected


def test_the_reported_regression_specifically():
    """The exact string from the screenshot."""
    title = _title_from_request("Make an HTML page with a script that shows an alert saying hacked")
    assert not title.startswith("N "), "the 'an' article was mis-parsed as 'a' + 'n'"
    assert "HTML" in title, "capitalize() lowercased the acronym"


def test_empty_or_verb_only_input_falls_back():
    assert _title_from_request("make a") == "Artifact"
    assert _title_from_request("   ") == "Artifact"


def test_long_requests_are_truncated_but_not_mid_nonsense():
    title = _title_from_request("Make a " + "very " * 40 + "long thing")
    assert len(title) <= 70
    assert title[0].isupper()


# ── Titles taken from the generated document take precedence ──────────────────


def test_markdown_h1_wins_over_the_request():
    assert _extract_title("# Pricing That Scales\n\nBody text.") == "Pricing That Scales"


def test_html_h1_is_extracted_and_stripped_of_tags():
    assert _extract_title("<section><h1>Growth <em>Loops</em></h1></section>") == "Growth Loops"


def test_no_heading_returns_none_so_the_request_is_used():
    assert _extract_title("<p>Just a paragraph</p>") is None
    assert _extract_title("Plain text with no heading") is None
