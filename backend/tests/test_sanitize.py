"""Artifact sanitisation.

These are the security tests. Each asserts on an attack the viewer must not
render, and each also asserts the removal is *reported* — a silent strip is worse
than a loud one because nobody learns the model produced something hostile.
"""

from __future__ import annotations

import pytest

from app.agent.sanitize import looks_like_html, scrub_html, strip_code_fence


@pytest.mark.parametrize(
    ("payload", "expected_flag", "banned"),
    [
        ("<p>hi</p><script>alert(1)</script>", "script_tag", "alert(1)"),
        ('<img src=x onerror="steal()">', "event_handler", "onerror"),
        ('<a href="javascript:alert(1)">go</a>', "javascript_url", "javascript:"),
        ('<iframe src="https://evil.test"></iframe>', "iframe_tag", "<iframe"),
        ('<form action="https://evil.test"><input name="pw"></form>', "form_tag", "<form"),
        ('<object data="evil.swf"></object>', "object_or_embed", "<object"),
        ('<style>@import url("https://evil.test/x.css");</style>', "external_import", "@import"),
        ('<meta http-equiv="refresh" content="0;url=https://evil.test">', "meta_refresh", "http-equiv"),
        ('<a href="vbscript:msgbox">x</a>', "vbscript_url", "vbscript:"),
    ],
)
def test_dangerous_constructs_are_removed_and_reported(payload, expected_flag, banned):
    result = scrub_html(payload)
    assert banned.lower() not in result.html.lower(), f"{banned} survived sanitisation"
    assert expected_flag in result.removed, f"{expected_flag} was not reported"
    assert result.was_dangerous is True


def test_safe_markup_survives():
    """Sanitisation must not be so aggressive that artifacts stop being useful."""
    html = (
        '<section class="card"><h1>Pricing</h1>'
        '<p>Charge for <strong>value</strong>, not seats.</p>'
        '<ul><li>Tier one</li><li>Tier two</li></ul>'
        '<table><thead><tr><th>Plan</th></tr></thead><tbody><tr><td>Pro</td></tr></tbody></table>'
        '<style>.card{padding:16px;border-radius:8px}</style>'
        '<a href="https://example.com">docs</a></section>'
    )
    result = scrub_html(html)
    for fragment in ("<h1>", "Pricing", "<strong>", "<ul>", "<table>", "<style>", "padding:16px"):
        assert fragment in result.html, f"{fragment} was stripped from safe markup"
    assert result.removed == []


def test_links_get_noopener_and_svg_is_allowed():
    result = scrub_html('<a href="https://x.test">x</a><svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>')
    assert "noopener" in result.html
    assert "<svg" in result.html and "<circle" in result.html


def test_empty_input_is_not_dangerous():
    result = scrub_html("   ")
    assert result.html == ""
    assert result.was_dangerous is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("```html\n<p>x</p>\n```", "<p>x</p>"),
        ("```markdown\n# Title\n```", "# Title"),
        ("```\n# Title\n```", "# Title"),
        ("# Already clean", "# Already clean"),
        ("```python\nprint(1)\n```", "```python\nprint(1)\n```"),  # foreign language: leave alone
    ],
)
def test_strip_code_fence(raw, expected):
    assert strip_code_fence(raw) == expected


def test_looks_like_html():
    assert looks_like_html("<div>hello</div>") is True
    assert looks_like_html("# Just markdown") is False
