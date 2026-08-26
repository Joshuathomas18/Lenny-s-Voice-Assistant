"""Artifact scrubbing — the server half of the two-layer artifact defence.

Threat model. The model writes HTML; the browser renders it. Anything the model
can be persuaded to emit — by a prompt injection buried in a transcript, or just
by hallucinating — becomes markup in the evaluator's page. So generated HTML is
treated as untrusted input, exactly like a user upload.

Two layers, because either alone is insufficient:

1. **Here (server).** Strip scripts, event handlers, and URL schemes that can
   execute or exfiltrate, *before* the artifact is persisted. A stored artifact
   is therefore clean at rest, so a future viewer bug cannot resurrect an old
   payload.
2. **The viewer (client).** Render inside a sandboxed iframe with an opaque
   origin and a `default-src 'none'` CSP. That is what actually contains
   anything this layer misses — see `docs/architecture.md`.

Defence in depth matters here because sanitisation is a blocklist-shaped problem
and blocklists leak. The iframe is the real boundary; this layer reduces what
ever reaches it and records what it removed, so the removal is auditable rather
than invisible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import nh3

# Structural and text markup an artifact legitimately needs. Note the absences:
# no <script>, <iframe>, <object>, <embed>, <form>, <input>, <link>, <meta>.
ALLOWED_TAGS: set[str] = {
    "a", "abbr", "article", "aside", "b", "blockquote", "br", "button", "caption",
    "code", "col", "colgroup", "dd", "details", "div", "dl", "dt", "em", "figcaption",
    "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "i",
    "img", "kbd", "label", "li", "main", "mark", "nav", "ol", "p", "pre", "q",
    "s", "section", "small", "span", "strong", "sub", "summary", "sup", "table",
    "tbody", "td", "tfoot", "th", "thead", "time", "tr", "u", "ul", "style",
    "svg", "path", "circle", "rect", "line", "polyline", "polygon", "g", "text",
}

# `style` is permitted because visual artifacts are much of the point; it cannot
# execute, and the CSP blocks the network fetches CSS could otherwise trigger.
ALLOWED_ATTRIBUTES: dict[str, set[str]] = {
    "*": {"class", "id", "style", "title", "role", "aria-label", "aria-hidden", "lang"},
    # No "rel" here: nh3 manages it via `link_rel` below and rejects the pair.
    "a": {"href", "target"},
    "img": {"src", "alt", "width", "height", "loading"},
    "td": {"colspan", "rowspan", "align"},
    "th": {"colspan", "rowspan", "align", "scope"},
    "col": {"span"},
    "colgroup": {"span"},
    "time": {"datetime"},
    "svg": {"viewBox", "xmlns", "width", "height", "fill", "stroke"},
    "path": {"d", "fill", "stroke", "stroke-width", "stroke-linecap"},
    "circle": {"cx", "cy", "r", "fill", "stroke"},
    "rect": {"x", "y", "width", "height", "fill", "stroke", "rx"},
    "line": {"x1", "y1", "x2", "y2", "stroke", "stroke-width"},
    "polyline": {"points", "fill", "stroke"},
    "polygon": {"points", "fill", "stroke"},
    "g": {"fill", "stroke", "transform"},
    "text": {"x", "y", "fill", "font-size", "text-anchor"},
}

# Only schemes that cannot execute. `javascript:`, `data:` (in hrefs) and `vbscript:`
# are excluded; `data:` stays allowed for images via the img-src CSP directive.
ALLOWED_URL_SCHEMES: set[str] = {"http", "https", "mailto", "#"}

# Tags whose *contents* are discarded too, not just the tag. Without this,
# `<script>alert(1)</script>` would render `alert(1)` as visible text.
#
# Must be set explicitly: ammonia's default is {"script", "style"}, and because we
# deliberately allow `<style>` (visual artifacts need CSS), leaving the default in
# place makes `style` appear in both lists and panics the Rust extension.
CLEAN_CONTENT_TAGS: set[str] = {"script", "noscript"}

# Patterns reported before nh3 runs, so the log names what was present rather
# than only what survived.
_SUSPICIOUS = (
    ("script_tag", re.compile(r"<\s*script", re.IGNORECASE)),
    ("iframe_tag", re.compile(r"<\s*iframe", re.IGNORECASE)),
    ("object_or_embed", re.compile(r"<\s*(object|embed|applet)", re.IGNORECASE)),
    ("form_tag", re.compile(r"<\s*form", re.IGNORECASE)),
    ("event_handler", re.compile(r"\son[a-z]+\s*=", re.IGNORECASE)),
    ("javascript_url", re.compile(r"javascript\s*:", re.IGNORECASE)),
    ("vbscript_url", re.compile(r"vbscript\s*:", re.IGNORECASE)),
    ("data_url_non_image", re.compile(r"data:(?!image/)", re.IGNORECASE)),
    ("external_import", re.compile(r"@import", re.IGNORECASE)),
    ("meta_refresh", re.compile(r"<\s*meta[^>]+http-equiv", re.IGNORECASE)),
    ("srcdoc_attr", re.compile(r"\ssrcdoc\s*=", re.IGNORECASE)),
)


@dataclass(slots=True)
class ScrubResult:
    html: str
    removed: list[str] = field(default_factory=list)
    changed: bool = False

    @property
    def was_dangerous(self) -> bool:
        return bool(self.removed)


def scrub_html(raw: str) -> ScrubResult:
    """Return sanitised HTML plus the list of dangerous constructs found."""
    if not raw or not raw.strip():
        return ScrubResult(html="", removed=[], changed=False)

    found = [name for name, pattern in _SUSPICIOUS if pattern.search(raw)]

    cleaned = nh3.clean(
        raw,
        tags=ALLOWED_TAGS,
        attributes={k: set(v) for k, v in ALLOWED_ATTRIBUTES.items()},
        url_schemes=ALLOWED_URL_SCHEMES,
        link_rel="noopener noreferrer nofollow",
        strip_comments=True,
        clean_content_tags=CLEAN_CONTENT_TAGS,
    )
    cleaned = neutralise_css(cleaned)

    return ScrubResult(
        html=cleaned,
        removed=sorted(set(found)),
        changed=cleaned.strip() != raw.strip(),
    )


# CSS can fetch too. `@import url(...)` and `background: url(https://...)` are
# both outbound requests, and a request URL is a channel — enough to leak that an
# artifact was opened, or smuggle data in a path. The iframe CSP already blocks
# these, but sanitising here means a stored artifact is inert on its own rather
# than relying entirely on one layer.
_CSS_IMPORT = re.compile(r"@import[^;}]*[;]?", re.IGNORECASE)
_CSS_REMOTE_URL = re.compile(r"url\(\s*['\"]?\s*(?:https?:)?//[^)]*\)", re.IGNORECASE)


def neutralise_css(html: str) -> str:
    if "@import" not in html.lower() and "url(" not in html.lower():
        return html
    html = _CSS_IMPORT.sub("", html)
    return _CSS_REMOTE_URL.sub("url()", html)


def strip_code_fence(text: str, *, languages: tuple[str, ...] = ("html", "markdown", "md")) -> str:
    """Unwrap a fenced code block if the model wrapped its whole answer in one.

    Models routinely return ```html ...``` when asked for an artifact. Rendering
    the fence markers verbatim would be a visible papercut in the viewer.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped

    first = lines[0][3:].strip().lower()
    if first and first not in languages:
        return stripped

    if lines[-1].strip().startswith("```"):
        return "\n".join(lines[1:-1]).strip()
    return "\n".join(lines[1:]).strip()


def looks_like_html(text: str) -> bool:
    return bool(re.search(r"<\s*(html|body|div|section|h[1-6]|table|svg|p)\b", text, re.IGNORECASE))
