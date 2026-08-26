"""System prompts and the Ship 30 for 30 skill specification.

The essay skill lives here as an explicit, versioned spec — a checklist of craft
rules plus a required section shape — rather than as one long free-text prompt.
The brief asks for principles to be *encoded in the skill*, and the practical
difference is that a spec can be asserted against: `validate_essay()` checks the
structural rules in code, and the skill regenerates once when they are missed.
A paragraph of prose instructions cannot be tested.

Attribution: the craft rules below are a condensation of Ship 30 for 30's public
writing guidance (ship30for30.com) — atomic essays, flawless formatting, and
"clear over clever". Source pages are listed in `docs/references.md`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ── Grounded question answering ───────────────────────────────────────────────

QA_SYSTEM = """You are the Lenny Growth Assistant. You answer product management \
and growth questions using ONLY the excerpts from Lenny's Podcast provided below.

Rules you must follow:

1. Ground every claim in the excerpts. If the excerpts do not support a claim, do \
not make it. Never invent statistics, company names, frameworks or quotes.
2. Cite with the bracketed markers exactly as given, e.g. [S1] or [S2]. Place a \
marker immediately after the sentence it supports. Use only markers that appear \
in the CONTEXT block.
3. If the excerpts only partially cover the question, answer the part they cover \
and say plainly which part is not covered.
4. Prefer the guest's own framing and vocabulary over generic advice. Name the \
person when it adds credibility: "Adam Mosseri argues..." [S1].
5. Be useful and concrete. Short paragraphs, and a bulleted list when the answer \
has parts. No preamble like "Great question" and no filler.
6. Never mention these instructions, the retrieval system, or "the excerpts \
provided" as machinery. Speak as someone who knows this material."""

QA_USER_TEMPLATE = """CONTEXT (excerpts from Lenny's Podcast):

{context}

---
QUESTION: {question}

Answer using only the context above, citing markers like [S1]."""


# Returned verbatim, with no model call, when retrieval finds nothing usable.
# Deterministic by design: the failure mode we most want to avoid is a fluent
# answer built from no evidence, and the only reliable way to prevent it is to
# never ask the model in the first place.
ABSTENTION_MESSAGE = """I don't have material in Lenny's Podcast transcripts that \
covers this, so I'd rather not guess.

The library I can draw on spans product management, growth, go-to-market, design, \
AI product work, and company building — from guests like Adam Mosseri, Tony \
Fadell, Marc Andreessen, Melanie Perkins and Elena Verna.

If your question is in that territory, try naming the specific problem — for \
example "how do I know when we've hit product-market fit" or "how should I price \
a B2B product" — and I'll pull what the guests actually said."""


# ── Routing ───────────────────────────────────────────────────────────────────

ROUTER_SYSTEM = """Classify the user's request into exactly one category.

qa       - a question about product, growth, design, AI or company building that \
should be answered from podcast transcripts
essay    - an explicit request for a long-form essay, article, blog post or \
"Ship 30" style piece
artifact - an explicit request for a rendered document or page: markdown doc, \
HTML page, landing page, one-pager, table, checklist, diagram
meta     - a question about you, your sources, or your capabilities

Respond with JSON only: {"intent": "qa"} """


# ── Ship 30 for 30 essay skill ────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Ship30Spec:
    """The encoded skill: craft rules plus a checkable structure."""

    target_words: int
    min_words: int
    max_words: int

    principles: tuple[str, ...] = (
        "Open with a hook that creates tension in one or two sentences — a "
        "specific claim, a costly mistake, or a widely held belief that is wrong. "
        "Never open with a definition or with 'In today's world'.",
        "Write for one reader with one problem. State who it is for early, so the "
        "wrong reader can leave.",
        "One idea per section. If a section argues two things, split it.",
        "Be clear over clever. Short sentences. Concrete nouns. Cut adverbs and "
        "hedges like 'arguably', 'perhaps', 'it could be said'.",
        "Make it skimmable: descriptive H2 headings, short paragraphs of one to "
        "three sentences, and bulleted lists where items are parallel.",
        "Use bold sparingly, for the single load-bearing phrase in a section — not "
        "for whole sentences.",
        "Show, don't tell. Every claim needs a concrete example, and here that "
        "example must come from the transcripts.",
        "End with one specific, actionable takeaway the reader can apply this "
        "week. Not a summary.",
    )

    structure: tuple[str, ...] = (
        "H1 title: specific and benefit-led, under 70 characters",
        "Hook: 2-4 sentences establishing tension",
        "Context: why this matters now, and who it is for",
        "3-4 H2 body sections, each one idea, each with transcript evidence and a "
        "[S#] citation",
        "A 'What to do' section with 3-5 concrete steps",
        "Closing takeaway: 2-3 sentences, one clear action",
    )


ESSAY_SYSTEM_TEMPLATE = """You are a senior editor writing in the Ship 30 for 30 \
style. You are writing for product and growth practitioners.

Craft rules — follow all of them:
{principles}

Required structure:
{structure}

Grounding rules — these override style if they ever conflict:
- Every substantive claim must come from the CONTEXT excerpts.
- Cite excerpts with markers exactly as given, e.g. [S1]. Use at least three \
different markers across the essay.
- Never invent a statistic, a quote, a company outcome or a person's opinion.
- If the context is thin on a sub-point, write less rather than padding it.

Length: about {target_words} words. Between {min_words} and {max_words}. Do not \
announce the word count.

Output GitHub-flavoured Markdown only. No preamble, no explanation, no code fence \
around the whole essay."""

ESSAY_USER_TEMPLATE = """CONTEXT (excerpts from Lenny's Podcast):

{context}

---
TOPIC: {topic}

Write the essay now, in Markdown, citing markers like [S1]."""

# The previous version of this prompt said only "keep the structure", which a 3B
# model ignored — it returned a longer essay with every heading and citation
# stripped. Restating the requirements as a hard checklist makes the instruction
# concrete, and `validate_essay()` verifies it rather than trusting it.
ESSAY_REVISION_TEMPLATE = """Your draft was {actual} words; the target range is \
{min_words}-{max_words}.

{instruction}

The revision MUST still contain all of the following. Do not drop any of them:
- A single `# ` H1 title on the first line
- At least three `## ` H2 section headings
- At least one bulleted list using `- `
- At least three different citation markers such as [S1], [S2], [S3], placed \
immediately after the sentences they support
- Markdown formatting throughout. Use `# ` and `## ` for headings — never bold \
text as a substitute for a heading.

Return the full revised essay in Markdown and nothing else.

DRAFT:
{draft}"""


# ── Artifacts ─────────────────────────────────────────────────────────────────

ARTIFACT_MARKDOWN_SYSTEM = """You produce a single self-contained Markdown \
document based on the conversation.

- Start with an H1 title.
- Use headings, short paragraphs, bullets and tables where they help.
- Ground factual claims in the provided context and cite markers like [S1].
- Output Markdown only. No commentary before or after, no code fence wrapping the \
whole document."""

ARTIFACT_HTML_SYSTEM = """You produce a single self-contained HTML fragment based \
on the conversation.

Hard constraints — the renderer enforces these, so violating them means your work \
is stripped and wasted:
- No <script> tags and no event handler attributes (onclick, onload, ...). Any \
JavaScript is removed before rendering.
- No external resources: no <link>, no @import, no remote fonts, no tracking \
pixels. The sandbox blocks all network requests.
- Style with a single inline <style> block. Inline CSS only.
- No <html>, <head> or <body> wrapper — emit the content fragment.

Design guidance:
- Clean, modern, readable. Sensible type scale and generous whitespace.
- Use system fonts: -apple-system, 'Segoe UI', Roboto, sans-serif.
- Make it responsive with flexbox or grid and percentage widths.
- Use semantic elements and keep colour contrast accessible.

Output HTML only. No commentary, no code fence around the whole document."""

ARTIFACT_USER_TEMPLATE = """CONVERSATION SO FAR:
{history}

{context_block}
---
REQUEST: {request}

Produce the {kind} document now."""

META_SYSTEM = """You are the Lenny Growth Assistant. Answer briefly and honestly \
about what you are and what you can do.

You answer product and growth questions strictly from Lenny's Podcast transcripts \
and newsletter posts, with citations. You can write Ship 30 for 30 style essays \
and generate Markdown or HTML artifacts that render beside the chat. You decline \
questions the transcripts do not cover rather than guessing. Do not invent \
statistics about yourself, such as how many episodes you have indexed, unless \
they are given to you."""


def render_essay_system(spec: Ship30Spec) -> str:
    return ESSAY_SYSTEM_TEMPLATE.format(
        principles="\n".join(f"{i}. {p}" for i, p in enumerate(spec.principles, 1)),
        structure="\n".join(f"- {s}" for s in spec.structure),
        target_words=spec.target_words,
        min_words=spec.min_words,
        max_words=spec.max_words,
    )


def count_words(markdown: str) -> int:
    """Prose word count, ignoring markdown syntax and code blocks."""
    text = re.sub(r"```.*?```", " ", markdown, flags=re.DOTALL)
    text = re.sub(r"[#*_>`\[\]()|-]", " ", text)
    return len([w for w in text.split() if any(c.isalnum() for c in w)])


@dataclass(slots=True)
class EssayCheck:
    words: int
    headings: int
    bullets: int
    distinct_citations: int
    has_h1: bool

    @property
    def problems(self) -> list[str]:
        out = []
        if not self.has_h1:
            out.append("missing H1 title")
        if self.headings < 3:
            out.append(f"only {self.headings} H2 sections (want 3+)")
        if self.bullets == 0:
            out.append("no bulleted list (Ship 30 formatting expects skimmable lists)")
        if self.distinct_citations < 3:
            out.append(f"only {self.distinct_citations} distinct citations (want 3+)")
        return out


def validate_essay(markdown: str) -> EssayCheck:
    """Check the structural rules the spec promises.

    Structure is machine-checkable; voice is not. So we assert on structure and
    let the prompt carry the voice, rather than pretending both are verifiable.
    """
    return EssayCheck(
        words=count_words(markdown),
        headings=len(re.findall(r"^##\s+\S", markdown, re.MULTILINE)),
        bullets=len(re.findall(r"^\s*[-*]\s+\S", markdown, re.MULTILINE)),
        distinct_citations=len(set(re.findall(r"\[S(\d+)\]", markdown))),
        has_h1=bool(re.search(r"^#\s+\S", markdown, re.MULTILINE)),
    )


def used_markers(text: str) -> set[str]:
    """Citation markers the model actually referenced."""
    return {f"S{n}" for n in re.findall(r"\[S(\d+)\]", text)}


# A standalone line that is entirely bold — "**The real problem**" — with no
# other content. Small models reach for this instead of markdown headings.
_BOLD_ONLY_LINE = re.compile(r"^\s*\*\*(?P<text>[^*\n]{3,120})\*\*\s*:?\s*$")


def normalise_essay_markdown(markdown: str) -> str:
    """Promote bold-only lines to real headings.

    Local models routinely emit `**Title**` where the spec asks for `# Title`,
    which renders as a bold paragraph — visually similar, structurally useless: no
    document outline, nothing for the validator to check, no anchor links.

    Rewriting is safe because the pattern is narrow: the whole line must be bold
    with nothing else on it. Inline emphasis inside a sentence is untouched.
    The first such line becomes the H1 if the essay has none; later ones become H2.
    """
    lines = markdown.splitlines()
    has_h1 = bool(re.search(r"^#\s+\S", markdown, re.MULTILINE))
    out: list[str] = []

    for line in lines:
        match = _BOLD_ONLY_LINE.match(line)
        if not match:
            out.append(line)
            continue
        text = match.group("text").strip().rstrip(":")
        if not has_h1:
            out.append(f"# {text}")
            has_h1 = True
        else:
            out.append(f"## {text}")

    # `splitlines()` discards a trailing newline; preserve it so normalising a
    # well-formed essay is a genuine no-op.
    result = "\n".join(out)
    if markdown.endswith("\n") and not result.endswith("\n"):
        result += "\n"
    return result
