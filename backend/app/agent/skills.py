"""Router and skills.

Skill boundaries are deliberately narrow, and each one owns its own retrieval
policy — a question wants precision (top 8 chunks), an essay wants breadth
(top 16 across more episodes). Sharing one retrieval call between them would
serve neither well.

The invariant that matters most: **the model is never asked for facts the corpus
cannot support.** `grounded_qa` and `ship30_essay` check retrieval *before*
generating and return a fixed abstention message if the corpus comes up short.
No prompt instruction is trusted to enforce that, because prompt instructions are
suggestions and this needs to be a guarantee.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Literal

from app.agent import prompts
from app.agent.progress import NullProgress, ProgressReporter
from app.agent.sanitize import (
    ScrubResult,
    scrub_html,
    strip_code_fence,
)
from app.core.config import Settings, get_settings
from app.core.logging import Timer, get_logger
from app.llm.base import ChatProvider, Message
from app.rag.search import SearchResult, build_context_block, hybrid_search

log = get_logger("agent.skills")

Intent = Literal["qa", "essay", "artifact", "meta"]
ArtifactKind = Literal["markdown", "html", "essay"]


@dataclass(slots=True)
class ArtifactDraft:
    kind: ArtifactKind
    title: str
    content: str
    word_count: int = 0
    sanitized: bool = False
    scrub_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SkillResult:
    text: str
    skill: str
    grounded: bool
    citations: list[dict] = field(default_factory=list)
    artifact: ArtifactDraft | None = None
    provider: str = ""
    model: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    retrieval: dict | None = None


# ── Routing ───────────────────────────────────────────────────────────────────

# Checked before any model call: deterministic, free, and instant. On a local 3B
# model a classification call costs seconds and is the least reliable link in the
# chain, so we only reach for it when the phrasing is genuinely ambiguous.
_ESSAY_PATTERNS = (
    r"\b(?:write|draft|compose|create|generate)\b.{0,40}\b(?:essay|article|blog\s*post|post|piece|newsletter)\b",
    r"\bship\s*30\b",
    r"\b(?:essay|article|blog\s*post)\b.{0,30}\babout\b",
    r"\blong[-\s]?form\b",
)
_ARTIFACT_PATTERNS = (
    r"\b(?:make|build|create|generate|render|design|give\s+me)\b.{0,50}\b(?:landing\s*page|web\s*page|webpage|html|one[-\s]?pager|dashboard|mock\s*up|mockup|table|checklist|template|cheat\s*sheet|diagram|infographic)\b",
    r"\b(?:markdown|html)\b.{0,30}\b(?:doc|document|file|page|version|artifact)\b",
    r"\bas\s+(?:a\s+)?(?:markdown|html)\b",
    r"\brender\b",
)
_META_PATTERNS = (
    r"\bwho\s+are\s+you\b",
    r"\bwhat\s+(?:can|do)\s+you\s+(?:do|help)\b",
    r"\bwhat\s+(?:are\s+your|data|sources)\b",
    r"\bhow\s+do\s+you\s+work\b",
    r"\bwhat\s+is\s+this\b",
)


def route_heuristic(text: str) -> Intent | None:
    """Unambiguous intents only. Returns None when a model should decide."""
    lowered = text.lower().strip()
    for pattern in _ESSAY_PATTERNS:
        if re.search(pattern, lowered):
            return "essay"
    for pattern in _ARTIFACT_PATTERNS:
        if re.search(pattern, lowered):
            return "artifact"
    if len(lowered) < 90:
        for pattern in _META_PATTERNS:
            if re.search(pattern, lowered):
                return "meta"
    return None


async def route(text: str, provider: ChatProvider, *, settings: Settings) -> tuple[Intent, str]:
    """Return (intent, how_it_was_decided)."""
    if hit := route_heuristic(text):
        log.info("router.heuristic", intent=hit, text=text[:60])
        return hit, "heuristic"

    # A question is the overwhelmingly common case, so short inputs that look
    # interrogative skip the model too.
    if len(text) < 200 and ("?" in text or text.lower().startswith(("how", "what", "why", "when", "should", "is ", "are ", "can "))):
        return "qa", "heuristic_question"

    try:
        with Timer("route", log, text=text[:60]) as t:
            result = await provider.chat(
                [
                    Message(role="system", content=prompts.ROUTER_SYSTEM),
                    Message(role="user", content=text[:1200]),
                ],
                temperature=0.0,
                max_tokens=32,
                json_mode=True,
            )
            raw = result.text.strip()
            intent = "qa"
            match = re.search(r'"intent"\s*:\s*"(\w+)"', raw)
            if match:
                candidate = match.group(1).lower()
                if candidate in ("qa", "essay", "artifact", "meta"):
                    intent = candidate  # type: ignore[assignment]
            else:
                try:
                    parsed = json.loads(raw)
                    if parsed.get("intent") in ("qa", "essay", "artifact", "meta"):
                        intent = parsed["intent"]
                except (ValueError, AttributeError):
                    pass
            t.add(intent=intent)
        return intent, "model"  # type: ignore[return-value]
    except Exception as exc:
        # An unroutable request is still answerable as a question. Failing the
        # whole turn because a classifier hiccuped would be a worse product.
        log.warning("router.failed_defaulting_to_qa", error=str(exc))
        return "qa", "fallback"


# ── Skills ────────────────────────────────────────────────────────────────────


async def grounded_qa(
    question: str,
    provider: ChatProvider,
    *,
    history: list[Message] | None = None,
    settings: Settings | None = None,
    progress: ProgressReporter | None = None,
) -> SkillResult:
    settings = settings or get_settings()
    progress = progress or NullProgress()
    started = time.perf_counter()

    progress.emit("retrieving")
    search = await hybrid_search(question, settings=settings)
    if not search.grounded:
        return _abstain("grounded_qa", search, started, provider)

    context, citations = build_context_block(search.hits)
    progress.emit(
        "generating",
        f"{len(citations)} source{'' if len(citations) == 1 else 's'} found",
    )
    messages: list[Message] = [Message(role="system", content=prompts.QA_SYSTEM)]
    if history:
        messages.extend(history)
    messages.append(
        Message(
            role="user",
            content=prompts.QA_USER_TEMPLATE.format(context=context, question=question),
        )
    )

    with Timer("generate", log, skill="grounded_qa", sources=len(citations)) as t:
        result = await provider.chat(messages, temperature=0.3)
        t.add(output_tokens=result.output_tokens)

    # Report only the sources the answer actually leaned on, when it cited any.
    # Listing all eight retrieved chunks under a three-sentence answer overstates
    # the evidence and trains the reader to ignore citations.
    referenced = prompts.used_markers(result.text)
    shown = [c for c in citations if c["marker"] in referenced] or citations

    return SkillResult(
        text=result.text,
        skill="grounded_qa",
        grounded=True,
        citations=shown,
        provider=result.provider,
        model=result.model,
        prompt_tokens=result.prompt_tokens,
        output_tokens=result.output_tokens,
        latency_ms=int((time.perf_counter() - started) * 1000),
        retrieval=_retrieval_meta(search),
    )


async def ship30_essay(
    topic: str,
    provider: ChatProvider,
    *,
    settings: Settings | None = None,
    progress: ProgressReporter | None = None,
) -> SkillResult:
    """Generate a Ship 30 for 30 style essay, grounded and length-validated."""
    settings = settings or get_settings()
    progress = progress or NullProgress()
    started = time.perf_counter()

    spec = prompts.Ship30Spec(
        target_words=settings.essay_target_words,
        min_words=settings.essay_min_words,
        max_words=settings.essay_max_words,
    )

    # Essays need breadth: more chunks, drawn from more episodes, so the piece can
    # triangulate rather than paraphrase one guest.
    progress.emit("retrieving", "gathering material from across the library")
    search = await hybrid_search(
        topic, settings=settings, top_k=max(16, settings.retrieval_top_k * 2), candidates=60
    )
    if not search.grounded:
        return _abstain("ship30_essay", search, started, provider)

    context, citations = build_context_block(search.hits, max_chars=18000)
    system = prompts.render_essay_system(spec)
    progress.emit(
        "drafting", f"~{spec.target_words} words from {len(citations)} sources"
    )

    with Timer("generate", log, skill="ship30_essay", sources=len(citations)) as t:
        result = await provider.chat(
            [
                Message(role="system", content=system),
                Message(
                    role="user",
                    content=prompts.ESSAY_USER_TEMPLATE.format(context=context, topic=topic),
                ),
            ],
            temperature=0.7,
            max_tokens=max(settings.llm_max_output_tokens, 4096),
        )
        t.add(output_tokens=result.output_tokens)

    progress.emit("checking")
    essay = prompts.normalise_essay_markdown(
        strip_code_fence(result.text, languages=("markdown", "md"))
    )
    check = prompts.validate_essay(essay)
    total_prompt = result.prompt_tokens
    total_output = result.output_tokens

    # One corrective pass when the length lands outside the band. Capped at one:
    # a second attempt on a local model costs more than the improvement is worth,
    # and the result is surfaced honestly either way.
    if check.words < spec.min_words or check.words > spec.max_words:
        instruction = (
            f"Expand it with more specific evidence and examples from the context "
            f"to reach about {spec.target_words} words. Do not pad with filler."
            if check.words < spec.min_words
            else f"Tighten it to about {spec.target_words} words. Cut hedging and "
            f"repetition, keep every section."
        )
        log.info("essay.revising", words=check.words, target=spec.target_words)
        progress.emit("revising", f"draft was {check.words} words, expanding")
        try:
            revision = await provider.chat(
                [
                    Message(role="system", content=system),
                    Message(
                        role="user",
                        content=prompts.ESSAY_REVISION_TEMPLATE.format(
                            actual=check.words,
                            min_words=spec.min_words,
                            max_words=spec.max_words,
                            instruction=instruction,
                            draft=essay,
                        ),
                    ),
                ],
                temperature=0.6,
                max_tokens=max(settings.llm_max_output_tokens, 4096),
            )
            revised = prompts.normalise_essay_markdown(
                strip_code_fence(revision.text, languages=("markdown", "md"))
            )
            revised_check = prompts.validate_essay(revised)
            total_prompt += revision.prompt_tokens
            total_output += revision.output_tokens

            # Accept the revision only if it is better *overall*.
            #
            # Word count alone is the wrong test, and this was a real bug: a
            # revision grew 703 -> 872 words (closer to target, so accepted) while
            # silently dropping every heading and every citation. A longer essay
            # with no structure and no sources is worse than a short correct one,
            # so structure is compared first and length only breaks the tie.
            structure_ok = len(revised_check.problems) <= len(check.problems)
            closer = abs(revised_check.words - spec.target_words) < abs(
                check.words - spec.target_words
            )
            if structure_ok and closer:
                essay, check = revised, revised_check
                log.info("essay.revision_accepted", words=revised_check.words)
            else:
                log.info(
                    "essay.revision_rejected",
                    reason="structure_regressed" if not structure_ok else "not_closer",
                    draft_words=check.words,
                    draft_problems=check.problems,
                    revised_words=revised_check.words,
                    revised_problems=revised_check.problems,
                )
        except Exception as exc:
            log.warning("essay.revision_failed", error=str(exc))

    if check.problems:
        log.info("essay.structure_warnings", problems=check.problems, words=check.words)

    title = _extract_title(essay) or f"Essay: {topic[:60]}"
    referenced = prompts.used_markers(essay)
    shown = [c for c in citations if c["marker"] in referenced] or citations[:6]

    return SkillResult(
        text=essay,
        skill="ship30_essay",
        grounded=True,
        citations=shown,
        artifact=ArtifactDraft(
            kind="essay", title=title, content=essay, word_count=check.words
        ),
        provider=result.provider,
        model=result.model,
        prompt_tokens=total_prompt,
        output_tokens=total_output,
        latency_ms=int((time.perf_counter() - started) * 1000),
        retrieval={
            **(_retrieval_meta(search) or {}),
            "essay_words": check.words,
            "essay_headings": check.headings,
            "essay_citations": check.distinct_citations,
            "essay_warnings": check.problems,
        },
    )


async def artifact_builder(
    request: str,
    provider: ChatProvider,
    *,
    kind: ArtifactKind | None = None,
    history: list[Message] | None = None,
    settings: Settings | None = None,
    progress: ProgressReporter | None = None,
) -> SkillResult:
    """Build a Markdown or HTML artifact from the conversation.

    Artifacts are allowed to be ungrounded — "make this a landing page" is a
    formatting request about the conversation, not a factual query. We still
    attach retrieval when the request reads like it needs evidence, and label
    `grounded` truthfully either way.
    """
    settings = settings or get_settings()
    progress = progress or NullProgress()
    started = time.perf_counter()
    kind = kind or ("html" if _wants_html(request) else "markdown")

    search: SearchResult | None = None
    context_block = ""
    citations: list[dict] = []
    if _needs_evidence(request):
        progress.emit("retrieving")
        search = await hybrid_search(request, settings=settings, top_k=6)
        if search.grounded:
            context, citations = build_context_block(search.hits, max_chars=8000)
            context_block = f"CONTEXT (excerpts from Lenny's Podcast):\n\n{context}\n"

    history_text = _render_history(history)
    system = (
        prompts.ARTIFACT_HTML_SYSTEM if kind == "html" else prompts.ARTIFACT_MARKDOWN_SYSTEM
    )
    progress.emit("building", f"{kind} document")

    with Timer("generate", log, skill="artifact_builder", kind=kind) as t:
        result = await provider.chat(
            [
                Message(role="system", content=system),
                Message(
                    role="user",
                    content=prompts.ARTIFACT_USER_TEMPLATE.format(
                        history=history_text,
                        context_block=context_block,
                        request=request,
                        kind=kind,
                    ),
                ),
            ],
            temperature=0.4,
            max_tokens=max(settings.llm_max_output_tokens, 4096),
        )
        t.add(output_tokens=result.output_tokens)

    content = strip_code_fence(result.text, languages=("html", "markdown", "md"))
    scrub: ScrubResult | None = None
    if kind == "html":
        progress.emit("sanitising")
        scrub = scrub_html(content)
        content = scrub.html
        if scrub.removed:
            log.warning("artifact.scrubbed", removed=scrub.removed)

    title = _extract_title(content) or _title_from_request(request)
    summary = (
        f"I've built a {kind} artifact — **{title}** — from our conversation. "
        "It's open in the viewer beside the chat."
    )
    if scrub and scrub.removed:
        summary += (
            f"\n\nFor safety I removed: {', '.join(scrub.removed)}. Generated HTML is "
            "rendered in a sandboxed frame that cannot run scripts or reach the network."
        )

    return SkillResult(
        text=summary,
        skill="artifact_builder",
        grounded=bool(citations),
        citations=citations,
        artifact=ArtifactDraft(
            kind=kind,
            title=title,
            content=content,
            word_count=prompts.count_words(content),
            sanitized=bool(scrub and scrub.removed),
            scrub_notes=list(scrub.removed) if scrub else [],
        ),
        provider=result.provider,
        model=result.model,
        prompt_tokens=result.prompt_tokens,
        output_tokens=result.output_tokens,
        latency_ms=int((time.perf_counter() - started) * 1000),
        retrieval=_retrieval_meta(search) if search else None,
    )


async def meta_answer(
    question: str,
    provider: ChatProvider,
    *,
    settings: Settings | None = None,
) -> SkillResult:
    """Answer questions about the assistant. No retrieval, so never 'grounded'."""
    settings = settings or get_settings()
    started = time.perf_counter()
    result = await provider.chat(
        [
            Message(role="system", content=prompts.META_SYSTEM),
            Message(role="user", content=question),
        ],
        temperature=0.3,
        max_tokens=400,
    )
    return SkillResult(
        text=result.text,
        skill="meta",
        grounded=False,
        provider=result.provider,
        model=result.model,
        prompt_tokens=result.prompt_tokens,
        output_tokens=result.output_tokens,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


def _abstain(
    skill: str, search: SearchResult, started: float, provider: ChatProvider
) -> SkillResult:
    log.info(
        "skill.abstained",
        skill=skill,
        query=search.query[:80],
        max_similarity=round(search.max_similarity, 4)
        if search.max_similarity is not None
        else None,
        lexical_hits=search.lexical_hits,
    )
    return SkillResult(
        text=prompts.ABSTENTION_MESSAGE,
        skill=skill,
        grounded=False,
        citations=[],
        provider=provider.name,
        model=provider.model,
        latency_ms=int((time.perf_counter() - started) * 1000),
        retrieval=_retrieval_meta(search),
    )


def _retrieval_meta(search: SearchResult) -> dict:
    return {
        "strategies": search.strategies,
        "hits": len(search.hits),
        "top_score": round(search.top_score, 6),
        "max_similarity": round(search.max_similarity, 4)
        if search.max_similarity is not None
        else None,
        "lexical_hits": search.lexical_hits,
        "grounded": search.grounded,
    }


def _wants_html(request: str) -> bool:
    lowered = request.lower()
    if re.search(r"\b(html|css|landing\s*page|web\s*page|webpage|styled|visual|mock\s*up|mockup|infographic|diagram)\b", lowered):
        return True
    return not re.search(r"\b(markdown|md|doc|document|notes|checklist|outline)\b", lowered)


def _needs_evidence(request: str) -> bool:
    """Does this artifact request involve claims that should be sourced?"""
    lowered = request.lower()
    formatting_only = re.search(
        r"\b(this|that|above|our conversation|the answer|what you (just )?said|previous)\b", lowered
    )
    return not formatting_only


def _render_history(history: list[Message] | None, *, max_chars: int = 6000) -> str:
    if not history:
        return "(no prior turns)"
    parts = [f"{m.role.upper()}: {m.content}" for m in history if m.role in ("user", "assistant")]
    text = "\n\n".join(parts)
    return text[-max_chars:] if len(text) > max_chars else text


def _extract_title(content: str) -> str | None:
    if m := re.search(r"^#\s+(.+)$", content, re.MULTILINE):
        return m.group(1).strip()[:120]
    if m := re.search(r"<h1[^>]*>(.*?)</h1>", content, re.IGNORECASE | re.DOTALL):
        return re.sub(r"<[^>]+>", "", m.group(1)).strip()[:120] or None
    return None


def _title_from_request(request: str) -> str:
    """Derive a readable artifact title from the user's phrasing.

    Two subtleties, both of which produced visibly broken titles:

    * Article alternation must be longest-first with a word boundary. `(?:a|an)`
      matches the "a" inside "an", so "Make an HTML page" became "n HTML page".
    * `str.capitalize()` lowercases the remainder, turning "HTML" into "html".
      Only the first character should change, and only if it is not already
      part of an acronym.
    """
    cleaned = re.sub(
        r"^(?:please\s+)?(?:can you\s+)?"
        r"(?:make|build|create|generate|render|design|write|give)\s+"
        r"(?:me\s+)?(?:an|a|the)\b\s*",
        "",
        request.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = cleaned[:70].strip(" .?!,;:")
    if not cleaned:
        return "Artifact"
    return cleaned[0].upper() + cleaned[1:]
