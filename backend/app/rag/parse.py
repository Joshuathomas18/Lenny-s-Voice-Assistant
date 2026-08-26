"""Parse the Lenny corpus markdown.

Upstream shape (verified against the live repo):

    ---
    title: "Adam Mosseri: AI is a tailwind for authenticity"
    date: "2026-07-09"
    type: "podcast"
    guest: "Adam Mosseri"
    post_url: "https://www.lennysnewsletter.com/p/..."
    description: "..."
    word_count: 12640
    ---
    **Adam Mosseri** (00:00:00):
    No, I think taste matters a ton...
    **Lenny Rachitsky** (00:00:23):
    What's something that...

Speaker turns are what make this corpus worth grounding on: keeping the speaker
and the timestamp attached to every chunk means a citation can say *who* said it
and *when*, which is checkable. Newsletters have no turns, so they are parsed as
heading-delimited sections instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import yaml

# "**Speaker Name** (00:12:34):"  — tolerates MM:SS as well as HH:MM:SS.
TURN_RE = re.compile(
    r"^\*\*(?P<speaker>[^*\n]{1,120})\*\*\s*\((?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\)\s*:\s*$",
    re.MULTILINE,
)

FRONTMATTER_RE = re.compile(r"^---\s*\n(?P<yaml>.*?)\n---\s*\n?", re.DOTALL)

MD_HEADING_RE = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)


@dataclass(slots=True)
class Turn:
    """One speaker turn, or one newsletter section."""

    speaker: str | None
    ts: str | None
    ts_sec: int | None
    text: str

    @property
    def labelled(self) -> str:
        """Text with its attribution inline, as handed to the model."""
        if self.speaker and self.ts:
            return f"{self.speaker} ({self.ts}): {self.text}"
        if self.speaker:
            return f"{self.speaker}: {self.text}"
        return self.text


@dataclass(slots=True)
class ParsedDoc:
    meta: dict[str, Any]
    turns: list[Turn] = field(default_factory=list)
    body: str = ""

    @property
    def title(self) -> str:
        return str(self.meta.get("title") or "Untitled")

    @property
    def source_type(self) -> str:
        t = str(self.meta.get("type") or "").lower()
        return t if t in ("podcast", "newsletter") else "podcast"

    @property
    def guest(self) -> str | None:
        g = self.meta.get("guest")
        return str(g) if g else None

    @property
    def post_url(self) -> str | None:
        u = self.meta.get("post_url")
        return str(u) if u else None


def ts_to_seconds(ts: str | None) -> int | None:
    """Parse HH:MM:SS or MM:SS. Returns None for anything unparsable.

    Never raises: a malformed timestamp in one transcript should cost that chunk
    its deep-link, not abort the whole ingestion run.
    """
    if not ts:
        return None
    try:
        parts = [int(p) for p in ts.split(":")]
    except ValueError:
        return None
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h, m, s = 0, parts[0], parts[1]
    else:
        return None
    return h * 3600 + m * 60 + s


def split_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Return (metadata, body). Missing or malformed frontmatter is tolerated."""
    m = FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    try:
        meta = yaml.safe_load(m.group("yaml")) or {}
        if not isinstance(meta, dict):
            meta = {}
    except yaml.YAMLError:
        meta = {}
    return meta, raw[m.end() :]


def parse_turns(body: str) -> list[Turn]:
    """Split a transcript body on speaker headers."""
    matches = list(TURN_RE.finditer(body))
    if not matches:
        return []

    turns: list[Turn] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        text = body[start:end].strip()
        if not text:
            continue
        ts = m.group("ts")
        turns.append(
            Turn(
                speaker=m.group("speaker").strip(),
                ts=ts,
                ts_sec=ts_to_seconds(ts),
                text=text,
            )
        )
    return turns


def parse_sections(body: str) -> list[Turn]:
    """Newsletter fallback: split on markdown headings, else on blank lines.

    Sections carry no speaker or timestamp, so citations for newsletters name the
    post rather than a moment. That difference is deliberate and visible.
    """
    body = body.strip()
    if not body:
        return []

    bounds = [m.start() for m in MD_HEADING_RE.finditer(body)]
    if bounds:
        if bounds[0] != 0:
            bounds.insert(0, 0)
        bounds.append(len(body))
        pieces = [body[bounds[i] : bounds[i + 1]].strip() for i in range(len(bounds) - 1)]
    else:
        pieces = [p.strip() for p in re.split(r"\n\s*\n", body)]

    return [Turn(speaker=None, ts=None, ts_sec=None, text=p) for p in pieces if p]


def parse_document(raw: str) -> ParsedDoc:
    meta, body = split_frontmatter(raw)
    doc = ParsedDoc(meta=meta, body=body)
    doc.turns = parse_turns(body) or parse_sections(body)
    return doc
