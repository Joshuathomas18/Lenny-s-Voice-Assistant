"""Turn transcripts into retrievable chunks.

Chunking on *turn* boundaries rather than a fixed character window is the whole
point: a chunk never starts mid-sentence, and it always knows which speaker and
which timestamp it began at. That is what lets a citation be specific.

Token counts are estimated as `len(text) / 4` rather than by importing a real
tokeniser. The alternative pulls in tiktoken (and a model-specific vocabulary
that would be wrong for Ollama anyway) to make a chunk-size decision that is
approximate by nature. The estimate is documented and configurable; it is not
used for billing or truncation.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.rag.parse import Turn

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


@dataclass(slots=True)
class Chunk:
    ordinal: int
    text: str
    speaker: str | None
    ts_start: str | None
    ts_start_sec: int | None
    ts_end: str | None
    token_count: int


def _overlap_turns(turns: list[Turn], overlap_tokens: int) -> list[Turn]:
    """Trailing turns of a chunk, up to the overlap budget.

    Overlap exists so an answer that straddles a chunk boundary can still be
    retrieved by either side.
    """
    if overlap_tokens <= 0:
        return []
    kept: list[Turn] = []
    budget = 0
    for turn in reversed(turns):
        cost = estimate_tokens(turn.labelled)
        if budget + cost > overlap_tokens and kept:
            break
        kept.insert(0, turn)
        budget += cost
    return kept


def _emit(turns: list[Turn], ordinal: int) -> Chunk:
    text = "\n\n".join(t.labelled for t in turns)
    speakers = [t.speaker for t in turns if t.speaker]
    ts_values = [t.ts for t in turns if t.ts]
    return Chunk(
        ordinal=ordinal,
        text=text,
        speaker=speakers[0] if speakers else None,
        ts_start=ts_values[0] if ts_values else None,
        ts_start_sec=next((t.ts_sec for t in turns if t.ts_sec is not None), None),
        ts_end=ts_values[-1] if ts_values else None,
        token_count=estimate_tokens(text),
    )


def chunk_turns(
    turns: list[Turn],
    *,
    target_tokens: int = 550,
    overlap_tokens: int = 80,
) -> list[Chunk]:
    """Pack turns into ~target_tokens chunks with a small overlap.

    A single turn longer than the target becomes its own chunk rather than being
    split mid-thought — a monologue answer is more useful whole than halved.
    """
    if not turns:
        return []

    chunks: list[Chunk] = []
    current: list[Turn] = []
    current_tokens = 0
    ordinal = 0

    for turn in turns:
        cost = estimate_tokens(turn.labelled)

        if current and current_tokens + cost > target_tokens:
            chunks.append(_emit(current, ordinal))
            ordinal += 1
            carry = _overlap_turns(current, overlap_tokens)
            # Guard against an overlap that would re-emit the same chunk forever.
            if len(carry) == len(current):
                carry = carry[1:]
            current = list(carry)
            current_tokens = sum(estimate_tokens(t.labelled) for t in current)

        current.append(turn)
        current_tokens += cost

    if current:
        chunks.append(_emit(current, ordinal))

    return chunks
