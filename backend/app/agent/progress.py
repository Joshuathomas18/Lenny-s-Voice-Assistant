"""Stage reporting for long-running turns.

An essay takes 60–120s on local CPU inference. A single "thinking…" for two
minutes is indistinguishable from a hang, and users reasonably conclude the app
is broken — which is exactly what happened during testing.

So skills report the phase they are in, and the route forwards each phase to the
client as an SSE `stage` event. The queue decouples the two: a skill emits without
knowing whether anyone is listening, and the route drains without knowing which
skill is running.

`emit` never blocks and never raises. Progress reporting is a convenience, and a
convenience must not be able to fail a request.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Stage:
    """One phase of work, as shown to the user."""

    key: str
    detail: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"stage": self.key}
        if self.detail:
            payload["detail"] = self.detail
        return payload


class ProgressReporter:
    """Bounded, non-blocking channel from a skill to the SSE stream."""

    def __init__(self, maxsize: int = 32):
        self._queue: asyncio.Queue[Stage] = asyncio.Queue(maxsize=maxsize)

    def emit(self, key: str, detail: str | None = None) -> None:
        """Record a phase. Drops silently if the consumer is behind."""
        try:
            self._queue.put_nowait(Stage(key=key, detail=detail))
        except asyncio.QueueFull:
            pass

    async def drain(self) -> list[Stage]:
        """Take everything currently queued, without waiting."""
        out: list[Stage] = []
        while True:
            try:
                out.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                return out


class NullProgress(ProgressReporter):
    """No-op reporter, so skills need no `if progress is not None` guards."""

    def emit(self, key: str, detail: str | None = None) -> None:  # noqa: D102
        return

    async def drain(self) -> list[Stage]:  # noqa: D102
        return []


# Phase keys, kept here so the frontend label map has a single source of truth.
# Any key the UI does not recognise falls back to a generic "Working…".
STAGES = {
    "routing": "Understanding the request",
    "retrieving": "Searching the transcripts",
    "reading": "Reading the sources",
    "generating": "Writing the answer",
    "outlining": "Planning the essay",
    "drafting": "Drafting the essay",
    "checking": "Checking length and structure",
    "revising": "Revising for length",
    "building": "Building the artifact",
    "sanitising": "Checking the artifact is safe",
    "saving": "Saving",
}
