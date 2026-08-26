"""SSE wire-format contract.

This exists because of a real bug: `sse-starlette` terminates lines with CRLF,
while the frontend parser searched for a bare "\\n\\n" frame boundary. No frame
boundary was ever found, so the browser rendered nothing — while the backend
completed every turn successfully and the API tests passed.

The lesson encoded here: verifying the API is not the same as verifying the
transport the browser actually consumes. These tests pin the byte-level shape the
client parses, so a change in either direction fails loudly.
"""

from __future__ import annotations

import pytest
from sse_starlette.sse import ServerSentEvent


def _render(event: ServerSentEvent) -> bytes:
    encoded = event.encode()
    return encoded if isinstance(encoded, bytes) else str(encoded).encode()


def test_frames_use_crlf_and_end_with_a_blank_line():
    """Documents the actual wire format, so a client can be written against it."""
    raw = _render(ServerSentEvent(data='{"a": 1}', event="message"))

    assert b"event: message" in raw
    assert b'data: {"a": 1}' in raw
    # CRLF, not LF. A parser splitting on b"\n\n" will not find a boundary here.
    assert raw.endswith(b"\r\n\r\n")
    assert b"\n\n" not in raw


def test_the_naive_lf_boundary_search_finds_nothing():
    """The exact failure mode, pinned.

    If this ever starts passing with a plain LF split, the frontend's
    normalisation step has become unnecessary — but until then, removing it
    breaks the UI silently.
    """
    stream = b"".join(
        _render(ServerSentEvent(data="{}", event=name)) for name in ("accepted", "stage", "done")
    )
    assert stream.count(b"\r\n\r\n") == 3
    assert stream.count(b"\n\n") == 0


@pytest.mark.parametrize("line_ending", [b"\r\n", b"\n", b"\r"])
def test_client_normalisation_handles_every_spec_line_ending(line_ending: bytes):
    """Mirrors the frontend's `.replace(/\\r\\n?/g, '\\n')` normalisation.

    The SSE spec permits CRLF, LF or a bare CR, so the client normalises rather
    than assuming one. This asserts all three collapse to the same frames.
    """
    frame = line_ending.join([b"event: message", b'data: {"ok": true}', b"", b""])
    normalised = frame.replace(b"\r\n", b"\n").replace(b"\r", b"\n")

    frames = [f for f in normalised.split(b"\n\n") if f.strip()]
    assert len(frames) == 1
    assert b"event: message" in frames[0]
    assert b'data: {"ok": true}' in frames[0]


def test_json_payloads_survive_a_single_data_line():
    """Citations make payloads large; they must not be split across data lines.

    A multi-line `data:` payload would need the client to join lines before
    parsing JSON. This asserts the server keeps it on one line, which is what the
    client assumes.
    """
    payload = '{"content": "answer", "citations": [' + ",".join(
        f'{{"marker": "S{i}", "title": "Episode {i}"}}' for i in range(1, 9)
    ) + "]}"
    raw = _render(ServerSentEvent(data=payload, event="message"))

    data_lines = [ln for ln in raw.split(b"\r\n") if ln.startswith(b"data:")]
    assert len(data_lines) == 1, "payload was split across multiple data lines"
    assert payload.encode() in raw


def _take_frames(buffer: str) -> tuple[list[str], str]:
    """Mirror of the client's `takeFrame`: earliest of CRLFCRLF / LFLF / CRCR."""
    frames: list[str] = []
    while True:
        index, width = -1, 0
        for terminator in ("\r\n\r\n", "\n\n", "\r\r"):
            found = buffer.find(terminator)
            if found != -1 and (index == -1 or found < index):
                index, width = found, len(terminator)
        if index == -1:
            return frames, buffer
        frames.append(buffer[:index])
        buffer = buffer[index + width :]


def _parse(frame: str) -> dict | None:
    import json
    import re

    data: list[str] = []
    for raw in re.split(r"\r\n|\n|\r", frame):
        line = raw.rstrip("\r")
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            data.append(line[5:].strip())
    if not data:
        return None
    try:
        return json.loads("\n".join(data))
    except ValueError:
        return None


@pytest.mark.parametrize("split_at", list(range(1, 60)))
def test_frames_survive_a_chunk_split_at_any_byte(split_at: int):
    """The bug that made answers invisible until a manual refresh.

    The client normalised CRLF to LF *per network chunk*. When a CRLF pair
    straddled two reads, the first chunk's "\\r" became "\\n" and the next
    chunk's "\\n" stayed "\\n" — manufacturing a "\\n\\n" frame boundary in the
    middle of a frame. The JSON was cut in half, parsing failed, and the event was
    dropped silently. An 11 KB essay payload spans many reads, so it failed every
    time while the answer sat safely in the database.

    Buffering raw and splitting on the server's actual terminator makes the
    outcome independent of where the network happened to break the stream.
    """
    stream = b"".join(
        _render(ServerSentEvent(data=payload, event=name))
        for name, payload in (
            ("accepted", '{"user_message_id": 1}'),
            ("stage", '{"stage": "retrieving"}'),
            ("message", '{"id": 2, "content": "grounded answer [S1]", "citations": []}'),
            ("done", '{"session_id": "abc"}'),
        )
    ).decode()

    assert split_at < len(stream)

    # Feed the stream in two pieces, split at an arbitrary byte.
    buffer = ""
    collected: list[dict] = []
    for chunk in (stream[:split_at], stream[split_at:]):
        buffer += chunk
        frames, buffer = _take_frames(buffer)
        collected.extend(p for f in frames if (p := _parse(f)) is not None)

    assert len(collected) == 4, f"expected 4 events, got {len(collected)}"
    assert collected[2]["content"] == "grounded answer [S1]"


def test_the_old_per_chunk_normalisation_loses_the_event_name():
    """Demonstrates the concrete harm, so the fix is not mistaken for cosmetics.

    The old client normalised each chunk independently with `/\\r\\n?/g -> "\\n"`.
    When the CRLF *between the event line and the data line* straddled two reads,
    the lone "\\r" ending chunk one became "\\n" and chunk two's leading "\\n"
    stayed — producing "\\n\\n" inside the frame and splitting it in two:

        frame A: "event: artifact"      -> no data line, dropped entirely
        frame B: "data: {...}"          -> parses, but the event name is gone and
                                           defaults to "message"

    So an `artifact` event silently arrives as a `message`: the viewer never opens
    and the payload is rendered as chat text. Which event gets mangled depends on
    where the network split the stream, which is why the symptom looked random.
    """
    stream = _render(ServerSentEvent(data='{"id": 1}', event="artifact")).decode()
    split = stream.index("\r\n") + 1  # between the CR and LF separating the lines

    corrupted = "".join(
        chunk.replace("\r\n", "\n").replace("\r", "\n")
        for chunk in (stream[:split], stream[split:])
    )

    frames, _ = _take_frames(corrupted)
    assert len(frames) >= 2, "the frame should have been split in two"
    assert "event: artifact" in frames[0]
    assert _parse(frames[0]) is None, "the event-name half carries no data"
    # The surviving half parses, but its event name has been lost.
    assert _parse(frames[1]) == {"id": 1}
    assert "event:" not in frames[1]


def test_comment_heartbeats_are_distinguishable_from_events():
    """Pings arrive as comment frames and must not be parsed as data."""
    ping = b": ping - 2026-08-26 03:00:00\r\n\r\n"
    normalised = ping.replace(b"\r\n", b"\n")
    lines = [ln for ln in normalised.split(b"\n") if ln]
    assert all(ln.startswith(b":") for ln in lines)
