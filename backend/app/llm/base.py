"""Provider-agnostic model interface.

The rest of the app only ever sees `ChatProvider` / `EmbeddingProvider`. Swapping
Ollama for Claude is a config change, not a code change, because nothing above
this module knows which one is live.

Deliberately no vendor SDKs: one `httpx` client means timeout, retry, error
mapping and logging are implemented once and behave identically everywhere. It
also makes providers trivial to fake in tests.
"""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(slots=True)
class Message:
    role: Role
    content: str
    # Populated on assistant turns that requested tools, and on tool results.
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ToolSpec:
    """JSON-schema tool definition, translated per provider."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(slots=True)
class ChatResult:
    text: str
    provider: str
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


class ChatProvider(abc.ABC):
    """A model that can answer, optionally with tools."""

    name: str
    model: str

    @abc.abstractmethod
    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult: ...

    @abc.abstractmethod
    def chat_stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]: ...

    @abc.abstractmethod
    async def health(self) -> dict[str, Any]:
        """Never raises. `{"status": "up"|"down"|"degraded", ...}`."""

    @property
    def supports_tools(self) -> bool:
        return True


class EmbeddingProvider(abc.ABC):
    name: str
    model: str
    dimension: int

    @abc.abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_one(self, text: str) -> list[float]:
        out = await self.embed([text])
        return out[0]

    @abc.abstractmethod
    async def health(self) -> dict[str, Any]: ...
