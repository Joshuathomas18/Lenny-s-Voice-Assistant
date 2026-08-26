"""Anthropic Messages API provider.

Two shape differences from OpenAI that this module absorbs so callers never see
them: the system prompt is a top-level field rather than a message, and content
is a list of typed blocks rather than a string.

Note this is the *Messages API*, which is separate from the Claude Agent SDK
used in `app/agent/runtime_claude.py`. This class is the plain chat provider;
that one is the agentic runtime.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from app.core.config import Settings
from app.core.errors import ProviderError, ProviderUnavailable
from app.llm import http as llm_http
from app.llm.base import ChatProvider, ChatResult, Message, ToolCall, ToolSpec

ANTHROPIC_VERSION = "2023-06-01"


def _headers(settings: Settings) -> dict[str, str]:
    if not settings.anthropic_api_key:
        raise ProviderUnavailable(
            "ANTHROPIC_API_KEY is not set.",
            hint="Add the key to .env, or set LLM_PROVIDER=ollama to run locally.",
        )
    return {
        "x-api-key": settings.anthropic_api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "Content-Type": "application/json",
    }


def _split_system(messages: list[Message]) -> tuple[str, list[Message]]:
    """Anthropic takes `system` separately; collapse any system turns into it."""
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    rest = [m for m in messages if m.role != "system"]
    return system, rest


def _to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.tool_call_id or "call_0",
                            "content": m.content,
                        }
                    ],
                }
            )
            continue

        if m.tool_calls:
            blocks: list[dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                )
            out.append({"role": "assistant", "content": blocks})
            continue

        out.append({"role": m.role, "content": m.content})
    return out


class AnthropicChat(ChatProvider):
    name = "anthropic"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = settings.anthropic_chat_model
        self.base_url = "https://api.anthropic.com/v1"

    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult:
        system, rest = _split_system(messages)
        if json_mode:
            # Anthropic has no response_format flag; instruct instead.
            system = (system + "\n\nRespond with a single valid JSON object and nothing else.").strip()

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _to_anthropic_messages(rest),
            "max_tokens": max_tokens or self.settings.llm_max_output_tokens,
            "temperature": temperature,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]

        data = await llm_http.post_json(
            f"{self.base_url}/messages",
            payload,
            headers=_headers(self.settings),
            provider=self.name,
            timeout=self.settings.llm_timeout_seconds,
            max_retries=self.settings.llm_max_retries,
        )

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text") or "")
            elif block.get("type") == "tool_use":
                calls.append(
                    ToolCall(
                        id=block.get("id") or "call_0",
                        name=block.get("name", ""),
                        arguments=block.get("input") or {},
                    )
                )

        usage = data.get("usage") or {}
        return ChatResult(
            text="".join(text_parts).strip(),
            provider=self.name,
            model=data.get("model", self.model),
            tool_calls=calls,
            prompt_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            finish_reason=data.get("stop_reason"),
        )

    async def chat_stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        system, rest = _split_system(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _to_anthropic_messages(rest),
            "max_tokens": max_tokens or self.settings.llm_max_output_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if system:
            payload["system"] = system

        client = llm_http.get_client(self.settings.llm_timeout_seconds)
        async with client.stream(
            "POST",
            f"{self.base_url}/messages",
            json=payload,
            headers=_headers(self.settings),
            timeout=self.settings.llm_timeout_seconds,
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", "replace")[:300]
                raise ProviderError(
                    f"Anthropic returned HTTP {resp.status_code} while streaming.",
                    detail={"body_preview": body},
                )
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                if event.get("type") == "content_block_delta":
                    piece = (event.get("delta") or {}).get("text") or ""
                    if piece:
                        yield piece
                elif event.get("type") == "message_stop":
                    break

    async def health(self) -> dict[str, Any]:
        if not self.settings.anthropic_api_key:
            return {"status": "down", "error": "ANTHROPIC_API_KEY not set", "model": self.model}
        try:
            client = llm_http.get_client(10.0)
            resp = await client.get(
                f"{self.base_url}/models", headers=_headers(self.settings), timeout=5.0
            )
            return {
                "status": "up" if resp.status_code < 400 else "down",
                "model": self.model,
                **({} if resp.status_code < 400 else {"error": f"HTTP {resp.status_code}"}),
            }
        except Exception as exc:
            return {"status": "down", "model": self.model, "error": str(exc)}
