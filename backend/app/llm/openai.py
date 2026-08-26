"""OpenAI-compatible provider.

Written against the `/v1` wire format rather than the vendor SDK, so the same
class also drives Azure OpenAI, Together, Groq, vLLM or LM Studio by changing
`OPENAI_BASE_URL`. That is a lot of optionality for one small file.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from app.core.config import Settings
from app.core.errors import ProviderError, ProviderUnavailable
from app.llm import http as llm_http
from app.llm.base import (
    ChatProvider,
    ChatResult,
    EmbeddingProvider,
    Message,
    ToolCall,
    ToolSpec,
)


def _headers(settings: Settings) -> dict[str, str]:
    if not settings.openai_api_key:
        raise ProviderUnavailable(
            "OPENAI_API_KEY is not set.",
            hint="Add the key to .env, or set LLM_PROVIDER=ollama to run locally.",
        )
    return {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }


def _to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            out.append(
                {"role": "tool", "content": m.content, "tool_call_id": m.tool_call_id or "call_0"}
            )
            continue
        entry: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in m.tool_calls
            ]
        out.append(entry)
    return out


class OpenAIChat(ChatProvider):
    name = "openai"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = settings.openai_chat_model
        self.base_url = settings.openai_base_url.rstrip("/")

    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _to_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens or self.settings.llm_max_output_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        data = await llm_http.post_json(
            f"{self.base_url}/chat/completions",
            payload,
            headers=_headers(self.settings),
            provider=self.name,
            timeout=self.settings.llm_timeout_seconds,
            max_retries=self.settings.llm_max_retries,
        )
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("OpenAI returned no choices.", detail={"model": self.model})

        msg = choices[0].get("message") or {}
        calls: list[ToolCall] = []
        for i, raw in enumerate(msg.get("tool_calls") or []):
            fn = raw.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {"_raw": fn.get("arguments")}
            calls.append(
                ToolCall(id=raw.get("id") or f"call_{i}", name=fn.get("name", ""), arguments=args)
            )

        usage = data.get("usage") or {}
        return ChatResult(
            text=(msg.get("content") or "").strip(),
            provider=self.name,
            model=data.get("model", self.model),
            tool_calls=calls,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=choices[0].get("finish_reason"),
        )

    async def chat_stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": _to_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens or self.settings.llm_max_output_tokens,
            "stream": True,
        }
        client = llm_http.get_client(self.settings.llm_timeout_seconds)
        async with client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=_headers(self.settings),
            timeout=self.settings.llm_timeout_seconds,
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", "replace")[:300]
                raise ProviderError(
                    f"OpenAI returned HTTP {resp.status_code} while streaming.",
                    detail={"body_preview": body},
                )
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data in ("", "[DONE]"):
                    if data == "[DONE]":
                        break
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                for choice in chunk.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content") or ""
                    if piece:
                        yield piece

    async def health(self) -> dict[str, Any]:
        if not self.settings.openai_api_key:
            return {"status": "down", "error": "OPENAI_API_KEY not set", "model": self.model}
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


class OpenAIEmbeddings(EmbeddingProvider):
    name = "openai"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = settings.openai_embed_model
        self.dimension = settings.embedding_dim
        self.base_url = settings.openai_base_url.rstrip("/")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        data = await llm_http.post_json(
            f"{self.base_url}/embeddings",
            {"model": self.model, "input": texts},
            headers=_headers(self.settings),
            provider=self.name,
            timeout=self.settings.llm_timeout_seconds,
            max_retries=self.settings.llm_max_retries,
        )
        rows = sorted(data.get("data") or [], key=lambda r: r.get("index", 0))
        if len(rows) != len(texts):
            raise ProviderError(
                "OpenAI returned a different number of embeddings than inputs.",
                detail={"expected": len(texts), "received": len(rows)},
            )
        return [[float(x) for x in r["embedding"]] for r in rows]

    async def health(self) -> dict[str, Any]:
        if not self.settings.openai_api_key:
            return {"status": "down", "error": "OPENAI_API_KEY not set", "model": self.model}
        try:
            vec = await self.embed_one("health check")
            ok = len(vec) == self.dimension
            return {
                "status": "up" if ok else "degraded",
                "model": self.model,
                "dimension_returned": len(vec),
                "dimension_expected": self.dimension,
            }
        except Exception as exc:
            return {"status": "down", "model": self.model, "error": str(exc)}
