"""Ollama provider — the mandated local demo path.

Runs chat and embeddings with no API key and no cloud spend. Two details worth
knowing:

* Embeddings: newer Ollama exposes `/api/embed` (batch). Older builds only have
  `/api/embeddings` (one string per call). We try batch, then fall back, so the
  evaluator's installed version does not matter.
* Tool calling depends on the *model*, not the server. llama3.1 supports it;
  many small models do not. `supports_tools` is advisory and the local agent
  runtime degrades to a prompt-driven loop when tools are unavailable.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from app.core.config import Settings
from app.core.errors import ProviderError, ProviderUnavailable
from app.core.logging import get_logger
from app.llm import http as llm_http
from app.llm.base import (
    ChatProvider,
    ChatResult,
    EmbeddingProvider,
    Message,
    ToolCall,
    ToolSpec,
)

log = get_logger("llm.ollama")

# Model families known to handle native tool calls in Ollama.
_TOOL_CAPABLE_HINTS = ("llama3.1", "llama3.2", "llama3.3", "qwen2.5", "qwen3", "mistral-nemo", "firefunction")


def _to_ollama_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            # Ollama represents tool results as a `tool` role message.
            out.append({"role": "tool", "content": m.content})
            continue
        entry: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            entry["tool_calls"] = [
                {"function": {"name": tc.name, "arguments": tc.arguments}} for tc in m.tool_calls
            ]
        out.append(entry)
    return out


def _parse_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for i, raw in enumerate(message.get("tool_calls") or []):
        fn = raw.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"_raw": args}
        calls.append(
            ToolCall(id=raw.get("id") or f"call_{i}", name=fn.get("name", ""), arguments=args or {})
        )
    return calls


class OllamaChat(ChatProvider):
    name = "ollama"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = settings.ollama_chat_model
        self.base_url = settings.ollama_base_url.rstrip("/")

    @property
    def supports_tools(self) -> bool:
        return any(h in self.model.lower() for h in _TOOL_CAPABLE_HINTS)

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
            "messages": _to_ollama_messages(messages),
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens or self.settings.llm_max_output_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        if tools and self.supports_tools:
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
            f"{self.base_url}/api/chat",
            payload,
            provider=self.name,
            timeout=self.settings.llm_timeout_seconds,
            max_retries=self.settings.llm_max_retries,
        )
        msg = data.get("message") or {}
        return ChatResult(
            text=(msg.get("content") or "").strip(),
            provider=self.name,
            model=data.get("model", self.model),
            tool_calls=_parse_tool_calls(msg),
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
            finish_reason=data.get("done_reason"),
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
            "messages": _to_ollama_messages(messages),
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens or self.settings.llm_max_output_tokens,
            },
        }
        client = llm_http.get_client(self.settings.llm_timeout_seconds)
        try:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.settings.llm_timeout_seconds,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")[:300]
                    raise ProviderError(
                        f"Ollama returned HTTP {resp.status_code} while streaming.",
                        detail={"body_preview": body},
                    )
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except ValueError:
                        continue
                    piece = (chunk.get("message") or {}).get("content") or ""
                    if piece:
                        yield piece
                    if chunk.get("done"):
                        break
        except (ProviderError, ProviderUnavailable):
            raise
        except Exception as exc:
            raise ProviderUnavailable(
                f"Streaming from Ollama failed: {exc}",
                hint="Is `ollama serve` running and OLLAMA_BASE_URL correct?",
            ) from exc

    async def health(self) -> dict[str, Any]:
        """Reports whether the server is up *and* the configured model is pulled."""
        client = llm_http.get_client(10.0)
        try:
            resp = await client.get(f"{self.base_url}/api/tags", timeout=5.0)
            if resp.status_code >= 400:
                return {
                    "status": "down",
                    "error": f"HTTP {resp.status_code} from /api/tags",
                    "base_url": self.base_url,
                }
            installed = [m.get("name", "") for m in resp.json().get("models", [])]
            # Ollama reports "llama3.1:8b"; tolerate a bare "llama3.1" in config.
            present = any(
                n == self.model or n.split(":")[0] == self.model.split(":")[0] for n in installed
            )
            return {
                "status": "up" if present else "degraded",
                "base_url": self.base_url,
                "model": self.model,
                "model_pulled": present,
                "models_installed": installed[:20],
                **(
                    {"hint": f"Model not pulled. Run: ollama pull {self.model}"}
                    if not present
                    else {}
                ),
            }
        except Exception as exc:
            return {
                "status": "down",
                "error": str(exc),
                "base_url": self.base_url,
                "hint": "Start Ollama with `ollama serve`.",
            }


class OllamaEmbeddings(EmbeddingProvider):
    name = "ollama"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = settings.ollama_embed_model
        self.dimension = settings.embedding_dim
        self.base_url = settings.ollama_base_url.rstrip("/")
        self._use_legacy = False

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self._use_legacy:
            try:
                data = await llm_http.post_json(
                    f"{self.base_url}/api/embed",
                    {"model": self.model, "input": texts},
                    provider=self.name,
                    timeout=self.settings.llm_timeout_seconds,
                    max_retries=self.settings.llm_max_retries,
                )
                vectors = data.get("embeddings")
                if vectors:
                    return [[float(x) for x in v] for v in vectors]
            except ProviderError as exc:
                # 404 => this Ollama build predates /api/embed.
                log.info("llm.embed_fallback_legacy", error=str(exc))
                self._use_legacy = True

        out: list[list[float]] = []
        for text in texts:
            data = await llm_http.post_json(
                f"{self.base_url}/api/embeddings",
                {"model": self.model, "prompt": text},
                provider=self.name,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=self.settings.llm_max_retries,
            )
            vec = data.get("embedding")
            if not vec:
                raise ProviderError(
                    "Ollama returned an empty embedding.",
                    detail={"model": self.model},
                )
            out.append([float(x) for x in vec])
        return out

    async def health(self) -> dict[str, Any]:
        try:
            vec = await self.embed_one("health check")
            ok = len(vec) == self.dimension
            return {
                "status": "up" if ok else "degraded",
                "model": self.model,
                "dimension_returned": len(vec),
                "dimension_expected": self.dimension,
                **(
                    {}
                    if ok
                    else {"hint": f"Set EMBEDDING_DIM={len(vec)} in .env and re-index."}
                ),
            }
        except Exception as exc:
            return {"status": "down", "model": self.model, "error": str(exc)}
