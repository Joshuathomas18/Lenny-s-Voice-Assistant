"""Provider selection and fallback.

Fallback policy, stated plainly because the brief asks for it to be documented:

* `LLM_PROVIDER` picks the primary.
* If `LLM_FALLBACK_TO_LOCAL=true` (default) and the primary is a *cloud*
  provider, Ollama is appended as a backup. A cloud outage, rate limit or
  timeout then degrades to local inference instead of failing the request.
* Fallback is never silent. The response and the persisted message record the
  provider that actually served it, and the UI shows that badge.
* We do **not** fall back in the other direction. If the operator asked for
  local-only, a missing local model is a configuration error to fix, not
  something to paper over by spending money in the cloud.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import ConfigurationError, ProviderTimeout, ProviderUnavailable
from app.core.logging import get_logger
from app.llm.anthropic import AnthropicChat
from app.llm.base import ChatProvider, ChatResult, EmbeddingProvider, Message, ToolSpec
from app.llm.ollama import OllamaChat, OllamaEmbeddings
from app.llm.openai import OpenAIChat, OpenAIEmbeddings

log = get_logger("llm.factory")

CLOUD_PROVIDERS = {"openai", "anthropic"}


def build_chat_provider(name: str, settings: Settings) -> ChatProvider:
    if name == "ollama":
        return OllamaChat(settings)
    if name == "openai":
        return OpenAIChat(settings)
    if name == "anthropic":
        return AnthropicChat(settings)
    raise ConfigurationError(
        f"Unknown LLM_PROVIDER '{name}'.",
        hint="Valid values: ollama, openai, anthropic.",
    )


def build_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    settings = settings or get_settings()
    if settings.embedding_provider == "ollama":
        return OllamaEmbeddings(settings)
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddings(settings)
    raise ConfigurationError(
        f"Unknown EMBEDDING_PROVIDER '{settings.embedding_provider}'.",
        hint="Valid values: ollama, openai.",
    )


class FallbackChat(ChatProvider):
    """Tries providers in order; only availability errors advance the chain.

    A bad request or an unknown model is *not* retried elsewhere — that would
    hide a real configuration bug behind a working fallback.
    """

    def __init__(self, chain: list[ChatProvider]):
        if not chain:
            raise ConfigurationError("No chat providers configured.")
        self.chain = chain
        self.primary = chain[0]
        self.name = self.primary.name
        self.model = self.primary.model
        self.last_used: ChatProvider = self.primary

    @property
    def supports_tools(self) -> bool:
        return self.primary.supports_tools

    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> ChatResult:
        errors: list[str] = []
        for i, provider in enumerate(self.chain):
            try:
                result = await provider.chat(
                    messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
                self.last_used = provider
                if i > 0:
                    log.warning(
                        "llm.fallback_served",
                        primary=self.primary.name,
                        served_by=provider.name,
                        errors=errors,
                    )
                return result
            except (ProviderUnavailable, ProviderTimeout) as exc:
                errors.append(f"{provider.name}: {exc}")
                if i == len(self.chain) - 1:
                    raise
                log.warning(
                    "llm.fallback_advancing",
                    failed=provider.name,
                    next=self.chain[i + 1].name,
                    error=str(exc),
                )
        raise ProviderUnavailable("All configured providers failed.", detail={"errors": errors})

    async def chat_stream(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Streaming falls back only *before* the first token.

        Once bytes have reached the client we cannot rewind, so a mid-stream
        failure surfaces as an error event rather than a silent provider switch.
        """
        errors: list[str] = []
        for i, provider in enumerate(self.chain):
            started = False
            try:
                async for piece in provider.chat_stream(
                    messages, temperature=temperature, max_tokens=max_tokens
                ):
                    started = True
                    self.last_used = provider
                    yield piece
                return
            except (ProviderUnavailable, ProviderTimeout) as exc:
                if started or i == len(self.chain) - 1:
                    raise
                errors.append(f"{provider.name}: {exc}")
                log.warning(
                    "llm.stream_fallback_advancing",
                    failed=provider.name,
                    next=self.chain[i + 1].name,
                    error=str(exc),
                )

    async def health(self) -> dict[str, Any]:
        return await self.primary.health()

    async def health_all(self) -> dict[str, Any]:
        return {p.name: await p.health() for p in self.chain}


def get_chat_provider(settings: Settings | None = None) -> FallbackChat:
    settings = settings or get_settings()
    chain: list[ChatProvider] = [build_chat_provider(settings.llm_provider, settings)]

    if (
        settings.llm_fallback_to_local
        and settings.llm_provider in CLOUD_PROVIDERS
        and settings.provider_configured("ollama")
    ):
        chain.append(OllamaChat(settings))

    return FallbackChat(chain)
