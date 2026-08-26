"""`GET /api/config` — what the system is currently running.

The brief asks for the selected model to be visible in the UI. This endpoint is
the single source for that badge: active provider, model, agent runtime, and
which alternatives are actually usable with the current credentials.

Read-only and secret-free by construction. It reports *whether* a key is set,
never any part of its value.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.core.config import get_settings

router = APIRouter(prefix="/api", tags=["config"])


class ProviderInfo(BaseModel):
    name: str
    configured: bool = Field(description="Credentials/URL present, so this provider is selectable.")
    chat_model: str | None = None
    is_local: bool = False


class RetrievalConfig(BaseModel):
    top_k: int
    candidates: int
    min_score: float = Field(description="Below this fused score the assistant abstains.")
    rrf_k: int
    strategy: str = "hybrid(postgres_fts + pgvector) fused with reciprocal rank fusion"


class EssayConfig(BaseModel):
    target_words: int
    min_words: int
    max_words: int


class ConfigResponse(BaseModel):
    active_provider: str
    active_model: str
    is_local: bool = Field(description="True when inference runs on this machine.")
    agent_runtime: Literal["local", "claude_sdk"]
    agent_runtime_requested: str
    fallback_to_local: bool
    embedding: dict
    providers: list[ProviderInfo]
    retrieval: RetrievalConfig
    essay: EssayConfig
    corpus: dict
    warnings: list[str]


@router.get("/config", response_model=ConfigResponse, summary="Active model and runtime")
async def get_config() -> ConfigResponse:
    s = get_settings()

    providers = [
        ProviderInfo(
            name="ollama",
            configured=s.provider_configured("ollama"),
            chat_model=s.ollama_chat_model,
            is_local=True,
        ),
        ProviderInfo(
            name="openai",
            configured=s.provider_configured("openai"),
            chat_model=s.openai_chat_model,
        ),
        ProviderInfo(
            name="anthropic",
            configured=s.provider_configured("anthropic"),
            chat_model=s.anthropic_chat_model,
        ),
    ]

    warnings: list[str] = []
    if mismatch := s.embedding_dim_mismatch:
        warnings.append(mismatch)
    if not s.provider_configured(s.llm_provider):
        warnings.append(
            f"LLM_PROVIDER is '{s.llm_provider}' but it is not configured. "
            "Requests will fail until credentials are supplied."
        )
    if s.agent_runtime == "claude_sdk" and not s.anthropic_api_key:
        warnings.append(
            "AGENT_RUNTIME=claude_sdk requires ANTHROPIC_API_KEY. "
            "Set AGENT_RUNTIME=auto to use the local runtime instead."
        )
    if s.resolved_agent_runtime == "claude_sdk" and s.llm_provider == "ollama":
        warnings.append(
            "The Claude Agent SDK runs against Anthropic, so it cannot execute on "
            "the local Ollama model. Set AGENT_RUNTIME=local for a fully local run."
        )

    return ConfigResponse(
        active_provider=s.llm_provider,
        active_model=s.chat_model,
        is_local=s.llm_provider == "ollama",
        agent_runtime=s.resolved_agent_runtime,
        agent_runtime_requested=s.agent_runtime,
        fallback_to_local=s.llm_fallback_to_local,
        embedding={
            "provider": s.embedding_provider,
            "model": s.embed_model,
            "dimension": s.embedding_dim,
        },
        providers=providers,
        retrieval=RetrievalConfig(
            top_k=s.retrieval_top_k,
            candidates=s.retrieval_candidates,
            min_score=s.retrieval_min_score,
            rrf_k=s.rrf_k,
        ),
        essay=EssayConfig(
            target_words=s.essay_target_words,
            min_words=s.essay_min_words,
            max_words=s.essay_max_words,
        ),
        corpus={
            "repo": s.transcript_repo,
            "ref": s.transcript_ref,
            "include_newsletters": s.ingest_include_newsletters,
        },
        warnings=warnings,
    )
