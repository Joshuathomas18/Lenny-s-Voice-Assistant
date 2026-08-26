"""Single source of truth for configuration.

Every knob is an environment variable with a working default, so the evaluator
switches models by editing `.env` and restarting — never by editing code.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["ollama", "openai", "anthropic"]
EmbeddingProvider = Literal["ollama", "openai"]
AgentRuntimeName = Literal["auto", "local", "claude_sdk"]

# Embedding dimensions we know about. Used to fail fast on a mismatch between
# EMBEDDING_DIM and the model actually configured, which would otherwise show up
# much later as an opaque pgvector insert error.
KNOWN_EMBEDDING_DIMS: dict[str, int] = {
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "all-minilm": 384,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── App ──────────────────────────────────────────────────────────────────
    app_env: Literal["local", "test", "production"] = "local"
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    # ── Database ─────────────────────────────────────────────────────────────
    database_url: str = "postgresql://lenny:lenny@localhost:5432/lenny"
    db_pool_min: int = 1
    db_pool_max: int = 10

    # ── Providers ────────────────────────────────────────────────────────────
    llm_provider: Provider = "ollama"
    agent_runtime: AgentRuntimeName = "auto"
    # Cloud primary degrades to local Ollama on outage/timeout. Never the reverse.
    llm_fallback_to_local: bool = True

    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "llama3.2:3b"
    ollama_embed_model: str = "nomic-embed-text"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    anthropic_api_key: str = ""
    anthropic_chat_model: str = "claude-sonnet-4-20250514"

    # ── Embeddings ───────────────────────────────────────────────────────────
    embedding_provider: EmbeddingProvider = "ollama"
    embedding_dim: int = 768

    # ── Retrieval ────────────────────────────────────────────────────────────
    # 5 rather than 8: on CPU inference, prompt processing dominates latency, and
    # measured on this corpus ranks 6-8 rarely changed an answer while adding
    # ~40% to the prompt. Raise it if you run on a GPU or a cloud provider.
    retrieval_top_k: int = 5
    retrieval_candidates: int = 40
    # Absolute cosine-similarity floor for grounding. The RRF score cannot serve
    # this purpose: vector search always returns nearest neighbours, so its best
    # hit always scores 1/(RRF_K+1) regardless of relevance. Calibrated against
    # scripts/eval_retrieval.py.
    retrieval_min_similarity: float = 0.54
    retrieval_min_score: float = 0.015
    rrf_k: int = 60
    chunk_target_tokens: int = 550
    chunk_overlap_tokens: int = 80

    # ── Reliability ──────────────────────────────────────────────────────────
    llm_timeout_seconds: float = 120.0
    llm_max_retries: int = 2
    llm_max_output_tokens: int = 4096

    # ── Essay skill ──────────────────────────────────────────────────────────
    essay_target_words: int = 1250
    essay_min_words: int = 1100
    essay_max_words: int = 1400

    # ── Corpus ───────────────────────────────────────────────────────────────
    transcript_repo: str = "LennysNewsletter/lennys-newsletterpodcastdata"
    transcript_ref: str = "main"
    data_dir: str = "./data"
    ingest_include_newsletters: bool = True
    ingest_limit: int = 0

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    # ── Derived helpers ──────────────────────────────────────────────────────

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def asyncpg_dsn(self) -> str:
        """asyncpg rejects the SQLAlchemy-style `postgresql+driver://` prefix."""
        dsn = self.database_url
        if "+" in dsn.split("://", 1)[0]:
            scheme, rest = dsn.split("://", 1)
            dsn = f"{scheme.split('+', 1)[0]}://{rest}"
        return dsn

    @property
    def chat_model(self) -> str:
        return {
            "ollama": self.ollama_chat_model,
            "openai": self.openai_chat_model,
            "anthropic": self.anthropic_chat_model,
        }[self.llm_provider]

    @property
    def embed_model(self) -> str:
        return {
            "ollama": self.ollama_embed_model,
            "openai": self.openai_embed_model,
        }[self.embedding_provider]

    @property
    def expected_embedding_dim(self) -> int | None:
        """Dimension implied by the configured embedding model, if we know it."""
        return KNOWN_EMBEDDING_DIMS.get(self.embed_model)

    @property
    def embedding_dim_mismatch(self) -> str | None:
        """Human-readable warning when EMBEDDING_DIM contradicts the model."""
        expected = self.expected_embedding_dim
        if expected is not None and expected != self.embedding_dim:
            return (
                f"EMBEDDING_DIM={self.embedding_dim} but embedding model "
                f"'{self.embed_model}' produces {expected} dimensions. "
                f"Set EMBEDDING_DIM={expected} and re-index."
            )
        return None

    def provider_configured(self, provider: str) -> bool:
        """Can this provider actually be called with the current config?"""
        if provider == "ollama":
            return bool(self.ollama_base_url)
        if provider == "openai":
            return bool(self.openai_api_key)
        if provider == "anthropic":
            return bool(self.anthropic_api_key)
        return False

    @property
    def resolved_agent_runtime(self) -> Literal["local", "claude_sdk"]:
        """`auto` prefers the Claude Agent SDK, but only when it can work.

        The SDK talks to Anthropic through the Claude Code CLI; it cannot be
        pointed at Ollama. So `auto` falls back to the local tool loop whenever
        there is no Anthropic key.
        """
        if self.agent_runtime == "claude_sdk":
            return "claude_sdk"
        if self.agent_runtime == "local":
            return "local"
        return "claude_sdk" if self.anthropic_api_key else "local"


@lru_cache
def get_settings() -> Settings:
    return Settings()
