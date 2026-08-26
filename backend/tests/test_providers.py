"""Provider selection, fallback and configuration guards.

The fallback policy is asymmetric on purpose: a cloud outage degrades to local,
but a local misconfiguration never silently escalates to paid cloud inference.
Both directions are pinned here, because "it quietly started spending money" is a
worse failure than an error message.
"""

from __future__ import annotations

import pytest

from app.core.config import KNOWN_EMBEDDING_DIMS, Settings
from app.core.errors import ConfigurationError, ProviderTimeout, ProviderUnavailable
from app.llm.factory import (
    CLOUD_PROVIDERS,
    FallbackChat,
    build_chat_provider,
    get_chat_provider,
)
from tests.conftest import FakeChatProvider

# ── Selection ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("name", "expected"), [("ollama", "ollama"), ("openai", "openai"), ("anthropic", "anthropic")])
def test_each_provider_can_be_built(name, expected):
    provider = build_chat_provider(name, Settings())
    assert provider.name == expected


def test_unknown_provider_is_a_configuration_error():
    with pytest.raises(ConfigurationError):
        build_chat_provider("gpt-5-imaginary", Settings())


def test_local_primary_has_no_fallback_chain():
    """Local-only must stay local-only: no accidental cloud spend."""
    chain = get_chat_provider(Settings(llm_provider="ollama", llm_fallback_to_local=True))
    assert [p.name for p in chain.chain] == ["ollama"]


def test_cloud_primary_falls_back_to_local():
    chain = get_chat_provider(
        Settings(llm_provider="openai", openai_api_key="sk-test", llm_fallback_to_local=True)
    )
    assert [p.name for p in chain.chain] == ["openai", "ollama"]


def test_fallback_can_be_disabled():
    chain = get_chat_provider(
        Settings(llm_provider="anthropic", anthropic_api_key="k", llm_fallback_to_local=False)
    )
    assert [p.name for p in chain.chain] == ["anthropic"]


def test_cloud_provider_set_is_what_we_expect():
    assert {"openai", "anthropic"} == CLOUD_PROVIDERS


# ── Fallback behaviour ────────────────────────────────────────────────────────


async def test_availability_error_advances_the_chain():
    primary = FakeChatProvider(fail_with=ProviderUnavailable("cloud is down"))
    backup = FakeChatProvider(["served locally"])
    chain = FallbackChat([primary, backup])

    result = await chain.chat([])
    assert result.text == "served locally"
    assert chain.last_used is backup, "the response must record who actually served it"


async def test_timeout_also_advances_the_chain():
    primary = FakeChatProvider(fail_with=ProviderTimeout("too slow"))
    backup = FakeChatProvider(["local answer"])
    result = await FallbackChat([primary, backup]).chat([])
    assert result.text == "local answer"


async def test_a_bad_request_does_not_advance_the_chain():
    """Retrying a permanent error elsewhere would hide a real config bug."""
    primary = FakeChatProvider(fail_with=ValueError("malformed request"))
    backup = FakeChatProvider(["should never run"])
    chain = FallbackChat([primary, backup])

    with pytest.raises(ValueError):
        await chain.chat([])
    assert backup.call_count == 0


async def test_the_last_error_propagates_when_everything_fails():
    chain = FallbackChat(
        [
            FakeChatProvider(fail_with=ProviderUnavailable("primary down")),
            FakeChatProvider(fail_with=ProviderUnavailable("backup down")),
        ]
    )
    with pytest.raises(ProviderUnavailable):
        await chain.chat([])


def test_an_empty_chain_is_rejected():
    with pytest.raises(ConfigurationError):
        FallbackChat([])


# ── Runtime resolution ────────────────────────────────────────────────────────


def test_auto_runtime_stays_local_without_an_anthropic_key():
    """The SDK cannot reach Ollama, so `auto` must not pick it when unusable."""
    assert Settings(agent_runtime="auto", anthropic_api_key="").resolved_agent_runtime == "local"


def test_auto_runtime_prefers_the_sdk_when_a_key_exists():
    assert Settings(agent_runtime="auto", anthropic_api_key="sk-ant").resolved_agent_runtime == "claude_sdk"


def test_explicit_runtime_choices_are_honoured():
    assert Settings(agent_runtime="local", anthropic_api_key="sk-ant").resolved_agent_runtime == "local"
    assert Settings(agent_runtime="claude_sdk").resolved_agent_runtime == "claude_sdk"


def test_claude_runtime_without_a_key_raises_actionably():
    from app.agent.runtime import ClaudeAgentRuntime

    with pytest.raises(ConfigurationError) as exc:
        ClaudeAgentRuntime(Settings(agent_runtime="claude_sdk", anthropic_api_key=""))
    assert "ANTHROPIC_API_KEY" in str(exc.value)


def test_build_runtime_degrades_to_local_when_the_sdk_is_unusable():
    from app.agent.runtime import build_runtime

    runtime = build_runtime(Settings(agent_runtime="claude_sdk", anthropic_api_key=""))
    assert runtime.name == "local", "a misconfigured SDK must degrade, not break the demo"


# ── Configuration guards ──────────────────────────────────────────────────────


def test_embedding_dimension_mismatch_is_detected():
    bad = Settings(embedding_provider="ollama", ollama_embed_model="nomic-embed-text", embedding_dim=1536)
    assert bad.embedding_dim_mismatch is not None
    assert "768" in bad.embedding_dim_mismatch


def test_matching_embedding_dimension_produces_no_warning():
    good = Settings(embedding_provider="ollama", ollama_embed_model="nomic-embed-text", embedding_dim=768)
    assert good.embedding_dim_mismatch is None


def test_known_embedding_dimensions_are_registered():
    assert KNOWN_EMBEDDING_DIMS["nomic-embed-text"] == 768
    assert KNOWN_EMBEDDING_DIMS["text-embedding-3-small"] == 1536


def test_provider_configured_reflects_credentials():
    assert Settings(openai_api_key="").provider_configured("openai") is False
    assert Settings(openai_api_key="sk-x").provider_configured("openai") is True
    assert Settings().provider_configured("ollama") is True  # local needs no key


def test_sqlalchemy_style_dsn_is_normalised_for_asyncpg():
    settings = Settings(database_url="postgresql+psycopg://u:p@h:5432/db")
    assert settings.asyncpg_dsn == "postgresql://u:p@h:5432/db"


def test_cors_origins_parse_into_a_list():
    assert Settings(cors_origins="http://a.test, http://b.test").cors_origin_list == [
        "http://a.test",
        "http://b.test",
    ]
