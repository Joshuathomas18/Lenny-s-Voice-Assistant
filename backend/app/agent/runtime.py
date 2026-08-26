"""Agent runtimes.

Two implementations of one interface, because the brief asks for the Anthropic
Claude Agent SDK *and* asks for the demo to run on Ollama, and no single runtime
can do both: `claude-agent-sdk` drives Anthropic's Claude Code CLI and cannot be
pointed at a local model.

* `LocalAgentRuntime`  — router + skills, the mandated local demo path.
* `ClaudeAgentRuntime` — the real SDK, used when an Anthropic key is present.

Both share the same router, the same skills, the same abstention gate and the
same citation contract. Only the orchestration differs, so behaviour stays
comparable and the tests cover both through this interface.

### Why the local runtime is deterministic rather than a free tool loop

A free-form loop lets the model decide when to search and when to stop. With a
3B local model that produces a recognisable failure: it skips retrieval and
answers from parametric memory, which is precisely the ungrounded behaviour this
product exists to prevent. Routing to a skill that *always* retrieves before
generating trades some flexibility for a guarantee, and on this corpus the
flexibility was not buying anything. The Claude runtime keeps the tool loop,
because a frontier model handles it well.
"""

from __future__ import annotations

import time
from typing import Any, Protocol

from app.agent import skills
from app.agent.progress import NullProgress, ProgressReporter
from app.agent.skills import Intent, SkillResult
from app.core.config import Settings, get_settings
from app.core.errors import ConfigurationError, ProviderUnavailable
from app.core.logging import get_logger
from app.llm.base import Message
from app.llm.factory import FallbackChat, get_chat_provider

log = get_logger("agent.runtime")


class AgentRuntime(Protocol):
    name: str

    async def run(
        self,
        text: str,
        *,
        history: list[Message] | None = None,
        forced_intent: Intent | None = None,
        progress: ProgressReporter | None = None,
    ) -> SkillResult: ...


class LocalAgentRuntime:
    """Router + skills over any OpenAI-compatible or Ollama provider."""

    name = "local"

    def __init__(self, provider: FallbackChat | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.provider = provider or get_chat_provider(self.settings)

    async def run(
        self,
        text: str,
        *,
        history: list[Message] | None = None,
        forced_intent: Intent | None = None,
        progress: ProgressReporter | None = None,
    ) -> SkillResult:
        started = time.perf_counter()
        progress = progress or NullProgress()
        intent: Intent
        decided_by = "forced"
        if forced_intent:
            intent = forced_intent
        else:
            progress.emit("routing")
            intent, decided_by = await skills.route(text, self.provider, settings=self.settings)

        log.info("agent.routed", intent=intent, decided_by=decided_by, runtime=self.name)

        if intent == "essay":
            result = await skills.ship30_essay(
                text, self.provider, settings=self.settings, progress=progress
            )
        elif intent == "artifact":
            result = await skills.artifact_builder(
                text, self.provider, history=history, settings=self.settings, progress=progress
            )
        elif intent == "meta":
            result = await skills.meta_answer(text, self.provider, settings=self.settings)
        else:
            result = await skills.grounded_qa(
                text, self.provider, history=history, settings=self.settings, progress=progress
            )

        # The provider that actually served the call, which may not be the primary
        # if a cloud outage triggered the local fallback.
        served_by = getattr(self.provider, "last_used", None)
        if served_by is not None and not result.provider:
            result.provider = served_by.name
            result.model = served_by.model

        log.info(
            "agent.completed",
            intent=intent,
            skill=result.skill,
            grounded=result.grounded,
            citations=len(result.citations),
            has_artifact=result.artifact is not None,
            provider=result.provider,
            model=result.model,
            total_ms=int((time.perf_counter() - started) * 1000),
        )
        return result


class ClaudeAgentRuntime:
    """Anthropic Claude Agent SDK runtime.

    Our skills are exposed to the SDK as in-process tools, so the agent chooses
    when to search, when to write an essay and when to build an artifact, while
    the grounding and abstention logic stays in one place.

    The import is guarded and the constructor validates configuration, because
    the SDK additionally needs the Claude Code CLI installed at runtime. A
    missing CLI must surface as an actionable error, not an ImportError during a
    request.
    """

    name = "claude_sdk"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        if not self.settings.anthropic_api_key:
            raise ConfigurationError(
                "AGENT_RUNTIME=claude_sdk requires ANTHROPIC_API_KEY.",
                hint="Set the key, or use AGENT_RUNTIME=local to run on Ollama.",
            )
        try:
            import claude_agent_sdk  # noqa: F401
        except ImportError as exc:
            raise ConfigurationError(
                "claude-agent-sdk is not installed.",
                hint="pip install claude-agent-sdk, or set AGENT_RUNTIME=local.",
            ) from exc

        # Skills run against the Anthropic Messages API provider so that tool
        # bodies and the agent loop use the same model family.
        from app.llm.anthropic import AnthropicChat

        self._skill_provider = AnthropicChat(self.settings)

    async def run(
        self,
        text: str,
        *,
        history: list[Message] | None = None,
        forced_intent: Intent | None = None,
        progress: ProgressReporter | None = None,
    ) -> SkillResult:
        from claude_agent_sdk import (  # type: ignore
            ClaudeAgentOptions,
            ClaudeSDKClient,  # type: ignore
            tool,
        )

        settings = self.settings
        provider = self._skill_provider
        captured: dict[str, Any] = {}

        @tool(
            "search_transcripts",
            "Search Lenny's Podcast transcripts and answer a product or growth "
            "question strictly from what they contain. Use this for any factual "
            "question about product, growth, design, AI or company building.",
            {"question": str},
        )
        async def _search(args: dict[str, Any]) -> dict[str, Any]:
            result = await skills.grounded_qa(
                args["question"], provider, history=history, settings=settings
            )
            captured["result"] = result
            return {"content": [{"type": "text", "text": result.text}]}

        @tool(
            "write_ship30_essay",
            "Write a ~1250 word Ship 30 for 30 style essay grounded in the "
            "transcripts. Use only when the user explicitly asks for an essay, "
            "article or long-form post.",
            {"topic": str},
        )
        async def _essay(args: dict[str, Any]) -> dict[str, Any]:
            result = await skills.ship30_essay(args["topic"], provider, settings=settings)
            captured["result"] = result
            return {"content": [{"type": "text", "text": result.text[:4000]}]}

        @tool(
            "build_artifact",
            "Build a Markdown or HTML artifact from the conversation for the "
            "in-app viewer. Use when the user asks for a document, page, table "
            "or other rendered output.",
            {"request": str, "kind": str},
        )
        async def _artifact(args: dict[str, Any]) -> dict[str, Any]:
            kind = args.get("kind") if args.get("kind") in ("markdown", "html") else None
            result = await skills.artifact_builder(
                args["request"], provider, kind=kind, history=history, settings=settings
            )
            captured["result"] = result
            return {"content": [{"type": "text", "text": result.text}]}

        options = ClaudeAgentOptions(
            model=settings.anthropic_chat_model,
            system_prompt=(
                "You are the Lenny Growth Assistant. Always use a tool to produce "
                "substantive answers — never answer product or growth questions "
                "from your own knowledge, because answers must be grounded in the "
                "podcast transcripts. Relay the tool's output faithfully, "
                "preserving its [S#] citation markers."
            ),
            tools=[_search, _essay, _artifact],
            max_turns=4,
        )

        try:
            async with ClaudeSDKClient(options=options) as client:
                await client.query(text)
                async for _ in client.receive_response():
                    pass
        except Exception as exc:
            raise ProviderUnavailable(
                f"Claude Agent SDK run failed: {exc}",
                hint=(
                    "The SDK needs the Claude Code CLI available on PATH. "
                    "Set AGENT_RUNTIME=local to run on Ollama instead."
                ),
            ) from exc

        result: SkillResult | None = captured.get("result")
        if result is None:
            # The agent answered without calling a tool, which means it was not
            # grounded. Rather than pass that off as a sourced answer, fall back
            # to the deterministic path.
            log.warning("claude_runtime.no_tool_call", action="falling_back_to_grounded_qa")
            result = await skills.grounded_qa(
                text, provider, history=history, settings=settings
            )
        return result


def build_runtime(settings: Settings | None = None) -> AgentRuntime:
    """Construct the configured runtime, degrading loudly rather than silently."""
    settings = settings or get_settings()
    resolved = settings.resolved_agent_runtime

    if resolved == "claude_sdk":
        try:
            runtime = ClaudeAgentRuntime(settings)
            log.info("runtime.selected", runtime="claude_sdk")
            return runtime
        except ConfigurationError as exc:
            # Explicitly requested but unusable: say so and continue locally, so a
            # misconfiguration degrades the demo instead of breaking it.
            log.warning(
                "runtime.claude_unavailable",
                error=exc.message,
                action="falling_back_to_local",
            )

    log.info("runtime.selected", runtime="local", provider=settings.llm_provider)
    return LocalAgentRuntime(settings=settings)