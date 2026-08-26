"""Shared HTTP plumbing for every provider.

Retry policy is narrow on purpose: connection failures, 408/429 and 5xx are
retried with jittered backoff; 4xx (bad key, bad model name, malformed request)
are not, because retrying a permanent error only burns the caller's deadline.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any

import httpx

from app.core.errors import ProviderError, ProviderTimeout, ProviderUnavailable
from app.core.logging import get_logger

log = get_logger("llm.http")

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}

_client: httpx.AsyncClient | None = None


def get_client(timeout: float = 120.0) -> httpx.AsyncClient:
    """One pooled client for the process."""
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            follow_redirects=True,
        )
    return _client


async def close_client() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


async def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    provider: str,
    timeout: float = 120.0,
    max_retries: int = 2,
) -> dict[str, Any]:
    client = get_client(timeout)
    attempt = 0
    last: Exception | None = None

    while attempt <= max_retries:
        attempt += 1
        try:
            resp = await client.post(url, json=payload, headers=headers or {}, timeout=timeout)
        except httpx.TimeoutException as exc:
            last = exc
            log.warning("llm.timeout", provider=provider, attempt=attempt, url=url)
            if attempt > max_retries:
                raise ProviderTimeout(
                    f"{provider} did not respond within {timeout:.0f}s.",
                    detail={"provider": provider, "attempts": attempt},
                ) from exc
            await _sleep(attempt)
            continue
        except httpx.RequestError as exc:
            last = exc
            log.warning("llm.unreachable", provider=provider, attempt=attempt, error=str(exc))
            if attempt > max_retries:
                raise ProviderUnavailable(
                    f"Could not reach {provider} at {url}: {exc}",
                    hint=_unreachable_hint(provider),
                    detail={"provider": provider, "attempts": attempt},
                ) from exc
            await _sleep(attempt)
            continue

        if resp.status_code in RETRYABLE_STATUS and attempt <= max_retries:
            wait = _retry_after(resp) or _backoff(attempt)
            log.warning(
                "llm.retrying",
                provider=provider,
                status=resp.status_code,
                attempt=attempt,
                wait_s=round(wait, 2),
            )
            await asyncio.sleep(wait)
            continue

        if resp.status_code >= 400:
            raise _map_status(provider, resp)

        try:
            return resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"{provider} returned a non-JSON body.",
                detail={"provider": provider, "body_preview": resp.text[:300]},
            ) from exc

    raise ProviderUnavailable(
        f"{provider} failed after {max_retries + 1} attempts: {last}",
        hint=_unreachable_hint(provider),
    )


def _map_status(provider: str, resp: httpx.Response) -> Exception:
    body = resp.text[:400]
    status = resp.status_code

    if status in (401, 403):
        return ProviderUnavailable(
            f"{provider} rejected the credentials ({status}).",
            hint=f"Check the API key for {provider} in .env.",
            detail={"provider": provider, "status": status},
        )
    if status == 404:
        return ProviderError(
            f"{provider} returned 404 — usually an unknown model name.",
            hint=(
                "For Ollama, pull the model first: `ollama pull <model>`. "
                "Otherwise check the *_CHAT_MODEL value in .env."
            ),
            detail={"provider": provider, "status": status, "body_preview": body},
        )
    if status == 429:
        return ProviderUnavailable(
            f"{provider} is rate limiting.",
            hint="Wait and retry, or switch LLM_PROVIDER to ollama for local inference.",
            detail={"provider": provider, "status": status},
        )
    return ProviderError(
        f"{provider} returned HTTP {status}.",
        detail={"provider": provider, "status": status, "body_preview": body},
    )


def _unreachable_hint(provider: str) -> str:
    if provider == "ollama":
        return (
            "Is Ollama running? Start it with `ollama serve` and confirm "
            "OLLAMA_BASE_URL. From Docker the host is host.docker.internal."
        )
    return f"Check network access and the base URL configured for {provider}."


def _retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("retry-after")
    if not raw:
        return None
    try:
        return min(float(raw), 30.0)
    except ValueError:
        return None


def _backoff(attempt: int) -> float:
    return min(2.0**attempt, 16.0) * (0.5 + random.random() / 2)


async def _sleep(attempt: int) -> None:
    await asyncio.sleep(_backoff(attempt))
