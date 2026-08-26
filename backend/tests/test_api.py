"""API contract tests: health, config, validation and error shape.

The error-shape tests exist because the frontend keys off `error.code`, never off
prose. If the envelope drifts, the UI silently loses its ability to react, so the
contract is pinned here.
"""

from __future__ import annotations


async def test_health_is_cheap_and_dependency_free(client):
    """Docker restarts on this, so it must not fail when Postgres blinks."""
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "version" in body


async def test_root_advertises_the_entrypoints(client):
    body = (await client.get("/")).json()
    for key in ("health", "readiness", "config", "docs"):
        assert key in body


async def test_config_exposes_the_active_model_and_never_a_secret(client):
    response = await client.get("/api/config")
    assert response.status_code == 200
    body = response.json()

    assert body["active_provider"] in ("ollama", "openai", "anthropic")
    assert body["active_model"]
    assert body["agent_runtime"] in ("local", "claude_sdk")
    assert isinstance(body["providers"], list)
    # Providers report *whether* they are configured, never any key material.
    serialised = response.text.lower()
    for leak in ("api_key", "sk-", "secret", "password"):
        assert leak not in serialised


async def test_config_reports_retrieval_and_essay_settings(client):
    body = (await client.get("/api/config")).json()
    assert body["retrieval"]["top_k"] >= 1
    assert "reciprocal rank fusion" in body["retrieval"]["strategy"]
    assert body["essay"]["min_words"] < body["essay"]["target_words"] < body["essay"]["max_words"]


async def test_request_id_is_returned_for_log_correlation(client):
    response = await client.get("/health")
    assert response.headers.get("X-Request-ID")


async def test_supplied_request_id_is_echoed(client):
    response = await client.get("/health", headers={"X-Request-ID": "trace-me-123"})
    assert response.headers["X-Request-ID"] == "trace-me-123"


async def test_unknown_route_uses_the_error_envelope(client):
    response = await client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


async def test_validation_failure_lists_offending_fields(client):
    response = await client.post("/api/sessions", json={"title": 12345})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_failed"
    assert error["detail"]["errors"]
    assert "title" in error["detail"]["errors"][0]["field"]


async def test_malformed_session_id_is_a_clean_404_not_a_500(client):
    response = await client.get("/api/sessions/not-a-uuid")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


async def test_blank_message_content_is_rejected(client):
    """An empty body fails validation before any database work happens."""
    response = await client.post(
        "/api/sessions/00000000-0000-0000-0000-000000000000/messages",
        json={"content": ""},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_failed"


async def test_message_to_a_malformed_session_id_is_404(client):
    """Refused on the identifier, so this never reaches the database."""
    response = await client.post(
        "/api/sessions/not-a-uuid/messages", json={"content": "hello"}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


async def test_readiness_reports_every_component(client):
    response = await client.get("/health/ready")
    assert response.status_code in (200, 503)
    body = response.json()
    assert set(body["components"]) == {
        "database",
        "index",
        "chat_provider",
        "embedding_provider",
    }
    # Tolerant: the endpoint must report each component honestly whether or not
    # Postgres happens to be up on this machine.
    assert body["components"]["database"]["status"] in ("up", "down", "unknown")


async def test_search_endpoint_exposes_the_grounding_verdict(client):
    response = await client.get("/api/search", params={"q": "product market fit", "k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["gate"]["verdict"] in ("answer", "abstain")
    assert "min_similarity" in body["gate"]
    assert isinstance(body["hits"], list)


async def test_off_corpus_query_is_marked_abstain(client):
    response = await client.get(
        "/api/search", params={"q": "how do I bake sourdough bread", "k": 3}
    )
    body = response.json()
    assert body["gate"]["verdict"] == "abstain"
    assert body["grounded"] is False


async def test_ingest_status_reports_index_counts(client):
    body = (await client.get("/api/ingest/status")).json()
    assert body["index"]["documents"] >= 0
    assert body["index"]["chunks"] >= body["index"]["chunks_embedded"] - 1
