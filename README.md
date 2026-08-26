# The Lenny Growth Assistant

A grounded conversational assistant over [Lenny's Podcast](https://www.lennysnewsletter.com/podcast)
transcripts. It answers product and growth questions **only** from the transcripts,
writes Ship 30 for 30 style essays, and renders Markdown/HTML artifacts beside the
chat.

It is built to decline. If the corpus does not cover your question, it says so
instead of producing a fluent guess — see [Grounding](#grounding-and-abstention).

```
┌──────────┐   SSE    ┌──────────────┐   hybrid search   ┌──────────────────┐
│  React   │ ───────► │   FastAPI    │ ────────────────► │ Postgres+pgvector│
│  + Vite  │ ◄─────── │ router+skills│ ◄──────────────── │  3,476 chunks    │
└──────────┘          └──────┬───────┘                   └──────────────────┘
                             │ chat + embeddings
                             ▼
                    ┌──────────────────┐
                    │ Ollama (local)   │  or OpenAI / Anthropic
                    └──────────────────┘
```

---

## Quick start

**Prerequisites**

| Tool | Version tested | Notes |
| --- | --- | --- |
| Docker + Compose | 29.5.3 / v5.1.4 | The documented path |
| Ollama | 0.32.15 | Runs on the **host**, not in a container |

```bash
# 1. Pull the local models (~2.3 GB total)
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 2. Configure — the defaults need no API keys and no cloud spend
cp .env.example .env

# 3. Start everything
docker compose up --build -d

# 4. Index the transcripts (~4 minutes; downloads + embeds 60 documents)
docker compose exec api python -m scripts.ingest

# 5. Confirm
curl http://localhost:8000/health/ready
```

Then open **http://localhost:5173**.

| Service | URL |
| --- | --- |
| Web UI | http://localhost:5173 |
| API docs | http://localhost:8000/docs |
| Readiness | http://localhost:8000/health/ready |
| Active config | http://localhost:8000/api/config |

With GNU make: `make setup && make up && make ingest`. Every target is a one-liner —
read the `Makefile` for the equivalent command.

---

## Grounding and abstention

Two mechanisms, both enforced in code rather than requested in a prompt.

**Citations cannot be fabricated.** They are built from the database rows that
retrieval returned (`SearchHit.as_citation`), not parsed out of model output. The
model chooses which `[S1]`-style markers to cite; it cannot invent what sits
behind them.

**The model is never asked about things the corpus does not cover.** Retrieval
runs first, and if the evidence is too weak the skill returns a fixed message
without calling the model at all. `tests/test_routing_and_grounding.py` asserts
the provider is called **zero** times in that path.

The gate is an absolute cosine-similarity floor, not a ranking score. Calibrated
against `scripts/eval_retrieval.py`:

| Query type | Similarity |
| --- | --- |
| On-corpus questions | ≥ 0.574 |
| Off-corpus questions | ≤ 0.506 |
| `RETRIEVAL_MIN_SIMILARITY` | **0.54** |

A lexical match also passes the gate: `websearch_to_tsquery` ANDs its terms, so a
hit means every content word appeared in that chunk.

> Re-calibrate if you change the embedding model — `make eval`.

---

## Switching models

No code changes. Edit `.env` and restart.

```bash
LLM_PROVIDER=ollama        # ollama | openai | anthropic
OLLAMA_CHAT_MODEL=llama3.2:3b
```

The active provider is returned by `GET /api/config` and shown as a badge in the
UI header.

**Fallback policy.** If the primary is a *cloud* provider and it times out or rate
limits, the request degrades to local Ollama and the response records the provider
that actually served it. It never falls back the other way: a local
misconfiguration will not quietly start spending money. Disable with
`LLM_FALLBACK_TO_LOCAL=false`.

**Agent runtime.** `AGENT_RUNTIME=auto` picks the Claude Agent SDK when
`ANTHROPIC_API_KEY` is set, otherwise the local runtime. These are two
implementations of one interface — see
[architecture.md](architecture.md#the-two-runtimes) for why both exist.

---

## Artifact security

Generated HTML is treated as untrusted, because a prompt injection hidden in a
transcript could steer the model into emitting hostile markup.

| | |
| --- | --- |
| **Blocked** | Scripts and event handlers (stripped server-side). Access to the page DOM, cookies and `localStorage` — the iframe is sandboxed *without* `allow-same-origin`, giving an opaque origin. All network egress, via a `default-src 'none'` CSP. Forms, top-level navigation, popups. CSS `@import` and remote `url()`. |
| **Allowed** | Inline `<style>` and inline CSS. `data:` images. `allow-scripts` — safe only because `allow-same-origin` is absent. |

Sanitisation is a blocklist and blocklists leak, so the origin boundary is the
guarantee and the server-side scrub is defence in depth. What was removed is
recorded on the artifact and shown in the viewer. Details:
[architecture.md](architecture.md#artifact-rendering).

---

## Tests

```bash
cd backend
python -m pytest          # 109 tests
python -m ruff check app tests scripts
python -m scripts.eval_retrieval   # retrieval quality + abstention report
```

DB-backed tests skip automatically when Postgres is unreachable. The manual UI
plan is in [docs/test-plan.md](docs/test-plan.md).

---

## Running without Docker

Useful if the Docker daemon is unavailable. Postgres 16 with `pgvector` is the only
hard requirement; `scripts/setup_postgres_wsl.sh` provisions it inside WSL.

```bash
cd backend
python -m venv .venv && .venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m scripts.ingest
.venv/Scripts/python -m uvicorn app.main:app --port 8000

cd ../frontend && npm install && npm run dev
```

> **Windows note.** Point `DATABASE_URL` at `127.0.0.1`, not `localhost`.
> `localhost` resolves to IPv6 `::1` first while Postgres binds IPv4, which
> manifests as a connection that hangs rather than fails. If Postgres runs inside
> WSL, use the WSL IP (`wsl hostname -I`).

---

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `/health/ready` → `index: empty` | Corpus not ingested. `docker compose exec api python -m scripts.ingest` |
| `chat_provider: degraded`, "Model not pulled" | `ollama pull llama3.2:3b` |
| `provider_unavailable` on every message | Ollama not running, or unreachable from the container. Check `ollama serve`; from Docker the host is `host.docker.internal`. |
| Answers take 30–60s | Expected on CPU. Prompt processing dominates — lower `RETRIEVAL_TOP_K`, use a smaller model, or point `LLM_PROVIDER` at a cloud model. |
| `configuration_error` about `EMBEDDING_DIM` | The DB vector column and `EMBEDDING_DIM` disagree. Match the value or `make reindex`. |
| DB connection hangs on Windows | Use `127.0.0.1`, not `localhost`. See the note above. |
| Ingest reports "produced no chunks" | Zero-byte cache files, usually from a disk-full event. Delete `backend/data/raw` and re-run. |
| Port 5432 already in use | Another Postgres is running. Stop it, or change the published port in `docker-compose.yml`. |

Every response carries an `X-Request-ID`. Logs are structured, so
`docker compose logs api | grep <request-id>` returns the full story of one turn:
routing decision, retrieval scores, provider, and per-stage timings.

---

## Documentation

| Document | Contents |
| --- | --- |
| [PRD.md](PRD.md) | Discovery brief, user, success metrics, assumptions, scope, risks |
| [architecture.md](architecture.md) | Schema, endpoints, retrieval flow, agent routing, security, deployment |
| [design.md](design.md) | UI/UX principles, information architecture, states, accessibility |
| [docs/test-plan.md](docs/test-plan.md) | Automated coverage and the manual UI plan |
| [agent-transcripts/](agent-transcripts/) | Coding-agent logs, including failures and corrections |
| [docs/references.md](docs/references.md) | Sources, including the Ship 30 for 30 material |

## Status

Verified working: local (Ollama) and Docker Compose paths, 60 documents indexed,
109 tests passing, ruff clean, TypeScript strict build clean.

Not implemented: authentication (out of scope — see PRD), cloud deployment,
token-level streaming (see architecture.md for why).
