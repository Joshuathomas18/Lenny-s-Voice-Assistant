# Architecture

## Component boundaries

```
frontend/          React + Vite SPA. Owns rendering and the artifact sandbox.
backend/app/
  api/             HTTP contracts. Validation, SSE, error envelope. No business logic.
  agent/           Router, skills, prompts, sanitisation. Decides what to do.
  rag/             Corpus fetch, parse, chunk, embed, hybrid search.
  llm/             Provider abstraction. Ollama / OpenAI / Anthropic behind one interface.
  db/              asyncpg pool, SQL migrations, repository functions.
  core/            Config, structured logging, error types.
```

The dependency direction is one-way: `api → agent → {rag, llm} → db`. Nothing in
`rag` or `llm` knows an HTTP request exists, which is what makes the skills
testable without a server and the providers swappable without touching routes.

---

## Database schema

Postgres 16 + `pgvector`. Applied by a 40-line migration runner
(`app/db/pool.py`) that records applied filenames in `schema_migrations`. Plain SQL
an evaluator can read top to bottom; Alembic would add machinery for eight tables.

```
documents ──┬── chunks ──── citations ──── messages ──── sessions
            │                                             │
            └── ingestion_runs                        artifacts
```

| Table | Purpose | Notes |
| --- | --- | --- |
| `documents` | One transcript or post | `content_hash` makes ingest idempotent |
| `chunks` | Retrievable unit | `speaker`, `ts_start`, `ts_start_sec` for citations; `tsv` generated column; `embedding vector(N)` |
| `ingestion_runs` | Ingest audit trail | Powers `/api/ingest/status` |
| `sessions` | Conversation | `user_label` is the seam where auth would attach |
| `messages` | Turns | `grounded`, `skill`, `provider`, `model`, `runtime`, tokens, `latency_ms` |
| `citations` | Provenance rows | Denormalised so a citation survives re-chunking |
| `artifacts` | Generated documents | Versioned per `(session_id, title)`; `scrub_notes` records removals |

**Two decisions worth naming.**

`chunks.tsv` is a *stored generated column*, so Postgres maintains the lexical
index on write. Ingestion cannot forget to update it.

`citations` denormalises title, guest, speaker and timestamp instead of joining
through `chunk_id`. Chunk boundaries move when a document is re-ingested, so
`chunk_id` is `ON DELETE SET NULL` — an old conversation still renders its sources
correctly after a re-index. (Migration `003` exists because the tests caught
`source_type` missing from this table, which made reading a conversation back
fail.)

**Indexes:** GIN on `tsv`, GIN trigram on `text`, HNSW `vector_cosine_ops` on
`embedding`. HNSW over IVFFlat because it needs no training pass, so a cold empty
index behaves like a warm one — which matters when the first thing an evaluator
does is ingest.

`EMBEDDING_DIM` is verified against the live column at startup and refuses to serve
on a mismatch, because the alternative is an opaque asyncpg error on first insert.

---

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness. No dependencies — Docker restarts on it |
| GET | `/health/ready` | Readiness. Probes DB, index, chat and embedding providers |
| GET | `/api/config` | Active provider, model, runtime, retrieval settings, warnings |
| POST | `/api/sessions` | Create |
| GET | `/api/sessions` | List, newest first |
| GET/DELETE | `/api/sessions/{id}` | Fetch / delete (cascades) |
| GET | `/api/sessions/{id}/messages` | History with citations |
| POST | `/api/sessions/{id}/messages` | **Send a turn. SSE stream.** |
| POST | `/api/skills/essay` | Non-streaming essay, for scripted evaluation |
| GET | `/api/sessions/{id}/artifacts` | List |
| GET | `/api/artifacts/{id}` | Fetch one |
| GET | `/api/search` | **Retrieval inspection** — scores, similarity, gate verdict |
| POST | `/api/ingest` | Trigger ingest (202; minutes-long) |
| GET | `/api/ingest/status` | Index counts and last run |

**Error envelope.** Every failure returns the same shape, so the frontend keys off
a stable `code` and never off prose:

```json
{"error": {"code": "provider_unavailable",
           "message": "Could not reach ollama at http://localhost:11434",
           "hint": "Is Ollama running? Start it with `ollama serve`.",
           "request_id": "9f2c1ab34cd0"}}
```

`hint` exists because an operator needs to know what to *do*, not only what broke.

**`/api/search` is for the evaluator, not the end user.** It returns fused score,
cosine similarity, which strategy matched, and the gate verdict — so a
questionable answer can be traced to its evidence rather than argued about.

---

## Ingestion and retrieval

### Ingestion

```
index.json → per document: fetch (cached) → hash → skip if unchanged
           → parse frontmatter + speaker turns → chunk on turn boundaries
           → embed in batches of 16, 4 concurrent → replace chunks in one transaction
```

Idempotent by `content_hash`; resumable because each document commits separately;
honest about partial failure — a failed embedding batch writes chunks with `NULL`
vectors so lexical search still works, and readiness reports `index: degraded`
rather than pretending the index is whole.

Chunking splits on **turn boundaries**, never mid-sentence, so every chunk carries
the speaker and timestamp it began at. That is the mechanism behind citations being
specific. Token counts are estimated as `len/4`; importing a real tokeniser to make
an inherently approximate chunk-size decision would add a dependency whose
vocabulary would be wrong for Ollama anyway.

Concurrency was worth measuring: sequential batches took 40s/document, four
concurrent took 3s — a 12× reduction in the dominant cost.

### Retrieval

```
query ─┬─ Postgres FTS (websearch_to_tsquery, ts_rank_cd) ─┐
       └─ pgvector cosine (HNSW)                          ─┴─ RRF fusion → top-k
```

**Why both.** Lexical nails what this corpus is full of — jargon, company names, a
guest's surname, "PMF". Vector catches the paraphrase, where a question and the
passage answering it share no words. Either alone loses a category of question.

**Why RRF, not a weighted blend.** `ts_rank_cd` and cosine distance are not on
comparable scales, so any fixed weighting is a fudge requiring retuning whenever
the embedding model changes. RRF uses only rank, so it is scale-free:

```
score(chunk) = Σ_lists 1 / (RRF_K + rank_in_list)
```

### The grounding gate — and a design flaw worth documenting

The gate originally used the RRF score. **That could never work.** Vector search
returns the nearest neighbours of *any* query, so its best hit always lands at
rank 1 and always scores `1/(60+1) ≈ 0.0164` — an off-topic question and a perfect
question produce an *identical* fused score. Ranking and relevance are different
questions. Off-corpus queries were passing the gate 0/2.

The fix is an absolute signal:

```python
grounded = max_cosine_similarity >= RETRIEVAL_MIN_SIMILARITY or lexical_hits > 0
```

Calibrated by measurement, not intuition (`scripts/eval_retrieval.py`): on-corpus
≥ 0.574, off-corpus ≤ 0.506, threshold 0.54. Zero off-corpus queries produced a
lexical match, which is what makes the `or` safe.

`tests/test_routing_and_grounding.py::test_rrf_score_alone_cannot_distinguish_relevance`
pins this permanently: two hits with identical RRF scores but different similarity
must be judged differently.

**Degradation:** if the embedding provider dies, retrieval runs lexical-only and
labels itself. That makes grounding *stricter*, never looser — no lexical match
means no answer.

---

## Agent routing

```
router ──▶ grounded_qa      retrieve → gate → answer with citations, or abstain
       ──▶ ship30_essay     broad retrieve → draft → validate → one revision
       ──▶ artifact_builder markdown | html, scrubbed, sandboxed
       ──▶ meta             capabilities. No retrieval, never labelled grounded
```

Routing is heuristics first — regex for explicit "write an essay" / "make a landing
page" / "who are you", plus a question-shape check. Deterministic, free, instant.
The model is consulted only when phrasing is genuinely ambiguous, because on a
local 3B model a classification call costs seconds and is the least reliable link
in the chain. A classifier failure degrades to `qa` rather than failing the turn.
Explicit UI buttons bypass routing entirely: a user who pressed **Essay** has
already told us the intent.

**The Ship 30 skill is a spec, not a prompt.** `Ship30Spec` holds eight craft rules
and six structural requirements, and `validate_essay()` asserts the structural half
in code — H1 present, ≥3 sections, bullets present, ≥3 distinct citations, word
count in band. One revision pass runs if length is out of range, and the revision
is kept only if it moved *closer* to target. Structure is machine-checkable; voice
is not, so the prompt carries voice and the code carries structure.

### The two runtimes

The brief requires the **Claude Agent SDK** *and* requires the demo on **Ollama**.
`claude-agent-sdk` is the *Claude Code* SDK: it drives Anthropic's Node CLI and
cannot be pointed at a local model. One runtime cannot satisfy both.

| | `LocalAgentRuntime` | `ClaudeAgentRuntime` |
| --- | --- | --- |
| Path | Ollama / OpenAI | Anthropic via SDK |
| Orchestration | Router → skill | SDK tool loop |
| Active when | Default | `ANTHROPIC_API_KEY` set |

Both share the router, skills, gate and citation contract. **The local runtime is
deliberately deterministic rather than a free tool loop:** given the choice, a 3B
model skips retrieval and answers from parametric memory — precisely the ungrounded
behaviour this product exists to prevent. Routing to a skill that *always*
retrieves trades flexibility for a guarantee. The Claude runtime keeps the tool
loop, because a frontier model handles it; if it answers without calling a tool, we
fall back to the deterministic path rather than pass an ungrounded answer off as
sourced.

A misconfigured SDK degrades to local with a warning instead of breaking the demo.

---

## Streaming

SSE over POST, carrying **stage** events (`accepted`, `stage`, `message`,
`artifact`, `done`, `error`) rather than tokens.

This is a deliberate trade-off. Token streaming would require each skill to expose
an incremental generator, which conflicts with the two things that make this
trustworthy: the gate inspects retrieval *before* generation, and the essay skill
validates a *complete* draft before deciding to revise. Both need the whole answer.
Stage events plus an elapsed counter and 15s heartbeats keep a 30s wait legible
without pretending a validated answer can arrive a token at a time.

The user turn is persisted *before* streaming starts, so a client that disconnects
mid-answer still has a complete, reloadable conversation.

---

## Artifact rendering

Two layers, because either alone is insufficient.

**Server** (`app/agent/sanitize.py`) — allowlist via `nh3`/ammonia: no `<script>`,
`<iframe>`, `<object>`, `<form>`, `<link>`, `<meta>`; no event handlers; only
non-executable URL schemes. A CSS pass strips `@import` and remote `url()`, both of
which are outbound requests. Removals are recorded on the artifact, so a stored
artifact is inert at rest and the scrub is auditable.

**Client** (`ArtifactViewer.tsx`) — `<iframe sandbox="allow-scripts" srcdoc=...>`,
deliberately **without** `allow-same-origin`. That yields an opaque origin: no
parent DOM, no cookies, no `localStorage`. An injected
`default-src 'none'; style-src 'unsafe-inline'; img-src data:` CSP blocks all
network egress. No `allow-forms`, `allow-popups` or `allow-top-navigation`.

`allow-scripts` is safe *only* because `allow-same-origin` is absent — together
they would defeat the sandbox, and that pairing is what we avoid. Markdown takes a
separate path: `react-markdown` + `rehype-sanitize` with raw HTML disabled, so it
cannot smuggle elements at all.

Sanitisation is blocklist-shaped and blocklists leak. The origin boundary is the
guarantee; the server scrub reduces what reaches it.

---

## Observability and resilience

Structured JSON logs (`structlog`) with `request_id` on every line, `session_id`
within a turn, and per-stage `duration_ms`. One request id retrieves the routing
decision, retrieval scores and strategies, gate verdict, provider actually used,
token counts and stage timings.

| Failure | Behaviour |
| --- | --- |
| Postgres down at boot | App still starts; `/health/ready` reports `database: down` with a hint. A crash-loop tells an operator nothing. |
| Postgres down at runtime | Request fails with `database_unavailable` + hint |
| Ollama down | `provider_unavailable` naming the URL and the fix |
| Model not pulled | `chat_provider: degraded` with the exact `ollama pull` command |
| Cloud timeout / rate limit | Degrades to local; response records who served it |
| Missing API key | `configuration_error`; `/api/config` warns before you hit it |
| Empty retrieval | Abstains — no model call |
| Embeddings down | Lexical-only, labelled; grounding gets stricter |
| Empty index | `index: empty` + the ingest command |
| Dimension mismatch | Refuses at boot with both values and the remedy |
| Client disconnects | Generation cancelled; turn already persisted |

Retries are narrow on purpose: connection failures, 408/429 and 5xx back off with
jitter; 4xx does not retry, because retrying a permanent error only burns the
caller's deadline.

---

## Deployment topology

```
docker compose up --build
  db   pgvector/pgvector:pg16     :5432   healthcheck pg_isready
  api  python:3.12-slim           :8000   non-root, migrations on startup
  web  nginx:1.27-alpine          :5173   multi-stage build, static output
  ↕
  Ollama on the HOST              :11434  via host.docker.internal
```

Ollama stays on the host: it needs the machine's CPU/GPU and a model cache the user
already has, and baking 2 GB of weights into an image would make the build hostile.
`host.docker.internal` is mapped to `host-gateway` for Linux parity. Verified from
inside the container — both providers report `up`.

The api container mounts `./backend/data` so host and container share one
transcript cache. (Originally `./data`, which meant the container re-downloaded the
whole corpus — caught while validating the compose path.)

`.env` is the single file an evaluator edits; container-internal overrides
(`DATABASE_URL`, `OLLAMA_BASE_URL`) live in compose. Secrets are never committed;
`.env` is gitignored and `.env.example` ships safe defaults.

**Windows note.** Use `127.0.0.1`, not `localhost`, for Postgres. `localhost`
resolves to IPv6 `::1` first while Postgres binds IPv4, producing a hang rather
than a clean failure. The same class of bug made a healthy nginx container report
unhealthy.
