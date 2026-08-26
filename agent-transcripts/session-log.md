# Build log

Chronological. Failures included, because they are the part worth reading.

---

## Phase 0 — Reading the brief

The assignment arrived as a `.docx`. Extracted `word/document.xml` and stripped tags
rather than guessing at the contents from the filename.

Two things surfaced immediately that shaped everything after:

**A contradiction in the requirements.** The brief asks for the **Anthropic Claude
Agent SDK** *and* for the demo to run on **Ollama**. Checked PyPI:
`claude-agent-sdk` is described as "Python SDK for Claude Code" and depends on
`mcp` — it drives Anthropic's Node CLI and cannot be pointed at a local model. One
runtime cannot satisfy both. Resolved with two runtimes behind one interface, and
documented as the headline trade-off rather than quietly picking one.

**The data is better than expected.** Queried the GitHub API rather than assuming a
layout: `index.json` plus `podcasts/*.md` and `newsletters/*.md`, each with YAML
frontmatter and bodies shaped `**Speaker** (HH:MM:SS):`. That structure is why
citations can name a speaker and a timestamp.

---

## Phase 1 — Scaffold

Config, structured logging, error envelope, SQL migrations, health endpoints,
provider abstraction, Compose.

**Bug: connection pool created before the extension existed.** First boot logged
`db.vector_codec_failed: unknown type: public.vector`. The pool opened its first
connection *before* `CREATE EXTENSION vector` ran, so that connection had no vector
codec — every later embedding insert on a recycled connection would have failed.
Fix: recycle the pool after applying migrations. Verified by destroying the volume
and booting from scratch, because the bug only appears on first-ever boot.

**False alarm worth recording.** Inspecting `app.routes` suggested the health and
config routers had not registered. They had — FastAPI 0.141 wraps included routers
in `_IncludedRouter` objects instead of flattening them. Nearly "fixed" working
code.

---

## Phase 2 — Ingestion and retrieval

**Bug: `asyncpg` rejects date strings.** `invalid input for query argument $5:
'2026-08-23' ('str' object has no attribute 'toordinal')`. A `::date` cast in SQL
does not help — asyncpg type-checks the Python object before the statement is sent.
Fix: parse to `datetime.date`.

**Performance: 40s per document.** Embedding was sequential. Four concurrent
batches took it to ~3s/document — **12×**. Worth measuring rather than accepting.

**The most serious bug in the project.** The grounding gate keyed on the RRF fusion
score. Running `eval_retrieval.py` gave abstention **0/2** — every off-corpus
question scored exactly `0.01639`.

That number is `1/(60+1)`: the RRF score of a rank-1 hit in a single list. Vector
search returns nearest neighbours for *any* query, so its top hit is always rank 1
regardless of relevance. **The score could not express relevance even in principle.**
No threshold would have worked.

The code looked correct and the reasoning in its docstring read plausibly. Only
measurement exposed it.

Fix: gate on absolute cosine similarity, calibrated by measuring the two
populations rather than guessing —

```
on-corpus  min 0.5740
off-corpus max 0.5055   → threshold 0.54
```

Zero off-corpus queries produced a lexical match, which made `similarity OR lexical`
safe. Result: recall 5/5, abstention 4/4. A regression test now pins that two hits
with identical RRF scores but different similarity are judged differently.

**A wrong test, not a wrong system.** One eval case expected Geoffrey Moore for
"crossing the chasm". It failed. Querying the corpus showed Moore is not in the free
pack — the expectation was invented, and the test was testing itself. Replaced with
guests verified present.

**Four documents produced no chunks.** Looked like a parser bug; the files were
0 bytes — truncated by a disk-full event. Deleted and re-fetched.

---

## Phase 3 — Agent layer

Router, three skills, dual runtime, SSE, persistence.

**A deliberate departure from the obvious design.** The first instinct was a
free-form tool loop. Rejected: given the choice of when to search, a 3B model skips
retrieval and answers from parametric memory — exactly the ungrounded behaviour the
product exists to prevent. The local runtime routes to skills that *always* retrieve
first. The Claude runtime keeps the loop, since a frontier model handles it.

**Bug: `slots=True` dataclasses have no `__dict__`.** `SessionResponse(**row.__dict__)`
raised `AttributeError` on the first request. Added an explicit `as_dict()`.

**Latency: 105s for the first real answer.** Grounded and correctly cited, but far
too slow. `prompt_tokens: 3205` pointed at prompt processing, not generation.
Cutting `top_k` 8→5 and context to 8k gave **22.9s** — 4.6× on a two-line change.

---

## Phase 4 — Frontend

**Disk hit literally zero bytes** mid-`npm install`. Docker's orphaned
`docker_data.vhdx` was still holding 43 GB after the WSL distro was unregistered —
unregistering does not delete the disk image. Removing it went 0 → 43 GB.

**The IPv4/IPv6 trap, second occurrence.** Vite binds `::1`; `curl 127.0.0.1:5173`
returned nothing while `localhost` worked. The same class of bug had already cost
time on Postgres (there, inverted: Postgres bound IPv4 while `localhost` resolved to
`::1`, so connections *hung* rather than failed). It appeared a third time in the
nginx healthcheck.

---

## Phase 5 — Tests

109 tests. The suite found **four production bugs** that review had not.

1. **HTML sanitisation was broken on every call.** `nh3` rejects `rel` in the
   attribute allowlist when `link_rel` is also set — every artifact raised
   `ValueError`. The feature would have failed on first use in the demo.
2. **A hard Rust panic.** ammonia's default `clean_content_tags` includes `style`,
   which conflicts with allowing `<style>` for visual artifacts.
3. **CSS exfiltration gap.** `@import url(...)` survived. The iframe CSP blocks the
   fetch, but relying on one layer was not acceptable; added a CSS neutralisation
   pass.
4. **`GET /messages` would 500.** `citations.source_type` was selected but never
   existed in the schema — migration `003`.

**A misleading diagnostic.** DB tests skipped with `'NoneType' object has no
attribute 'connect'`, which reads like a connectivity failure. It was not: the pool
is a module global while pytest-asyncio gives each test a fresh event loop, so tests
inherited a pool bound to a closed loop. An autouse reset fixture fixed all 17.

**Where the linter was wrong.** Ruff's `SIM118` wanted `key in record` instead of
`key in record.keys()`. Applying it would have introduced a bug: `in` on an
`asyncpg.Record` tests *values*, not keys. Kept with a `noqa` and an explanation.

---

## Phase 6 — Docker validation

**Reproducibility bug found only by running it.** Compose mounted `./data`, but
`DATA_DIR` is relative to the working directory, so host ingest had written its
cache to `backend/data`. The container therefore saw no cache and re-downloaded all
60 documents — and Docker DNS flaked partway, leaving 44/60 indexed. Fixed the mount
so host and container share one cache; re-ran, and the 16 remaining documents were
added while 44 were skipped by content hash, which also demonstrated idempotency.

Verified from inside the container: both Ollama providers reachable via
`host.docker.internal`, 60 documents / 3,476 chunks fully embedded, and a live
grounded answer citing Tony Fadell at 00:24:00 and 00:27:59 in 34.9s.

---

## What the failures have in common

Every significant bug was invisible to reading and visible to running:

| Bug | Found by |
| --- | --- |
| Grounding gate could not work | Running the eval |
| Sanitisation broken on every call | Running the tests |
| Container re-downloading the corpus | Running Compose |
| 105s latency | Measuring a real turn |
| Vector codec missing | Booting from a clean volume |

The corrective habit was the same each time: run it against real data, look at the
numbers, and treat confident-sounding code as unverified until it produces output
someone checked.
