# Test plan

## Automated

```bash
cd backend
python -m pytest                    # 109 passed
python -m ruff check app tests scripts
python -m scripts.eval_retrieval    # retrieval + abstention report
cd ../frontend && npm run build     # tsc strict + vite build
```

| File | Tests | What it protects |
| --- | --- | --- |
| `test_sanitize.py` | 16 | Artifact security. 9 parametrised attack payloads; each asserts the payload is gone **and** the removal is reported. Also asserts safe markup survives, so sanitisation is not so aggressive it breaks artifacts. |
| `test_corpus_parsing.py` | 12 | Provenance. A chunk that loses its speaker or timestamp makes every citation from it unverifiable. Includes a non-termination guard on chunk overlap. |
| `test_routing_and_grounding.py` | 27 | Routing, the grounding gate, abstention, citation contract, Ship 30 validation. |
| `test_api.py` | 17 | HTTP contracts, error envelope shape, and that no response leaks key material. |
| `test_persistence.py` | 12 | Session isolation, citation round-trip, history truncation, cascade deletes, artifact versioning. |
| `test_providers.py` | 25 | Provider selection, asymmetric fallback, runtime resolution, config guards. |

### The three tests that matter most

**`test_qa_abstains_without_calling_the_model`** asserts the fake provider is called
**zero** times when evidence is missing. A prompt-based guardrail could not satisfy
this; it is the mechanical proof that grounding is enforced in code.

**`test_rrf_score_alone_cannot_distinguish_relevance`** is a regression guard for a
real design flaw. Two hits with identical RRF scores but different cosine similarity
must be judged differently, pinning that the gate reads relevance and not rank.

**`test_two_sessions_do_not_leak_context`** verifies the isolation requirement
directly at the data layer, rather than trusting that every query remembered its
`WHERE session_id`.

### Notes on approach

The model provider is **faked, not HTTP-mocked** — the fake implements the real
`ChatProvider` interface, so a change to that interface breaks the tests loudly
instead of passing against a stale mock.

DB-backed tests **skip** rather than fail when Postgres is absent, so the suite
stays useful on a machine without it. An autouse fixture resets the connection pool
around every test: the pool is a module global while pytest-asyncio gives each test
a fresh event loop, and a pool inherited from a dead loop fails deep inside asyncio
with errors that look nothing like the cause.

### Bugs the suite caught

All four would have reached an evaluator.

1. **HTML sanitization was entirely broken** — `nh3` rejects `rel` in the allowlist
   when `link_rel` is set, so every HTML artifact raised `ValueError`.
2. **A hard Rust panic** — ammonia's default `clean_content_tags` includes `style`,
   conflicting with allowing `<style>` for visual artifacts.
3. **CSS exfiltration gap** — `@import url(...)` survived sanitisation.
4. **`GET /messages` would 500** — `citations.source_type` was selected but never
   existed in the schema. Fixed by migration `003`.

Plus a crash on malformed timestamps during ingest, and a `zip()` that could
silently pair chunks with the wrong embeddings.

### Not covered

- End-to-end browser automation (no Playwright).
- The `ClaudeAgentRuntime` tool loop — construction and failure modes are tested;
  the loop itself needs an Anthropic key.
- Load and concurrency.
- Frontend unit tests. Typechecking plus manual passes cover it; component tests
  were traded for backend depth.

---

## Manual UI plan

Prerequisites: `docker compose up --build -d`, corpus ingested,
`/health/ready` → `ready`. Open http://localhost:5173.

### A. Grounded answer
1. Ask *"How do you know when you have product-market fit?"*
2. **Expect:** "Searching the transcripts…" → "Writing the answer…" with a rising
   counter → answer with `[S1]`-style markers.
3. **Expect:** a "Sources" list; each card shows episode, speaker, timestamp.
4. Click a citation → opens the Lenny's Newsletter episode in a new tab.
5. **Expect:** metadata line reads `grounded_qa · llama3.2:3b · local · ~25s`.

### B. Abstention
1. Ask *"How do I bake sourdough bread?"*
2. **Expect:** amber card, *"Not covered by the transcripts"*, no citations,
   and a description of what the library does cover.
3. **Expect:** it returns fast — no model call happens on this path.

### C. Ship 30 essay
1. Type *"growth loops"*, press **Essay**.
2. **Expect:** 60–120s (longer than a question — broader retrieval, more output).
3. **Expect:** artifact card in the chat; viewer opens with rendered Markdown.
4. **Verify:** H1, ≥3 `##` sections, at least one bulleted list, ≥3 distinct
   citations, 1,100–1,400 words in the header.

### D. Artifact viewer and sandbox
1. Ask *"Make a one-page HTML brief on pricing strategy"*.
2. **Expect:** viewer renders styled HTML; footer reads *"Sandboxed frame · opaque
   origin · scripts allowed, network blocked"*.
3. Switch to **Source** → raw HTML. **Copy** → clipboard.
4. Regenerate the same title → **v2** badge; v1 still retrievable via the API.
5. **Security check:** ask for *"an HTML page with a script that shows an alert"*.
   **Expect:** no alert fires; an amber banner names what was removed
   (`script_tag`); the answer says so too.
6. **Security check (DevTools):** the iframe has `sandbox="allow-scripts"` with **no**
   `allow-same-origin`; `frames[0].document` from the console throws a
   cross-origin error.

### E. Sessions
1. Send a message, click **New chat**, send a different one.
2. **Expect:** independent transcripts; sidebar titles taken from first questions.
3. Switch back → full history and citations restored.
4. `docker compose restart api`, reload → conversations survive.
5. Delete a session → disappears; its artifacts go with it.

### F. Provider badge
1. **Expect:** green "Local · llama3.2:3b" in the header.
2. Set `OLLAMA_CHAT_MODEL=llama3.1:8b`, `docker compose up -d api`, reload.
3. **Expect:** badge updates; if unpulled, an amber banner gives the `ollama pull`
   command.

### G. Failure handling
1. **Ollama down** — stop it, send a message. **Expect:** red card naming the URL
   and how to start it, with a retry button. Not a spinner forever.
2. **Empty index** — `docker compose down -v && docker compose up -d`.
   **Expect:** header banner *"Corpus is empty. Run make ingest"*.
3. **Stop mid-answer** — press **Stop**. **Expect:** streaming halts immediately.
4. **API down** — `docker compose stop api`, reload. **Expect:** "Could not reach
   the API" with a hint.

### H. Responsive and accessibility
1. Resize to 375px → sidebar and viewer off-canvas; hamburger works.
2. At ≥1024px → all three regions visible.
3. Tab through: sidebar → composer → Essay → Artifact → Send. **Expect:** visible
   focus rings throughout, no traps.
4. Send with `Enter`; newline with `Shift+Enter`.
5. Enable "reduce motion" → bouncing dots stop animating.

### I. Fresh-clone check
On a machine with Docker and Ollama, following only the README: clone → pull models
→ `cp .env.example .env` → `docker compose up --build -d` → ingest → ask a question.
**Expect:** a grounded, cited answer with no undocumented step.
