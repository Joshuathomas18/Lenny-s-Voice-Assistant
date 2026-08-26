# PRD — The Lenny Growth Assistant

## 1. Forward deployment brief

### User and problem

**Primary user: a product manager or growth lead at a 20–200 person company, two
to six years in, without a senior operator to ask.**

They face a decision they have not made before — when to hire the first PM, how to
price a second product, whether a retention dip is onboarding or ICP drift. The
best available answers exist inside Lenny's Podcast: three hundred hours of
practitioners who have already made that exact decision.

The job they are trying to complete is *not* "search a podcast archive". It is
**"tell me what people who have done this actually did, and let me verify it."**

Today that means remembering which episode covered it, scrubbing a transcript, and
reconstructing the argument. So the knowledge exists and stays unused — the
bottleneck is retrieval and trust, not content.

A general chatbot fails here for one specific reason: it produces plausible
product advice with no provenance. For a decision you will defend to a leadership
team, unattributable advice is worse than none, because it is confidently wrong in
ways you cannot check.

**Secondary user: the same person as a writer**, turning an answer into an internal
memo or a post. They want the artifact, not a transcript to paraphrase.

### What the assistant removes

| Before | After |
| --- | --- |
| Remember which episode covered this | Ask in plain language |
| Scrub a 90-minute transcript | Get the passage, speaker and timestamp |
| Trust advice with no source | Follow every claim to a citation |
| Rewrite an answer into a memo | Generate the artifact in place |
| Get a confident answer to an uncovered question | Get told it is not covered |

### Success metrics

**Primary — grounded answer rate.** Share of answered questions where every
substantive claim carries a citation resolving to a real chunk.
*Target: ≥ 95% of non-abstained answers.*

Chosen because it is the metric that captures the actual product risk. Engagement
would go *up* if the assistant started inventing confident answers, which is
exactly the failure we are guarding against.

**Guardrail — correct abstention rate.** Share of off-corpus questions declined
rather than answered. *Target: ≥ 90%.* Currently 4/4 on the eval set.

Without this, "grounded answer rate" is gameable by answering everything
confidently. The two together say: *answer when you can, decline when you cannot.*

**Operational — time to first grounded answer on a clean clone.**
*Target: under 15 minutes including model download.* This is the forward-deployment
metric: a solution the client team cannot start is not delivered.

**Secondary — citation follow-through rate.** Share of answers where the user opens
at least one citation. A proxy for whether citations are trusted or decoration.

### Assumptions

The brief was incomplete. Recorded rather than hidden:

1. **The free starter pack is representative.** Used
   `LennysNewsletter/lennys-newsletterpodcastdata` — 50 transcripts + 10
   newsletters. Paid tiers carry ~300. Nothing in the design assumes 60; ingestion
   is content-hash idempotent and scales by re-running.
2. **Single-tenant, trusted evaluator.** No authentication. See scope.
3. **Freshness is not a requirement.** Corpus refresh is a manual ingest, not a
   scheduled job. Podcast transcripts are not time-critical.
4. **Users tolerate 20–60s answers for cited, correct ones.** They are researching
   a decision, not chatting. This assumption drove the streaming design; if wrong,
   the fix is a GPU or a cloud model, not an architecture change.
5. **"Ship 30 for 30 style" means the craft rules, not the format.** Ship 30's
   native form is a ~250-word atomic essay, but the brief asks for ~1,250 words.
   Applied the craft rules at long form. Flagged rather than silently resolved.
6. **English only.** The corpus is English; no multilingual retrieval.

### Scope

**In**
- Grounded Q&A with citations and explicit abstention
- Session persistence with independent context per session
- Ship 30 essay skill with structural validation
- Markdown and HTML artifacts in a sandboxed viewer
- Model switching by config: Ollama, OpenAI, Anthropic
- One-command startup, health/readiness, structured logs
- Retrieval inspection endpoint for evaluators

**Out, and why**
| Excluded | Reasoning |
| --- | --- |
| Authentication and multi-tenancy | Evaluator runs it locally. Would consume the time that grounding quality needed, and `sessions.user_label` leaves the seam. |
| Token-level streaming | Conflicts with abstention and essay validation, which need the whole answer. See architecture.md. |
| Re-ranker model | Hybrid + RRF already hits 5/5 recall. A cross-encoder would add latency to a CPU-bound path for no measured gain. |
| Cloud deployment | Brief asks for local deployability. Compose is the portable unit. |
| Conversation-aware retrieval | Follow-ups reuse the literal question. Real limitation, documented below. |
| Artifact editing | Regeneration covers the demo; versioning is already stored. |

### Risks and trade-offs

| Risk | Severity | Mitigation | Residual |
| --- | --- | --- | --- |
| **Hallucination** | High | Retrieval gate before generation; citations from DB rows; abstention message returned without a model call | A 3B model can still mis-summarise a real chunk. Citations make it checkable, not impossible. |
| **Latency on CPU** | High | `top_k` 8→5 and 8k context cut 105s→23s, measured | 20–35s remains. Real UX cost, mitigated by stage events. |
| **Local model quality** | Medium | `llama3.2:3b` for tool support and speed; provider switch to cloud is config-only | 3B essays are noticeably weaker than 8B. Documented. |
| **Unsafe artifact rendering** | High | Opaque-origin sandbox, `default-src 'none'` CSP, server-side scrub, CSS neutralisation | Sanitisation may leak; the origin boundary is the guarantee. |
| **Prompt injection via transcripts** | Medium | Transcripts are quoted as data; artifacts sandboxed | A crafted transcript could still influence prose. Corpus is a trusted publisher. |
| **Data leakage** | Low | Local default means no data leaves the machine; `/api/config` reports key presence, never values | Enabling a cloud provider sends queries + context to that vendor. Stated in `.env.example`. |
| **Cost surprise** | Medium | Fallback is one-directional: cloud→local only | — |
| **Corpus licensing** | Medium | `NOASSERTION` upstream, so transcripts are fetched at build time, never committed | — |

---

## 2. User flows

**Grounded question.** Ask → routed `qa` → hybrid retrieval → gate → answer with
citation cards → click through to the episode.
*Gate fails:* abstention message naming what the library does cover.

**Essay.** Ask, or press **Essay** → broader retrieval (16 chunks) → drafted against
the Ship 30 spec → validated for length and structure → one revision if outside
1,100–1,400 words → opens in the viewer.

**Artifact.** "Make this a landing page" → routed `artifact` → kind inferred → HTML
scrubbed server-side → rendered in the sandboxed frame, with a banner listing
anything removed.

**New session.** New chat → independent context; history filtered by `session_id`
with no code path that reads messages unfiltered.

---

## 3. Acceptance criteria

| # | Criterion | Status |
| --- | --- | --- |
| 1 | Every non-abstained answer carries ≥1 citation resolving to a real chunk | Met — verified live |
| 2 | Off-corpus questions abstain without a model call | Met — 4/4, asserted in tests |
| 3 | Two sessions never share context | Met — `test_two_sessions_do_not_leak_context` |
| 4 | Conversations, citations, artifacts survive restart | Met — Postgres, round-trip tested |
| 5 | Provider switchable without code changes; visible in UI | Met — `.env` + badge |
| 6 | Demo runs entirely on Ollama | Met — default config |
| 7 | Essay ~1,250 words, skimmable, ≥3 citations | Met — validated in code |
| 8 | HTML artifacts cannot script against the page or reach the network | Met — 9 attack payloads tested |
| 9 | `docker compose up --build` boots all three services | Met — verified |
| 10 | Missing keys, dead Ollama, empty index, DB down degrade gracefully | Met — readiness reports per component |
| 11 | Meaningful tests for API, retrieval, routing, persistence | Met — 109 passing |
| 12 | Corpus traceable to source | Met — episode, speaker, timestamp, URL |

---

## 4. Implementation status

**Working:** ingestion (60 docs, 3,476 chunks), hybrid retrieval with calibrated
abstention, router + three skills, dual runtime, sessions/citations/artifacts,
SSE chat, React UI with sandboxed viewer, health and readiness, 109 tests,
Docker Compose and local paths both verified.

**Known limitations**

1. **Follow-ups do not rewrite the query.** "What about for B2B?" retrieves on that
   literal text. Chat history reaches the model but not the retriever. The fix is a
   query-rewriting step; it costs an extra model call, which on CPU is the
   expensive resource.
2. **Answers are 20–35s locally.** Inherent to CPU inference.
3. **Essay quality is model-bound.** 3B prose is serviceable, not sharp. `llama3.1:8b`
   or a cloud model is a one-line change.
4. **Newsletter citations have no timestamp** — posts have no time axis. Deliberate:
   a fabricated anchor would be worse than an honest omission.
5. **Retrieval eval is 12 hand-written cases**, a regression guard rather than a
   benchmark.

**Next, in order:** query rewriting for follow-ups; a real relevance-labelled eval
set; artifact editing; then authentication if this leaves single-tenant use.
