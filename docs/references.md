# References

## Corpus

**[LennysNewsletter/lennys-newsletterpodcastdata](https://github.com/LennysNewsletter/lennys-newsletterpodcastdata)**
— the official free starter pack of Lenny's Podcast transcripts and newsletter
posts in AI-friendly Markdown. 50 transcripts + 10 posts, with `index.json` as the
manifest. Paid tiers carry roughly 300.

Licence is `NOASSERTION`, so transcripts are **fetched at ingest time and cached
locally, never committed** to this repository. `TRANSCRIPT_REPO` and
`TRANSCRIPT_REF` in `.env` point at the source.

Content belongs to Lenny Rachitsky and the podcast guests. This project quotes
excerpts for grounding and links every citation back to the original episode page.

Structure the parser depends on:

```
---
title: "…"      date: "…"        type: "podcast"
guest: "…"      post_url: "…"    word_count: N
---
**Speaker Name** (00:12:34):
Turn text…
```

## Ship 30 for 30

The essay skill's craft rules condense Ship 30 for 30's public writing guidance.
Content was rephrased rather than reproduced.

- [How to Write an Atomic Essay](https://www.ship30for30.com/post/how-to-write-an-atomic-essay-a-beginners-guide)
- [Flawless Formatting: making writing skimmable](https://www.ship30for30.com/post/flawless-formatting-a-step-by-step-guide-to-make-anything-you-write-easy-to-read-and-skimmable)
- [The Ship 30 for 30 Ultimate Guide](https://ship30for30.com/post/how-to-start-writing-online-the-ship-30-for-30-ultimate-guide)

Rules encoded in `Ship30Spec` (`app/agent/prompts.py`): a hook that creates tension,
one reader with one problem, one idea per section, clear over clever, skimmable
formatting, sparing bold, show don't tell, one actionable takeaway.

**A tension worth naming.** Ship 30's native form is a ~250-word *atomic essay*; the
brief asks for ~1,250 words. We apply the craft rules at long form rather than
pretend the formats are the same. See PRD assumption 5.

## Technical

| Area | Source |
| --- | --- |
| Reciprocal Rank Fusion | Cormack, Clarke & Buettcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods* |
| Postgres full-text search | [Controlling text search](https://www.postgresql.org/docs/16/textsearch-controls.html) — `websearch_to_tsquery`, `ts_rank_cd` |
| pgvector | [pgvector/pgvector](https://github.com/pgvector/pgvector) — HNSW, `vector_cosine_ops` |
| iframe sandboxing | [MDN: iframe `sandbox`](https://developer.mozilla.org/en-US/docs/Web/HTML/Element/iframe#sandbox) — why `allow-scripts` + `allow-same-origin` together defeat the sandbox |
| CSP | [MDN: Content-Security-Policy](https://developer.mozilla.org/en-US/docs/Web/HTTP/Headers/Content-Security-Policy) |
| HTML sanitisation | [`nh3`](https://github.com/messense/nh3) / [ammonia](https://github.com/rust-ammonia/ammonia) |
| Claude Agent SDK | [`claude-agent-sdk`](https://pypi.org/project/claude-agent-sdk/) — the Claude Code SDK; drives Anthropic's CLI and cannot target Ollama |
| Ollama API | [API reference](https://github.com/ollama/ollama/blob/main/docs/api.md) — `/api/chat`, `/api/embed`, tool calling |
| SSE | [MDN: Server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events) |

## Models

| Model | Role | Notes |
| --- | --- | --- |
| `llama3.2:3b` | Chat (demo default) | ~2 GB, tool-capable, ~25s per answer on CPU |
| `nomic-embed-text` | Embeddings | 768 dimensions, ~274 MB |
| `llama3.1:8b` | Optional upgrade | Better essays, ~4.9 GB, slower on CPU |

`llama3.2:3b` over `llama3.1:8b` was a constraint-driven choice — disk pressure
during development — and it turned out to be the better demo default because CPU
latency dominates perceived quality. Documented in the PRD rather than presented as
a pure preference.
