# Agent transcripts

This project was built with an AI coding agent (Kiro). This folder records how,
including the parts that went wrong — the brief asks for failed attempts and how
they were corrected, and those are the interesting entries.

No secrets or API keys appear in these logs. The corpus is public; `.env` was never
committed.

| File | Contents |
| --- | --- |
| [`session-log.md`](session-log.md) | Chronological build log: what was attempted, what broke, what fixed it |
| [`decisions.md`](decisions.md) | Points where the agent's first answer was wrong and was overridden |

## Summary of how the work was directed

The agent was driven in phases with a verification gate at each one: scaffold →
ingestion and retrieval → agent layer → frontend → tests → docs. Nothing was
declared working on the strength of "the code looks right"; each phase ended with a
live run against real data.

Three habits did most of the work:

**Measure instead of asserting.** Latency, similarity thresholds and retrieval
quality were all decided from numbers produced by scripts in this repo, not from
plausible-sounding defaults. The abstention threshold (0.54) came from measuring
the gap between on-corpus and off-corpus queries.

**Treat the agent's confident output as a hypothesis.** The most serious bug in the
project — the grounding gate keyed on a ranking score that could not express
relevance — was written confidently and read plausibly. Only running the eval
exposed it (0/2 correct abstentions).

**Let tests find the things review misses.** Four production bugs surfaced only
once tests ran, including HTML sanitisation being broken on every call path.
