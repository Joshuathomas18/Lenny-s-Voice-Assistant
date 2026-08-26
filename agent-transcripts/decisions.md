# Decisions where the first answer was wrong

The brief evaluates judgment in directing AI-assisted work. These are the points
where the agent's initial output was plausible and wrong, and what changed it.

---

## 1. Gating grounding on a ranking score

**First answer.** Use the RRF fusion score with a `RETRIEVAL_MIN_SCORE` threshold.
Confidently written, with a docstring explaining the reasoning.

**Why it was wrong.** RRF is rank-derived. Vector search returns the nearest
neighbours of *any* query, so its best hit is always rank 1 and always scores
`1/(K+1)`. An off-topic question and a perfect question produce identical scores.
Not mistuned — structurally incapable of expressing relevance.

**What exposed it.** `eval_retrieval.py` reported abstention 0/2, with every
off-corpus query at exactly `0.01639`. The number being *identical* rather than
merely high is what gave the cause away.

**Correction.** Gate on absolute cosine similarity, threshold chosen by measuring
the separation between on- and off-corpus populations (0.574 vs 0.506 → 0.54).
Pinned with a regression test.

**Transferable lesson.** When a threshold does not separate, question whether the
signal *can* separate before tuning the number.

---

## 2. Assuming a free-form tool loop was the right agent design

**First answer.** Give the model tools and let it decide when to search — the
conventional agent shape.

**Why it was wrong here.** A 3B local model given the choice skips retrieval and
answers from memory. For a product whose entire value is provenance, the failure
mode is unacceptable, and it is silent: the answer looks fine.

**Correction.** The local runtime routes to skills that always retrieve before
generating. Deterministic, less flexible, and it makes grounding a guarantee rather
than a hope. The Claude runtime keeps the tool loop, where the model can be trusted
with the choice.

**Transferable lesson.** Agent autonomy is a capability *of the model*, not of the
architecture. Match the design to the model actually running.

---

## 3. Trusting an invented test expectation

**First answer.** An eval case expecting Geoffrey Moore for "crossing the chasm" —
a reasonable-looking association for a product podcast.

**Why it was wrong.** Moore is not in the free starter pack. When the case failed, the
tempting read was "retrieval is weak". Querying the corpus showed the expectation
was fabricated.

**Correction.** Rebuilt the eval set from guests verified present, and noted in the
file that an expectation naming someone outside the corpus tests nothing but itself.

**Transferable lesson.** A failing test is a hypothesis about the system *or* about
the test. Check which before fixing code.

---

## 4. Accepting 105-second answers as "the cost of local inference"

**First answer.** Slow but working; CPU inference is just slow.

**Why it was wrong.** The logged `prompt_tokens: 3205` showed the cost was in
*prompt processing*, not generation — a variable under our control, not a hardware
constant.

**Correction.** `top_k` 8→5 and context 12k→8k. 105s → 22.9s, measured, with
retrieval quality unchanged.

**Transferable lesson.** "Inherently slow" deserves one look at where the time
actually goes.

---

## 5. Believing a plausible error message

**Symptom.** DB tests skipped with `'NoneType' object has no attribute 'connect'`
and the fixture reported "PostgreSQL unavailable".

**Why the obvious read was wrong.** Postgres *was* up — a standalone script
connected fine. The pool is a module global; pytest-asyncio gives each test a fresh
event loop; tests inherited a pool bound to a closed loop, and asyncio surfaced it
as a missing attribute deep in the proactor.

**Correction.** An autouse fixture resetting the pool around every test. All 17
skipped tests ran.

**Transferable lesson.** When an error message and independent evidence disagree,
the message is describing a symptom several layers from the cause.

---

## 6. Letting a linter change working code

**Suggestion.** Ruff `SIM118`: replace `key in record.keys()` with `key in record`.

**Why it was wrong.** `in` on an `asyncpg.Record` tests **values**, not keys. The
"simplification" would have introduced a silent bug.

**Correction.** Kept the original with `# noqa: SIM118` and a comment explaining
why. Also configured `ruff.toml` to document why blind `except Exception` is
deliberate in the resilience paths, so future warnings mean something.

**Transferable lesson.** Automated suggestions assume standard types. Verify against
the type actually in use.

---

## 7. Reproducibility that only fails in the real environment

**First answer.** Compose mounted `./data` for the transcript cache. Looked right.

**Why it was wrong.** `DATA_DIR` resolves relative to the working directory, so host
ingest wrote to `backend/data`. The container saw an empty cache and re-downloaded
the entire corpus — invisible until Compose was actually run, where Docker DNS then
flaked and left 44 of 60 documents indexed.

**Correction.** Mount `./backend/data` so host and container share one cache.

**Transferable lesson.** Path assumptions and "works on my machine" hide in the gap
between the two environments. The only way to find them is to run the documented
path from scratch.
