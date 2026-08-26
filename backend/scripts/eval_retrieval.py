"""Retrieval quality report.

Not a benchmark — a regression guard. Each case names a question and the guest or
episode whose transcript should surface. `hit@k` is then simply: did the expected
source appear in the top k?

Two case classes matter equally:

* `expect` cases prove recall — the right episode comes back.
* `expect_abstain` cases prove restraint — off-corpus questions score below
  `RETRIEVAL_MIN_SCORE` so the assistant declines instead of improvising. A RAG
  system that never abstains is not grounded, it is just confident.

Run after any change to chunking, the embedding model, or fusion constants:

    python -m scripts.eval_retrieval
"""

from __future__ import annotations

import argparse
import asyncio
import json

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db import pool as db
from app.rag.search import hybrid_search

# Kept deliberately small and readable. Expectations are substring matches
# against title/guest, so they survive re-chunking and re-embedding.
# Expectations are checked against guests/titles actually present in the free
# starter pack — verified, not assumed. An expectation naming someone outside the
# corpus tests nothing except the test itself.
CASES: list[dict] = [
    {"q": "How does Instagram think about AI and authenticity?", "expect": "Mosseri"},
    {"q": "How do I close large enterprise deals as a founder?", "expect": "Abel"},
    {"q": "What makes a great product designer today?", "expect": "Silber"},
    {"q": "What did building the iPod and Nest teach about hardware?", "expect": "Fadell"},
    {"q": "What does the Lean Startup get right about MVPs?", "expect": "Ries"},
    # Grounded, but no single expected source — these check that we answer at all.
    {"q": "how to run evals for an AI product", "expect": None},
    {"q": "advice on pricing and packaging for B2B SaaS", "expect": None},
    {"q": "when should a startup hire its first product manager", "expect": None},
    # Off-corpus: must fall below the grounding gate and abstain.
    {"q": "What is the airspeed velocity of an unladen swallow?", "expect_abstain": True},
    {"q": "Write me a Dockerfile for a Rust web server", "expect_abstain": True},
    {"q": "What is the capital of Mongolia?", "expect_abstain": True},
    {"q": "How do I bake sourdough bread at home?", "expect_abstain": True},
]


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--json", action="store_true", help="Machine-readable output.")
    args = ap.parse_args()

    settings = get_settings()
    configure_logging("WARNING", settings.log_format)

    rows: list[dict] = []
    recall_total = recall_hits = 0
    abstain_total = abstain_ok = 0

    for case in CASES:
        result = await hybrid_search(case["q"], settings=settings, top_k=args.k)
        titles = [f"{h.title} / {h.guest or ''}" for h in result.hits]

        row: dict = {
            "query": case["q"],
            "top_score": round(result.top_score, 5),
            "similarity": round(result.max_similarity, 4)
            if result.max_similarity is not None
            else None,
            "lexical_hits": result.lexical_hits,
            "grounded": result.grounded,
            "strategies": ",".join(result.strategies),
            "top_source": titles[0] if titles else None,
        }

        if case.get("expect_abstain"):
            abstain_total += 1
            ok = not result.grounded
            abstain_ok += int(ok)
            row["expected"] = "abstain"
            row["outcome"] = "PASS" if ok else "FAIL (answered off-corpus question)"
        elif case.get("expect"):
            recall_total += 1
            needle = case["expect"].lower()
            ok = any(needle in t.lower() for t in titles)
            recall_hits += int(ok)
            row["expected"] = case["expect"]
            row["outcome"] = "PASS" if ok else f"MISS (got: {titles[:2]})"
        else:
            row["expected"] = "any grounded result"
            row["outcome"] = "PASS" if result.grounded else "FAIL (nothing retrieved)"

        rows.append(row)

    await db.close()

    summary = {
        "k": args.k,
        "recall_hit_at_k": f"{recall_hits}/{recall_total}" if recall_total else "n/a",
        "abstention_correct": f"{abstain_ok}/{abstain_total}" if abstain_total else "n/a",
        "min_similarity": settings.retrieval_min_similarity,
        "embedding_model": settings.embed_model,
    }

    if args.json:
        print(json.dumps({"summary": summary, "cases": rows}, indent=2))
    else:
        print(
            f"\nRetrieval report  (k={args.k}, embed={settings.embed_model}, "
            f"min_similarity={settings.retrieval_min_similarity})"
        )
        print("-" * 92)
        for r in rows:
            sim = f"{r['similarity']:.3f}" if r["similarity"] is not None else "  n/a"
            print(
                f"{r['outcome'][:30]:<32} sim={sim}  lex={r['lexical_hits']:<3} "
                f"{r['query'][:38]}"
            )
            if r["top_source"]:
                print(f"{'':<32} top: {r['top_source'][:56]}")
        print("-" * 92)
        print(
            f"recall hit@{args.k}: {summary['recall_hit_at_k']}   "
            f"abstention: {summary['abstention_correct']}"
        )

    failed = sum(1 for r in rows if not r["outcome"].startswith("PASS"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
