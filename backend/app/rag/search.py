"""Hybrid retrieval: Postgres full-text + pgvector, fused by Reciprocal Rank Fusion.

Why both. Lexical search nails the things this corpus is full of — product jargon,
company names, a guest's surname, "PMF", "activation rate". Vector search catches
the paraphrase — "how do I know when to hire a PM" against a passage that never
uses those words. Either alone loses a category of question.

Why RRF rather than a weighted score blend: `ts_rank_cd` and cosine distance are
not on comparable scales, so any fixed weighting is a fudge that needs retuning
whenever the embedding model changes. RRF only uses *rank*, so it is scale-free:

    score(chunk) = Σ_lists 1 / (RRF_K + rank_in_list)

Consequences worth knowing when reading `RETRIEVAL_MIN_SCORE`: with RRF_K=60, a
chunk ranked #1 in one list alone scores 1/61 ≈ 0.0164, and #1 in both scores
≈ 0.0328. The 0.015 default therefore means "must be at or near the top of at
least one strategy" — anything weaker is treated as no evidence, and the skill
abstains.

Degradation: if the embedding provider is unavailable, this runs lexical-only and
labels the result, instead of failing the request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings, get_settings
from app.core.logging import Timer, get_logger
from app.db import pool as db
from app.llm.factory import build_embedding_provider

log = get_logger("search")


@dataclass(slots=True)
class SearchHit:
    chunk_id: int
    document_id: int
    text: str
    title: str
    source_type: str
    guest: str | None
    speaker: str | None
    ts_start: str | None
    post_url: str | None
    published_on: str | None
    score: float
    rank: int
    matched_by: list[str] = field(default_factory=list)
    # Absolute cosine similarity to the query (None when embeddings are absent).
    # This, not the RRF score, is what decides whether we are grounded.
    similarity: float | None = None

    @property
    def source_label(self) -> str:
        """Short human attribution, e.g. 'Adam Mosseri — 00:12:30'."""
        bits = [self.guest or self.title]
        if self.ts_start:
            bits.append(self.ts_start)
        return " — ".join(b for b in bits if b)

    def as_citation(self, marker: str) -> dict[str, Any]:
        return {
            "marker": marker,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "title": self.title,
            "guest": self.guest,
            "speaker": self.speaker,
            "ts_start": self.ts_start,
            "source_url": self.post_url,
            "source_type": self.source_type,
            "score": round(self.score, 6),
            "rank": self.rank,
        }


@dataclass(slots=True)
class SearchResult:
    hits: list[SearchHit]
    strategies: list[str]
    top_score: float
    grounded: bool
    query: str
    max_similarity: float | None = None
    lexical_hits: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.hits


# Lexical CTE is always present; the vector CTE is spliced in only when we have
# a query embedding, so a dead embedding provider cannot break retrieval.
_SQL = """
WITH lex AS (
    SELECT c.id,
           row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q.query) DESC, c.id) AS rnk
      FROM chunks c,
           websearch_to_tsquery('english', $1) AS q(query)
     WHERE c.tsv @@ q.query
     LIMIT $2
)
{vec_cte}
, unioned AS (
    SELECT id, rnk, 'lexical' AS strategy FROM lex
    {vec_union}
)
, fused AS (
    SELECT id,
           SUM(1.0 / ($3 + rnk))            AS score,
           array_agg(DISTINCT strategy)      AS matched_by
      FROM unioned
     GROUP BY id
)
SELECT f.id            AS chunk_id,
       f.score,
       f.matched_by,
       {sim_expr}      AS similarity,
       c.text, c.speaker, c.ts_start,
       d.id            AS document_id,
       d.title, d.guest, d.post_url, d.source_type, d.published_on
  FROM fused f
  JOIN chunks c    ON c.id = f.id
  JOIN documents d ON d.id = c.document_id
 ORDER BY f.score DESC, f.id
 LIMIT $4
"""

_VEC_CTE = """
, vec AS (
    SELECT c.id,
           row_number() OVER (ORDER BY c.embedding <=> $5, c.id) AS rnk
      FROM chunks c
     WHERE c.embedding IS NOT NULL
     LIMIT $2
)
"""

_VEC_UNION = "UNION ALL SELECT id, rnk, 'vector' AS strategy FROM vec"


async def hybrid_search(
    query: str,
    *,
    settings: Settings | None = None,
    top_k: int | None = None,
    candidates: int | None = None,
) -> SearchResult:
    settings = settings or get_settings()
    top_k = top_k or settings.retrieval_top_k
    candidates = candidates or settings.retrieval_candidates
    query = (query or "").strip()

    if not query:
        return SearchResult([], [], 0.0, False, query)

    strategies = ["lexical"]
    embedding: list[float] | None = None
    try:
        embedding = await build_embedding_provider(settings).embed_one(query)
        strategies.append("vector")
    except Exception as exc:
        # Explicitly a degradation, not a failure: say so and carry on.
        log.warning("search.vector_unavailable", error=str(exc), fallback="lexical_only")

    sql = _SQL.format(
        vec_cte=_VEC_CTE if embedding else "",
        vec_union=_VEC_UNION if embedding else "",
        # pgvector's <=> is cosine *distance*; similarity is 1 - distance.
        sim_expr="1 - (c.embedding <=> $5)" if embedding else "NULL::float8",
    )
    args: list[Any] = [query, candidates, settings.rrf_k, top_k]
    if embedding:
        args.append(embedding)

    pool = await db.get_pool()
    with Timer("retrieve", log, query=query[:80], strategies=",".join(strategies)) as t:
        rows = await pool.fetch(sql, *args)
        t.add(hits=len(rows))

    hits = [
        SearchHit(
            chunk_id=r["chunk_id"],
            document_id=r["document_id"],
            text=r["text"],
            title=r["title"],
            source_type=r["source_type"],
            guest=r["guest"],
            speaker=r["speaker"],
            ts_start=r["ts_start"],
            post_url=r["post_url"],
            published_on=r["published_on"].isoformat() if r["published_on"] else None,
            score=float(r["score"]),
            rank=i + 1,
            matched_by=list(r["matched_by"] or []),
            similarity=float(r["similarity"]) if r["similarity"] is not None else None,
        )
        for i, r in enumerate(rows)
    ]

    top_score = hits[0].score if hits else 0.0
    sims = [h.similarity for h in hits if h.similarity is not None]
    max_similarity = max(sims) if sims else None
    lexical_hits = sum(1 for h in hits if "lexical" in h.matched_by)

    grounded = _is_grounded(
        hits=hits,
        max_similarity=max_similarity,
        lexical_hits=lexical_hits,
        settings=settings,
    )

    if not grounded:
        log.info(
            "search.not_grounded",
            query=query[:80],
            top_score=round(top_score, 6),
            max_similarity=round(max_similarity, 4) if max_similarity is not None else None,
            min_similarity=settings.retrieval_min_similarity,
            lexical_hits=lexical_hits,
            hits=len(hits),
            outcome="will_abstain",
        )

    return SearchResult(
        hits=hits,
        strategies=strategies,
        top_score=top_score,
        grounded=grounded,
        query=query,
        max_similarity=max_similarity,
        lexical_hits=lexical_hits,
    )


def _is_grounded(
    *,
    hits: list[SearchHit],
    max_similarity: float | None,
    lexical_hits: int,
    settings: Settings,
) -> bool:
    """Decide whether the corpus actually supports an answer.

    The RRF score cannot make this call. Vector search returns the nearest
    neighbours of *any* query, so its best hit always lands at rank 1 and always
    scores 1/(RRF_K+1) — an off-topic question and a perfect question produce an
    identical fused score. Ranking and relevance are different questions.

    So grounding is gated on absolute signals instead:

    * cosine similarity of the best semantic match clears
      `RETRIEVAL_MIN_SIMILARITY`, or
    * the lexical index matched at all. `websearch_to_tsquery` ANDs its terms, so
      a match means every content word in the question appears in that chunk —
      strong evidence on its own, and it rescues exact-phrase questions whose
      embedding happens to sit far away.

    Without embeddings we fall back to lexical-only, which is stricter, not
    looser: no match means no answer.
    """
    if not hits:
        return False
    if max_similarity is None:
        return lexical_hits > 0
    return max_similarity >= settings.retrieval_min_similarity or lexical_hits > 0


def build_context_block(hits: list[SearchHit], *, max_chars: int = 8000) -> tuple[str, list[dict]]:
    """Render hits as a numbered context block plus the matching citation rows.

    The markers handed to the model (`[S1]`, `[S2]`) map 1:1 onto citation rows
    built from the same list, so a citation the UI shows always corresponds to a
    chunk that was actually retrieved. The model chooses which markers to use in
    its prose; it cannot invent the sources behind them.
    """
    parts: list[str] = []
    citations: list[dict] = []
    used = 0

    for i, hit in enumerate(hits, start=1):
        marker = f"S{i}"
        header = f"[{marker}] {hit.title}"
        if hit.guest:
            header += f" (guest: {hit.guest})"
        if hit.speaker and hit.ts_start:
            header += f" — {hit.speaker} at {hit.ts_start}"
        block = f"{header}\n{hit.text}"

        if used + len(block) > max_chars and parts:
            break

        parts.append(block)
        citations.append(hit.as_citation(marker))
        used += len(block)

    return "\n\n---\n\n".join(parts), citations
