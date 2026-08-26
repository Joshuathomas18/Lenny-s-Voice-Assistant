-- 002_embeddings.sql — the vector column.
--
-- `${EMBEDDING_DIM}` is substituted by the migration runner from settings,
-- because the dimension is configuration (768 for nomic-embed-text, 1536 for
-- text-embedding-3-small). Startup verifies the live column matches the
-- configured value and refuses to serve on a mismatch rather than failing
-- later inside an insert.
--
-- HNSW over ivfflat: better recall at these corpus sizes and it needs no
-- training pass, so a cold empty index behaves the same as a warm one.

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS embedding vector(${EMBEDDING_DIM});

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
