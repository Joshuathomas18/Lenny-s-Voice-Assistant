-- 001_init.sql — corpus, chat and artifact schema.
--
-- Design notes:
--  * chunks carry speaker + ts_start so a citation can deep-link to the moment
--    in the episode. Citation identity is therefore structural, not narrative.
--  * `tsv` is a stored generated column: Postgres keeps the lexical index in
--    sync on write, so ingestion cannot forget to update it.
--  * The embedding column is added by 002 (its dimension is configuration).

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ── Corpus ──────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS documents (
    id            BIGSERIAL PRIMARY KEY,
    source_type   TEXT        NOT NULL CHECK (source_type IN ('podcast', 'newsletter')),
    slug          TEXT        NOT NULL,
    title         TEXT        NOT NULL,
    guest         TEXT,
    published_on  DATE,
    post_url      TEXT,
    description   TEXT,
    word_count    INTEGER,
    content_hash  TEXT        NOT NULL,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source_type, slug)
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT      NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal      INTEGER     NOT NULL,
    speaker      TEXT,
    ts_start     TEXT,                      -- "HH:MM:SS" as printed in the source
    ts_start_sec INTEGER,                   -- parsed, for deep-link building
    ts_end       TEXT,
    text         TEXT        NOT NULL,
    token_count  INTEGER     NOT NULL DEFAULT 0,
    tsv          TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (document_id, ordinal)
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx     ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_doc_idx     ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_trgm_idx    ON chunks USING GIN (text gin_trgm_ops);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    id             BIGSERIAL PRIMARY KEY,
    started_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at    TIMESTAMPTZ,
    status         TEXT        NOT NULL DEFAULT 'running'
                   CHECK (status IN ('running', 'succeeded', 'failed')),
    docs_seen      INTEGER     NOT NULL DEFAULT 0,
    docs_added     INTEGER     NOT NULL DEFAULT 0,
    docs_updated   INTEGER     NOT NULL DEFAULT 0,
    docs_skipped   INTEGER     NOT NULL DEFAULT 0,
    chunks_written INTEGER     NOT NULL DEFAULT 0,
    embed_model    TEXT,
    error          TEXT
);

-- ── Chat ────────────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS sessions (
    id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    title      TEXT        NOT NULL DEFAULT 'New chat',
    user_label TEXT,                        -- lightweight user metadata; no auth in scope
    provider   TEXT,
    model      TEXT,
    metadata   JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS sessions_updated_idx ON sessions (updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id            BIGSERIAL   PRIMARY KEY,
    session_id    UUID        NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role          TEXT        NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content       TEXT        NOT NULL,
    skill         TEXT,                      -- which skill produced it
    grounded      BOOLEAN,                   -- false => explicit abstention
    provider      TEXT,
    model         TEXT,
    runtime       TEXT,
    prompt_tokens INTEGER,
    output_tokens INTEGER,
    latency_ms    INTEGER,
    metadata      JSONB       NOT NULL DEFAULT '{}'::jsonb,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS messages_session_idx ON messages (session_id, id);

-- Citations are rows, not prose: each one points at the chunk it came from.
CREATE TABLE IF NOT EXISTS citations (
    id          BIGSERIAL PRIMARY KEY,
    message_id  BIGINT    NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    chunk_id    BIGINT    REFERENCES chunks(id) ON DELETE SET NULL,
    document_id BIGINT    REFERENCES documents(id) ON DELETE SET NULL,
    marker      TEXT      NOT NULL,          -- "S1", as rendered in the answer
    title       TEXT      NOT NULL,
    guest       TEXT,
    speaker     TEXT,
    ts_start    TEXT,
    source_url  TEXT,                        -- post_url, deep-linked when possible
    score       DOUBLE PRECISION,
    rank        INTEGER
);

CREATE INDEX IF NOT EXISTS citations_message_idx ON citations (message_id);

-- ── Artifacts ───────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS artifacts (
    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id  UUID        NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    message_id  BIGINT      REFERENCES messages(id) ON DELETE SET NULL,
    kind        TEXT        NOT NULL CHECK (kind IN ('markdown', 'html', 'essay')),
    title       TEXT        NOT NULL,
    content     TEXT        NOT NULL,
    version     INTEGER     NOT NULL DEFAULT 1,
    word_count  INTEGER,
    sanitized   BOOLEAN     NOT NULL DEFAULT false,
    scrub_notes JSONB       NOT NULL DEFAULT '[]'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS artifacts_session_idx ON artifacts (session_id, created_at DESC);
