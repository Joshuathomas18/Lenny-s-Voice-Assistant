-- 003_citation_source_type.sql
--
-- `citations` denormalises enough of its source to survive the source being
-- re-ingested (chunk ids change when chunk boundaries move), but `source_type`
-- was missed, so reading a conversation back failed on a column that did not
-- exist. Caught by tests/test_persistence.py.
--
-- Denormalised deliberately: a citation should still render correctly even after
-- the underlying chunk is deleted, which is why chunk_id is ON DELETE SET NULL.

ALTER TABLE citations
    ADD COLUMN IF NOT EXISTS source_type TEXT;
