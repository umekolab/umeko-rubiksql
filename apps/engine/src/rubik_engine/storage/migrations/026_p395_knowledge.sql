-- Exact served tool text belongs to the call, rather than each returned record.
CREATE TABLE IF NOT EXISTS run_knowledge_text(
  run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  ref TEXT NOT NULL,
  rendered_text TEXT NOT NULL,
  PRIMARY KEY(run_id, ref)
);
