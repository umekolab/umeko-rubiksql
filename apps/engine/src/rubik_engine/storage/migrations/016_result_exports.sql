ALTER TABLE frames ADD COLUMN result_meta_json TEXT;
CREATE TABLE IF NOT EXISTS result_exports(
  export_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  frame_id TEXT NOT NULL, source_id TEXT NOT NULL, status TEXT NOT NULL,
  rows_written INTEGER NOT NULL DEFAULT 0, row_count INTEGER, error TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, expires_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS result_exports_frame ON result_exports(run_id,frame_id);
