CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS chat_models(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, model TEXT NOT NULL, base_url TEXT NOT NULL,
  api_key_enc TEXT, extra_body_json TEXT NOT NULL DEFAULT '', is_default INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS chat_models_default ON chat_models(is_default) WHERE is_default = 1;

CREATE TABLE IF NOT EXISTS embedding_models(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, model TEXT NOT NULL, base_url TEXT NOT NULL,
  api_key_enc TEXT, dimension INTEGER NOT NULL, is_active INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS embedding_models_active ON embedding_models(is_active) WHERE is_active = 1;

CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS sources(
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id), name TEXT NOT NULL, kind TEXT NOT NULL,
  conn_enc TEXT NOT NULL, options_json TEXT NOT NULL, status TEXT NOT NULL, active_version INTEGER,
  table_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS sources_project ON sources(project_id);

CREATE TABLE IF NOT EXISTS knowledge_versions(
  source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE, version INTEGER NOT NULL,
  built_at TEXT, embedding_model_id TEXT, dimension INTEGER, table_count INTEGER NOT NULL DEFAULT 0,
  state TEXT NOT NULL, error TEXT, PRIMARY KEY(source_id, version));

CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, target_id TEXT, status TEXT NOT NULL, phase TEXT NOT NULL DEFAULT 'queued',
  progress INTEGER NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT '', error TEXT,
  created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created_at);
CREATE TABLE IF NOT EXISTS job_events(
  job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE, seq INTEGER NOT NULL, at TEXT NOT NULL,
  level TEXT NOT NULL, phase TEXT NOT NULL, message TEXT NOT NULL, payload_json TEXT, PRIMARY KEY(job_id, seq));

CREATE TABLE IF NOT EXISTS runs(
  id TEXT PRIMARY KEY, project_id TEXT NOT NULL, scope_json TEXT NOT NULL, chat_model_id TEXT NOT NULL,
  question TEXT NOT NULL, history_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL,
  started_at TEXT, finished_at TEXT, error TEXT, served_model TEXT, elapsed_ms INTEGER,
  token_usage_json TEXT, clarification_json TEXT, transcript_json TEXT, parent_run_id TEXT, client_ref TEXT,
  prompt_version TEXT);
CREATE INDEX IF NOT EXISTS runs_status ON runs(status, created_at);
CREATE TABLE IF NOT EXISTS run_events(
  run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, seq INTEGER NOT NULL, at TEXT NOT NULL,
  type TEXT NOT NULL, payload_json TEXT NOT NULL, PRIMARY KEY(run_id, seq));
CREATE TABLE IF NOT EXISTS frames(
  run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE, frame_id TEXT NOT NULL, source_id TEXT NOT NULL,
  sql TEXT NOT NULL, columns_json TEXT NOT NULL, rows_json TEXT NOT NULL, row_count INTEGER NOT NULL,
  truncated INTEGER NOT NULL DEFAULT 0, elapsed_ms INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
  PRIMARY KEY(run_id, frame_id));
