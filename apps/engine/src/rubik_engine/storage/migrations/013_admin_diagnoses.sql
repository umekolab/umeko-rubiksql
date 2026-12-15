CREATE TABLE IF NOT EXISTS admin_diagnoses (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  subject_id TEXT,
  source_id TEXT,
  started_at TEXT NOT NULL,
  ended_at TEXT NOT NULL,
  facts_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS admin_diagnoses_subject ON admin_diagnoses(kind,subject_id,started_at);
CREATE TABLE IF NOT EXISTS admin_diagnosis_model_requests (
  id TEXT PRIMARY KEY,
  exchange_id TEXT NOT NULL,
  diagnosis_id TEXT,
  record_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS admin_diagnosis_exchanges (
  id TEXT PRIMARY KEY,
  diagnosis_id TEXT,
  created_at TEXT NOT NULL,
  ended_at TEXT,
  status TEXT NOT NULL
);
