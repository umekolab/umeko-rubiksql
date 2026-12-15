ALTER TABLE sources ADD COLUMN applied_public_revision INTEGER NOT NULL DEFAULT 0;
CREATE TABLE public_knowledge_entries(
  source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  target TEXT NOT NULL, value TEXT, revision INTEGER NOT NULL, target_signature TEXT NOT NULL,
  PRIMARY KEY(source_id,target)
);
CREATE TABLE public_knowledge_changes(
  operation_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  revision INTEGER NOT NULL, target TEXT NOT NULL, request_json TEXT NOT NULL,
  before_text TEXT NOT NULL, after_text TEXT NOT NULL, actor TEXT NOT NULL,
  created_at TEXT NOT NULL, state TEXT NOT NULL, job_id TEXT NOT NULL,
  candidate_version INTEGER, error_json TEXT, archive_path TEXT, archive_digest TEXT, target_signature TEXT NOT NULL,
  UNIQUE(source_id,revision)
);
CREATE INDEX public_knowledge_history ON public_knowledge_changes(source_id,target,revision DESC);
