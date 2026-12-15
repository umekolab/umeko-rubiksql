ALTER TABLE chat_models ADD COLUMN fallback_enabled INTEGER NOT NULL DEFAULT 0;
ALTER TABLE chat_models ADD COLUMN fallback_ids_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE embedding_models ADD COLUMN fallback_enabled INTEGER NOT NULL DEFAULT 0;
ALTER TABLE embedding_models ADD COLUMN fallback_ids_json TEXT NOT NULL DEFAULT '[]';
