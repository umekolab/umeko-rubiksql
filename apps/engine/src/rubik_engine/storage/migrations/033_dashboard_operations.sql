CREATE TABLE dashboard_operations (
 id TEXT PRIMARY KEY, owner_key TEXT NOT NULL, conversation_id TEXT,
 message_id TEXT, kind TEXT NOT NULL, status TEXT NOT NULL,
 request_json TEXT NOT NULL, history_json TEXT, created_at TEXT NOT NULL,
 finished_at TEXT
);
CREATE INDEX dashboard_operations_history ON dashboard_operations(owner_key, conversation_id, created_at);
CREATE TABLE dashboard_operation_events (
 operation_id TEXT NOT NULL REFERENCES dashboard_operations(id), seq INTEGER NOT NULL,
 at TEXT NOT NULL, type TEXT NOT NULL, payload_json TEXT NOT NULL,
 event_at TEXT, operation_kind TEXT NOT NULL, PRIMARY KEY(operation_id, seq)
);
