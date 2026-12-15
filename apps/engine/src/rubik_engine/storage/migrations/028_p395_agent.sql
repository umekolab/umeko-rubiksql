-- Agent conversations keep their existing parent/scope row. Large immutable
-- history entries are written once, independently of later progress updates.
CREATE TABLE diagnosis_agent_items (
    conversation_id TEXT NOT NULL,
    collection TEXT NOT NULL,
    item_key TEXT NOT NULL,
    position INTEGER NOT NULL,
    record_json TEXT NOT NULL,
    PRIMARY KEY (conversation_id, collection, item_key)
);
