-- Independent answer explanation snapshots intentionally outlive run detail cleanup.
-- No foreign key: deleting a run or its events must not cascade into this record.
CREATE TABLE IF NOT EXISTS reasoning_chains(
  run_id TEXT PRIMARY KEY,
  version INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  snapshot_json TEXT NOT NULL,
  chain_json TEXT
);
