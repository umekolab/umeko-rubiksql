-- Small answer-hint snapshots; full facts remain available on panel open.
CREATE TABLE IF NOT EXISTS run_diagnosis_hints (
  run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
  facts_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS request_baseline_run_diagnosis ON request_baseline_history
  (sink,model,endpoint,ended_epoch DESC,request_id DESC,owner ASC) WHERE successful=1;
CREATE INDEX IF NOT EXISTS run_diagnosis_typical ON runs
  (baseline_sources(scope_json),started_at DESC,id DESC) WHERE status='done' AND elapsed_ms IS NOT NULL;
CREATE INDEX IF NOT EXISTS run_diagnosis_source ON runs
  (baseline_sources(scope_json),finished_at DESC,id DESC) WHERE status='done';
CREATE INDEX IF NOT EXISTS run_diagnosis_sql ON run_events
  (json_extract(payload_json,'$.source_id'),at DESC,run_id DESC,seq DESC)
  WHERE type='fact.sql' AND COALESCE(json_extract(payload_json,'$.rejected'),0)=0
    AND COALESCE(json_extract(payload_json,'$.reused'),0)=0;
