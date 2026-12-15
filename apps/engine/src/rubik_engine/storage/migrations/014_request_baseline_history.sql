-- A queryable projection of retained observations, not a retention policy.
-- Shallow merges preserve sparse updates, explicit nulls and legacy sink order.
CREATE TABLE IF NOT EXISTS request_baseline_history (
  sink INTEGER NOT NULL, owner TEXT NOT NULL, request_id NOT NULL,
  owner_order TEXT NOT NULL, position INTEGER NOT NULL, payload_json TEXT NOT NULL,
  kind GENERATED ALWAYS AS (baseline_kind(payload_json)) STORED,
  model GENERATED ALWAYS AS (json_extract(payload_json,'$.model')) STORED,
  endpoint GENERATED ALWAYS AS (json_extract(payload_json,'$.endpoint')) STORED,
  timing_version GENERATED ALWAYS AS (json_extract(payload_json,'$.timing_version')) STORED,
  batch_size GENERATED ALWAYS AS (json_extract(payload_json,'$.batch_size')) STORED,
  expected_dimension GENERATED ALWAYS AS (json_extract(payload_json,'$.expected_dimension')) STORED,
  actual_dimension GENERATED ALWAYS AS (json_extract(payload_json,'$.actual_dimension')) STORED,
  wire GENERATED ALWAYS AS (json_extract(payload_json,'$.wire')) STORED,
  ended_epoch REAL GENERATED ALWAYS AS (baseline_epoch(json_extract(payload_json,'$.ended_at'))) STORED,
  successful INTEGER GENERATED ALWAYS AS (
    json_type(payload_json,'$.completed')='true' AND
    json_extract(payload_json,'$.http_status')>=200 AND
    json_extract(payload_json,'$.http_status')<300) STORED,
  PRIMARY KEY(sink,owner,request_id)
);
CREATE INDEX IF NOT EXISTS request_baseline_chat ON request_baseline_history
  (kind,model,endpoint,timing_version,ended_epoch DESC,request_id DESC) WHERE successful=1;
CREATE INDEX IF NOT EXISTS request_baseline_embedding ON request_baseline_history
  (kind,model,endpoint,timing_version,batch_size,expected_dimension,actual_dimension,wire,ended_epoch DESC,request_id DESC)
  WHERE successful=1;
CREATE INDEX IF NOT EXISTS request_baseline_duplicates ON request_baseline_history
  (request_id,sink DESC,owner_order DESC,position DESC) WHERE successful=1;
CREATE INDEX IF NOT EXISTS run_request_identity ON run_events
  (run_id,json_extract(payload_json,'$.id'),seq) WHERE type='fact.model_request';
CREATE INDEX IF NOT EXISTS job_request_identity ON job_events
  (job_id,json_extract(payload_json,'$.id'),seq) WHERE level='fact'
  AND json_extract(payload_json,'$.code') IN ('fact.model_request','fact.embedding_request');

-- Initial backfill also handles observations written before this migration.
INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 0,run_id,json_extract(payload_json,'$.id'),run_id,min(seq),baseline_merge(payload_json,'chat')
  FROM (SELECT * FROM run_events WHERE type='fact.model_request' ORDER BY run_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY run_id,json_extract(payload_json,'$.id');
CREATE TRIGGER IF NOT EXISTS run_events_baseline_insert AFTER INSERT ON run_events
BEGIN
  DELETE FROM request_baseline_history WHERE sink=0 AND owner=NEW.run_id
    AND request_id=json_extract(NEW.payload_json,'$.id');
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 0,run_id,json_extract(payload_json,'$.id'),run_id,min(seq),baseline_merge(payload_json,'chat')
  FROM (SELECT * FROM run_events WHERE type='fact.model_request' AND run_id=NEW.run_id AND json_extract(payload_json,'$.id')=json_extract(NEW.payload_json,'$.id') ORDER BY run_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY run_id,json_extract(payload_json,'$.id');
END;
CREATE TRIGGER IF NOT EXISTS run_events_baseline_delete AFTER DELETE ON run_events
BEGIN
  DELETE FROM request_baseline_history WHERE sink=0 AND owner=OLD.run_id
    AND request_id=json_extract(OLD.payload_json,'$.id');
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 0,run_id,json_extract(payload_json,'$.id'),run_id,min(seq),baseline_merge(payload_json,'chat')
  FROM (SELECT * FROM run_events WHERE type='fact.model_request' AND run_id=OLD.run_id AND json_extract(payload_json,'$.id')=json_extract(OLD.payload_json,'$.id') ORDER BY run_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY run_id,json_extract(payload_json,'$.id');
END;
CREATE TRIGGER IF NOT EXISTS run_events_baseline_update AFTER UPDATE ON run_events
BEGIN
  DELETE FROM request_baseline_history WHERE sink=0 AND owner=OLD.run_id
    AND request_id=json_extract(OLD.payload_json,'$.id');
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 0,run_id,json_extract(payload_json,'$.id'),run_id,min(seq),baseline_merge(payload_json,'chat')
  FROM (SELECT * FROM run_events WHERE type='fact.model_request' AND run_id=OLD.run_id AND json_extract(payload_json,'$.id')=json_extract(OLD.payload_json,'$.id') ORDER BY run_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY run_id,json_extract(payload_json,'$.id');
  DELETE FROM request_baseline_history WHERE sink=0 AND owner=NEW.run_id
    AND request_id=json_extract(NEW.payload_json,'$.id');
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 0,run_id,json_extract(payload_json,'$.id'),run_id,min(seq),baseline_merge(payload_json,'chat')
  FROM (SELECT * FROM run_events WHERE type='fact.model_request' AND run_id=NEW.run_id AND json_extract(payload_json,'$.id')=json_extract(NEW.payload_json,'$.id') ORDER BY run_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY run_id,json_extract(payload_json,'$.id');
END;
-- Initial backfill also handles observations written before this migration.
INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 1,job_id,json_extract(payload_json,'$.id'),job_id,min(seq),baseline_merge(payload_json,CASE json_extract(payload_json,'$.code') WHEN 'fact.embedding_request' THEN 'embedding' ELSE 'chat' END)
  FROM (SELECT * FROM job_events WHERE level='fact' AND json_extract(payload_json,'$.code') IN ('fact.model_request','fact.embedding_request') ORDER BY job_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY job_id,json_extract(payload_json,'$.id');
CREATE TRIGGER IF NOT EXISTS job_events_baseline_insert AFTER INSERT ON job_events
BEGIN
  DELETE FROM request_baseline_history WHERE sink=1 AND owner=NEW.job_id
    AND request_id=json_extract(NEW.payload_json,'$.id');
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 1,job_id,json_extract(payload_json,'$.id'),job_id,min(seq),baseline_merge(payload_json,CASE json_extract(payload_json,'$.code') WHEN 'fact.embedding_request' THEN 'embedding' ELSE 'chat' END)
  FROM (SELECT * FROM job_events WHERE level='fact' AND json_extract(payload_json,'$.code') IN ('fact.model_request','fact.embedding_request') AND job_id=NEW.job_id AND json_extract(payload_json,'$.id')=json_extract(NEW.payload_json,'$.id') ORDER BY job_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY job_id,json_extract(payload_json,'$.id');
END;
CREATE TRIGGER IF NOT EXISTS job_events_baseline_delete AFTER DELETE ON job_events
BEGIN
  DELETE FROM request_baseline_history WHERE sink=1 AND owner=OLD.job_id
    AND request_id=json_extract(OLD.payload_json,'$.id');
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 1,job_id,json_extract(payload_json,'$.id'),job_id,min(seq),baseline_merge(payload_json,CASE json_extract(payload_json,'$.code') WHEN 'fact.embedding_request' THEN 'embedding' ELSE 'chat' END)
  FROM (SELECT * FROM job_events WHERE level='fact' AND json_extract(payload_json,'$.code') IN ('fact.model_request','fact.embedding_request') AND job_id=OLD.job_id AND json_extract(payload_json,'$.id')=json_extract(OLD.payload_json,'$.id') ORDER BY job_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY job_id,json_extract(payload_json,'$.id');
END;
CREATE TRIGGER IF NOT EXISTS job_events_baseline_update AFTER UPDATE ON job_events
BEGIN
  DELETE FROM request_baseline_history WHERE sink=1 AND owner=OLD.job_id
    AND request_id=json_extract(OLD.payload_json,'$.id');
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 1,job_id,json_extract(payload_json,'$.id'),job_id,min(seq),baseline_merge(payload_json,CASE json_extract(payload_json,'$.code') WHEN 'fact.embedding_request' THEN 'embedding' ELSE 'chat' END)
  FROM (SELECT * FROM job_events WHERE level='fact' AND json_extract(payload_json,'$.code') IN ('fact.model_request','fact.embedding_request') AND job_id=OLD.job_id AND json_extract(payload_json,'$.id')=json_extract(OLD.payload_json,'$.id') ORDER BY job_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY job_id,json_extract(payload_json,'$.id');
  DELETE FROM request_baseline_history WHERE sink=1 AND owner=NEW.job_id
    AND request_id=json_extract(NEW.payload_json,'$.id');
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 1,job_id,json_extract(payload_json,'$.id'),job_id,min(seq),baseline_merge(payload_json,CASE json_extract(payload_json,'$.code') WHEN 'fact.embedding_request' THEN 'embedding' ELSE 'chat' END)
  FROM (SELECT * FROM job_events WHERE level='fact' AND json_extract(payload_json,'$.code') IN ('fact.model_request','fact.embedding_request') AND job_id=NEW.job_id AND json_extract(payload_json,'$.id')=json_extract(NEW.payload_json,'$.id') ORDER BY job_id,seq)
  WHERE json_extract(payload_json,'$.id') IS NOT NULL AND json_extract(payload_json,'$.id') != '' AND json_extract(payload_json,'$.id') != 0
  GROUP BY job_id,json_extract(payload_json,'$.id');
END;

INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 2,a.id,json_extract(j.value,'$.id'),printf('%020d',a.rowid),min(CAST(j.key AS INTEGER)),baseline_last(j.value,NULL)
  FROM admin_diagnoses a,json_each(a.facts_json,'$.model_requests') j
  WHERE json_extract(j.value,'$.id') IS NOT NULL AND json_extract(j.value,'$.id') != ''
    AND json_extract(j.value,'$.id') != 0
  GROUP BY a.id,json_extract(j.value,'$.id');
CREATE TRIGGER IF NOT EXISTS admin_diagnoses_baseline_insert AFTER INSERT ON admin_diagnoses
BEGIN
  DELETE FROM request_baseline_history WHERE sink=2 AND owner=NEW.id;
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 2,a.id,json_extract(j.value,'$.id'),printf('%020d',a.rowid),min(CAST(j.key AS INTEGER)),baseline_last(j.value,NULL)
  FROM admin_diagnoses a,json_each(a.facts_json,'$.model_requests') j
  WHERE json_extract(j.value,'$.id') IS NOT NULL AND json_extract(j.value,'$.id') != ''
    AND json_extract(j.value,'$.id') != 0 AND a.id=NEW.id
  GROUP BY a.id,json_extract(j.value,'$.id');
END;
CREATE TRIGGER IF NOT EXISTS admin_diagnoses_baseline_delete AFTER DELETE ON admin_diagnoses
BEGIN
  DELETE FROM request_baseline_history WHERE sink=2 AND owner=OLD.id;
  
END;
CREATE TRIGGER IF NOT EXISTS admin_diagnoses_baseline_update AFTER UPDATE ON admin_diagnoses
BEGIN
  DELETE FROM request_baseline_history WHERE sink=2 AND owner=OLD.id;
  DELETE FROM request_baseline_history WHERE sink=2 AND owner=NEW.id;
  INSERT OR REPLACE INTO request_baseline_history(sink,owner,request_id,owner_order,position,payload_json)
  SELECT 2,a.id,json_extract(j.value,'$.id'),printf('%020d',a.rowid),min(CAST(j.key AS INTEGER)),baseline_last(j.value,NULL)
  FROM admin_diagnoses a,json_each(a.facts_json,'$.model_requests') j
  WHERE json_extract(j.value,'$.id') IS NOT NULL AND json_extract(j.value,'$.id') != ''
    AND json_extract(j.value,'$.id') != 0 AND a.id=NEW.id
  GROUP BY a.id,json_extract(j.value,'$.id');
END;

