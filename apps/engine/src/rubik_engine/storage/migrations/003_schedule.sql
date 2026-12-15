-- 自动重建计划（每个数据源一份 JSON：mode / time / weekday）与最近一次自动触发的结果（JSON）
ALTER TABLE sources ADD COLUMN schedule_json TEXT NOT NULL DEFAULT '';
ALTER TABLE sources ADD COLUMN schedule_note_json TEXT NOT NULL DEFAULT '';
-- 任务与版本由谁触发：manual（管理员手动）/ schedule（自动重建计划）/ embedding（切换检索模型）
ALTER TABLE jobs ADD COLUMN triggered_by TEXT NOT NULL DEFAULT 'manual';
ALTER TABLE knowledge_versions ADD COLUMN triggered_by TEXT NOT NULL DEFAULT 'manual';
-- 一次问答钉住的知识库版本 {source_id: version}；续跑沿用父 run 的
ALTER TABLE runs ADD COLUMN knowledge_json TEXT;
