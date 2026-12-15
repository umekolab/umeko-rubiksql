-- 构建过程的可观测性：最后活动时间与活动文本（心跳、停滞判定用）、停滞标记、失败分类与建议
ALTER TABLE jobs ADD COLUMN last_activity_at TEXT;
ALTER TABLE jobs ADD COLUMN activity TEXT;
ALTER TABLE jobs ADD COLUMN stalled INTEGER NOT NULL DEFAULT 0;
ALTER TABLE jobs ADD COLUMN error_code TEXT;
ALTER TABLE jobs ADD COLUMN hint TEXT;
