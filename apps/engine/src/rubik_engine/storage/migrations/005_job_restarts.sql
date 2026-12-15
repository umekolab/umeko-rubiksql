-- 服务重启时被打断的任务自动重新发起：记录已自动重发的次数，超过上限才标失败
ALTER TABLE jobs ADD COLUMN restarts INTEGER NOT NULL DEFAULT 0;
