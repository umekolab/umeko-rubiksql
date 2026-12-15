-- 连接状态（0918-003）：最近一次成功 / 失败 / 体检，被动观测的结果，重启后仍在
ALTER TABLE sources ADD COLUMN link_json TEXT;
