-- 问答辅助配置（新会话推荐问题、回答后追问）：项目一份、数据源一份，JSON 存放，缺省 ''
ALTER TABLE projects ADD COLUMN assist_json TEXT NOT NULL DEFAULT '';
ALTER TABLE sources ADD COLUMN assist_json TEXT NOT NULL DEFAULT '';
