-- 保存前检查也属于已接收的操作；不能让查询把仍在执行的提交当成未送达。
CREATE TABLE public_knowledge_receipts(
  operation_id TEXT PRIMARY KEY,
  source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  kind TEXT NOT NULL,
  request_json TEXT NOT NULL,
  response_json TEXT,
  created_at TEXT NOT NULL
);
