-- 检索模型测试选出的调用格式（EmbeddingWire 的 JSON）；为空时运行期第一次调用先探测
ALTER TABLE embedding_models ADD COLUMN wire_json TEXT;
