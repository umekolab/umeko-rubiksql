-- 对话模型测试 / 首次调用选出的调用格式（ChatWire 的 JSON）；为空时运行期第一次调用先探测
ALTER TABLE chat_models ADD COLUMN wire_json TEXT;
