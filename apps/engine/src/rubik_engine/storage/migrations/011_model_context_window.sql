ALTER TABLE chat_models ADD COLUMN context_window_tokens INTEGER CHECK (context_window_tokens > 0);
