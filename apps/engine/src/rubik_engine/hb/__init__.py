"""与 HeavenBase 的唯一接触面。TLS 配置可以独立加载。"""

from importlib import import_module

_MODULES = {
    "context": ("ensure_context",),
    "entities": ("KNOWLEDGE_SCHEMA_VERSION", "EntitySet", "entity_set"),
    "llm": ("ChatChunk", "ChatClient", "EmbeddingClient", "LLMSpec"),
    "workspace": ("KnowledgeWorkspace", "open_workspace"),
}
_EXPORTS = {name: module for module, names in _MODULES.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
