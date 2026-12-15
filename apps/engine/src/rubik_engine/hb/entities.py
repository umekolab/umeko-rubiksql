"""main knowledge entities with the product's configured embedding dimension."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from rubiksql_hb.embedding import rule_with_example
from .context import ensure_context

KNOWLEDGE_SCHEMA_VERSION = 5


@dataclass(frozen=True)
class EntitySet:
    dimension: int
    Database: type
    Table: type
    Column: type
    EnumValue: type
    Rule: type
    Example: type
    Synonym: type
    ColumnProfileVector: type

    @property
    def all(self) -> tuple[type, ...]:
        return (self.Database, self.Table, self.Column, self.EnumValue, self.Rule, self.Example, self.Synonym)

    def resolve(self, entity: type) -> type:
        return getattr(self, entity.__name__.removesuffix("Entity"))

    def bind_embedder(self, callback: Any) -> None:
        """Compatibility hook: model binding is now request-local."""

    def clear_prefetch(self) -> None:
        """The main core does not retain a mutable process-wide vector cache."""


@lru_cache(maxsize=16)
def entity_set(dimension: int) -> EntitySet:
    if not isinstance(dimension, int) or dimension <= 0:
        raise ValueError("embedding dimension must be positive")
    ensure_context()
    from .main_entities import define_entities
    definitions = define_entities(dimension)
    return EntitySet(dimension, **{name.removesuffix("Entity"): cls for name, cls in definitions.items()})


def column_text(table: str, column: str, desc: str, profile: str = "", datatype: str = "") -> str:
    return "\n".join(value for value in (desc, profile) if value) or f"{table}.{column} ({datatype or 'unknown'})"


def value_text(table: str, column: str, value: str) -> str:
    return value or ""


def rule_title_text(title: str) -> str:
    return title.replace("_", " ").replace("-", " ")


def rule_desc_text(desc: str, example: str = "") -> str:
    return rule_with_example(desc, example)
