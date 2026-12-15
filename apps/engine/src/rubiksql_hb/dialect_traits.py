"""Per-dialect hooks for source types the frozen core does not know by name.

The core branches on ``engine.dialect.name`` for its built-in dialects. A product
connector whose SQLAlchemy dialect is not one of them registers a
:class:`DialectTraits` here once at startup; the sampling, statistics and
profiling entry points then consult it before falling through to the
original branches. Nothing is registered by the core itself, so with an empty
registry every entry point behaves exactly as it did before this module.

This file is a product addition and is deliberately absent from
``MAIN_BASELINE.json``.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import sqlalchemy as sa

    from .identifiers import RelationIdentifier

__all__ = ["DialectTraits", "register_traits", "traits_for"]


@dataclass(frozen=True, slots=True)
class DialectTraits:
    """Optional hooks; a ``None`` hook keeps the core's generic behaviour.

    Every callable runs inside the sampler's normal concurrency slot and pause
    checks. A hook that raises an ordinary exception falls back as noted;
    pause/cancel (``BaseException``) always propagates.
    """

    #: ``(table_sql, columns_sql, sample_size, estimated_rows) -> SELECT`` returning
    #: at most ``sample_size`` rows. Used when ``sample_rows`` is absent or fails.
    sample_sql: Callable[[str, str, int, int | None], str] | None = None
    #: ``(connection, relation, column_names, sample_size) -> (rows, method)``: a
    #: sample drawn without SQL. ``rows`` are value sequences in column order;
    #: ``method`` is the Chinese label shown with the sample. Return ``None``
    #: or raise to fall back to ``sample_sql``.
    sample_rows: Callable[["sa.Connection", "RelationIdentifier", list[str], int],
                          tuple[Sequence[Sequence[Any]], str] | None] | None = None
    #: ``(table_sql, threshold) -> SELECT`` whose single cell is the row count
    #: (or a count capped at ``threshold + 1``). Setting it also declares the
    #: statement cheap: the core applies no short size-probe deadline to it.
    bounded_count_sql: Callable[[str, int], str] | None = None
    #: ``(connection, relation) -> (row_count, source_label)`` from the source's
    #: own metadata, or ``None`` when unknown. Raising falls back to the bounded count.
    catalog_rows: Callable[["sa.Connection", "RelationIdentifier"], tuple[int | None, str] | None] | None = None
    #: Same arguments and result as ``database_statistics.read_statistics``.
    #: ``None`` means the source has no catalog statistics: the step is skipped.
    statistics: Callable[..., dict[str, dict[str, Any]]] | None = None
    #: ``datatype -> (supported aggregate names, is_text, is_binary)``, as
    #: ``knowledge_profile._capabilities`` returns. ``None`` leaves the dialect
    #: unsupported by maintenance profiling.
    profile_capabilities: Callable[[str], tuple[set[str], bool, bool]] | None = None


_REGISTRY: dict[str, DialectTraits] = {}


def register_traits(dialect_name: str, traits: DialectTraits) -> None:
    """Register (or replace) the hooks for one SQLAlchemy dialect name."""
    if not isinstance(dialect_name, str) or not dialect_name:
        raise ValueError("dialect name must be a non-empty string")
    if not isinstance(traits, DialectTraits):
        raise TypeError("traits must be a DialectTraits")
    _REGISTRY[dialect_name] = traits


def traits_for(dialect_name: str) -> DialectTraits | None:
    """Return the registered hooks, or ``None`` for every unregistered dialect."""
    return _REGISTRY.get(dialect_name)
