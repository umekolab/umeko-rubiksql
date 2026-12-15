"""Read declared foreign-key endpoints without prefix-based relation matching."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .identifiers import ColumnIdentifier


def column_relation_indexes(columns: Iterable[Mapping[str, Any]]) -> tuple[dict[str, list], dict[str, list]]:
    """Group columns and declared incoming endpoints in one ordered pass."""
    by_table: dict[str, list] = {}
    incoming: dict[str, list] = {}
    for column in columns:
        by_table.setdefault(column.get("table_name"), []).append(column)
        reference = column.get("fk_ref")
        if reference:
            target = ColumnIdentifier.from_stable_id(reference)
            incoming.setdefault(target.relation.stable_id, []).append(column)
    return by_table, incoming


def incoming_foreign_keys(table_name: str, columns: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Return columns whose declared target belongs to exactly this relation."""
    incoming = []
    for column in columns:
        reference = column.get("fk_ref")
        if not reference:
            continue
        target = ColumnIdentifier.from_stable_id(reference)
        if target.relation.stable_id == table_name:
            incoming.append(column)
    return incoming
