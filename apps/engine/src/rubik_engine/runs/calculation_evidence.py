"""Read successful calculator values without treating expression literals as results."""
from __future__ import annotations

from .number_matching import _numeric


def calculation_rows(report):
    """Keep exact decimal strings and their recorded expressions, in result order."""
    if not isinstance(report, dict):
        return []
    rows = []
    for item in report.get("results") or []:
        if not isinstance(item, dict) or item.get("ok") is not True or item.get("error"):
            continue
        value = item.get("value")
        if value is None:
            value = item.get("result")
        if _numeric(value) is None:
            continue
        rows.append({"value": value, "expression": str(item.get("expression") or ""),
                     **{key: item[key] for key in ("exact", "approximate", "exact_fraction", "decimal_precision") if key in item}})
    return rows
