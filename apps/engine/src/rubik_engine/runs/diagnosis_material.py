"""Readable numbers for diagnosis model input; recorded evidence stays untouched."""
from __future__ import annotations

import math


def _one_decimal(value: float) -> str:
    # Match the validator's Math.round(value / displayed_precision) comparison.
    return f"{math.floor(value / 0.1 + 0.5) / 10:.1f}"


def seconds_display(value: int | float) -> str:
    return "不到0.1秒" if 0 < value < 0.1 else _one_decimal(value) + "秒"


def explanation_material(value, key="", parent=""):
    """Clone only the request material, formatting measurements before the model sees them.

    SQL/errors/knowledge strings and integer counts remain exact. Original facts,
    citation values, timings and persisted records are not rewritten by this view.
    """
    if isinstance(value, list):
        return [explanation_material(item, parent=key) for item in value]
    if isinstance(value, dict):
        # Evidence measurements have explicit units, including time-per-token.
        if parent == "numbers" and isinstance(value.get("value"), (int, float)):
            number, unit = value["value"], value.get("unit", "")
            result = {k: explanation_material(v, k, parent) for k, v in value.items()}
            if math.isfinite(number):
                if unit == "秒":
                    result["value"] = seconds_display(number).removesuffix("秒")
                    result["display"] = seconds_display(number)
                elif unit == "秒/token":
                    result["value"] = seconds_display(number).removesuffix("秒")
                    result["display"] = seconds_display(number) + "/token"
                else:
                    result["value"] = number if float(number).is_integer() else float(_one_decimal(number))
                    result["display"] = str(result["value"]) + unit
            return result
        return {k: explanation_material(v, k, key) for k, v in value.items()}
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if not math.isfinite(value):
        return None
    is_seconds = key.endswith("_seconds") or key in {"seconds", "timeout_s"} or parent == "breakdown"
    if is_seconds:
        return seconds_display(value)
    if key == "input_seconds_per_token":
        return seconds_display(value) + "/token"
    if isinstance(value, float):
        return int(value) if value.is_integer() else float(_one_decimal(value))
    return value
