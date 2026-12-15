"""Lossless JSON numbers for JavaScript-facing result and event payloads."""
from collections.abc import Mapping
from numbers import Integral


def exact_json_values(value):
    """Keep safe numbers numeric and render larger integers as decimal strings."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return str(value) if abs(value) > 2**53 - 1 else int(value)
    if isinstance(value, Mapping):
        return {key: exact_json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [exact_json_values(item) for item in value]
    return value
