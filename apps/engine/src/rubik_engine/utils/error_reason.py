"""Separate legacy machine-code prefixes from public failure reasons."""
from __future__ import annotations

import re


def split_error_reason(message: str | None, code: str | None = None) -> tuple[str | None, str | None]:
    if message is None:
        return code, None
    match = re.match(r"^([a-z_]+)[：:]\s*", message)
    if match:
        return code or match[1], message[match.end():]
    return code, message
