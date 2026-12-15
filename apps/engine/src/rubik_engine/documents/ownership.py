"""Database-only lexical evidence for a document's possible owning row.

Adapted from docs-link-exp's rules-v3 dictionary and round2 document owner
selection. Inputs are caller-authorized table snapshots; this module performs
no database, filesystem, model, retrieval-filter or ranking operations. A high
lexical confidence is not proof that a document belongs to a row. Whole-corpus
document-frequency suppression from the experiment requires corpus statistics
and is deliberately outside this per-document interface.
"""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from functools import lru_cache
import math
import re
import statistics
from typing import Any
import unicodedata


_NAME = re.compile(
    r"name|title|brand|store|model|manufacturer|\bid\b|code|number|sku|asin|upc|公司|名称|简称|编号|代码|型号",
    re.I,
)
_TEXT_TYPES = {"text", "string", "str", "varchar", "nvarchar", "char", "nchar", "character", "character varying", "clob"}


def fold(text: str) -> str:
    """Apply the experiment's NFKC, case and whitespace normalization."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def compact(text: str) -> str:
    return "".join(char for char in fold(text) if char.isalnum())


def _columns(table: Mapping[str, Any]) -> list[dict[str, Any]]:
    columns = table["columns"]
    if isinstance(columns, Mapping):
        return [dict(value, name=name) if isinstance(value, Mapping) else {"name": name, "type": value}
                for name, value in columns.items()]
    return [dict(column) for column in columns]


def build_dictionary(tables: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a JSON-compatible dictionary from table metadata and row iterables.

    A table has ``table`` (or ``name``), ``columns`` and ``rows``. Columns are
    a mapping of names to SQL type strings (or metadata mappings), or a list
    of ``{name, type, primary_key?}`` mappings. ``primary_key`` is a column name
    or ordered list of names; alternatively mark primary-key columns in their
    metadata. Tables without a supplied key are skipped, since they cannot
    produce a stable row owner. Composite keys are returned as ordered lists.
    All row iterables are consumed once; statistics describe these snapshots.
    """
    profiles: list[dict[str, Any]] = []
    owners: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    for table in tables:
        name = str(table.get("table", table.get("name", "")))
        if not name:
            raise ValueError("A table name is required")
        columns = _columns(table)
        key = table.get("primary_key") or [c["name"] for c in columns if c.get("primary_key")]
        keys = [key] if isinstance(key, str) else list(key)
        if not keys:
            continue
        rows = list(table["rows"])
        row_owners: list[int | None] = []
        seen: dict[tuple[Any, ...], int] = {}
        for row in rows:
            values = tuple(row.get(k) for k in keys)
            if any(v is None for v in values):
                row_owners.append(None)
                continue
            if values not in seen:
                seen[values] = len(owners)
                owners.append({"table": name, "key": keys[0] if len(keys) == 1 else keys,
                               "value": values[0] if len(keys) == 1 else list(values)})
            row_owners.append(seen[values])
        for column in columns:
            col = column["name"]
            typ = str(column.get("type", column.get("data_type", ""))).lower().strip()
            typ = re.sub(r"\s*\(.*\)$", "", typ)
            if col in keys or typ not in _TEXT_TYPES:
                continue
            values = [(owner, row[col]) for owner, row in zip(row_owners, rows)
                      if owner is not None and isinstance(row.get(col), str) and row[col] != ""]
            distinct = {v for _, v in values}
            ratio = len(distinct) / len(rows) if rows else 0
            median = statistics.median(map(len, distinct)) if distinct else 0
            hint = bool(_NAME.search(col.replace("_", " ")))
            selected = len(distinct) >= 10 and ratio >= .02 and median <= 160 and hint
            profiles.append({"table": name, "column": col, "non_null": len(values),
                             "distinct": len(distinct), "distinct_ratio": ratio,
                             "median_length": median, "name_hint": hint, "selected": selected})
            if not selected:
                continue
            by_pattern: dict[str, set[int]] = defaultdict(set)
            for owner, value in values:
                by_pattern[fold(value)].add(owner)
            for owner, value in values:
                normalized, compressed = fold(value), compact(value)
                low = (len(compressed) <= 2 or (compressed.isdigit() and len(compressed) < 6)
                       or len(by_pattern[normalized]) >= max(3, math.ceil(.05 * len(rows))))
                confidence = "low_short_or_common" if low else "high"
                patterns = [("exact_fold", normalized)]
                if compressed and (compressed != normalized or not compressed.isascii()
                                   or any(ch.isdigit() for ch in compressed)):
                    patterns.append(("variant_compact", compressed))
                for kind, pattern in patterns:
                    if pattern:
                        entries.append({"owner": owner, "pattern": pattern, "kind": kind,
                                        "source_column": col, "matched_value": value,
                                        "confidence": confidence})
    by_pattern = defaultdict(set)
    for entry in entries:
        by_pattern[entry["pattern"]].add(entry["owner"])
    for entry in entries:
        if len(by_pattern[entry["pattern"]]) > 1:
            entry["confidence"] = "low_ambiguous_across_rows"
    return {"version": "rules-v3", "profiles": profiles, "owners": owners, "entries": entries}


@lru_cache(maxsize=2)
def _automaton(patterns: tuple[str, ...]):
    """Small stdlib Aho-Corasick matcher; cache only derived pattern indexes."""
    edges: list[dict[str, int]] = [{}]
    failures = [0]
    outputs: list[list[str]] = [[]]
    for pattern in patterns:
        node = 0
        for char in pattern:
            if char not in edges[node]:
                edges[node][char] = len(edges)
                edges.append({})
                failures.append(0)
                outputs.append([])
            node = edges[node][char]
        outputs[node].append(pattern)
    queue = deque(edges[0].values())
    while queue:
        parent = queue.popleft()
        for char, child in edges[parent].items():
            queue.append(child)
            failure = failures[parent]
            while failure and char not in edges[failure]:
                failure = failures[failure]
            failures[child] = edges[failure].get(char, 0)
            outputs[child].extend(outputs[failures[child]])
    return edges, failures, outputs


def _matches(text: str, patterns: tuple[str, ...]):
    edges, failures, outputs = _automaton(patterns)
    node = 0
    for end, char in enumerate(text):
        while node and char not in edges[node]:
            node = failures[node]
        node = edges[node].get(char, 0)
        for pattern in outputs[node]:
            yield end - len(pattern) + 1, end, pattern


def _ascii_word(char: str) -> bool:
    return char.isascii() and char.isalnum()


def infer_owner(pages: str | Iterable[str | Mapping[str, Any]], dictionary: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return every most-frequent high-confidence lexical owner, retaining ties.

    ``pages`` is full document text or ordered strings/``{text, page?}`` pages.
    Count distinct occurrence spans per owner across the document. Exact and
    compact variants, or duplicate source columns, cannot multiply one span.
    Evidence uses normalized page offsets, not original-file byte offsets.
    """
    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = {
        "exact_fold": defaultdict(list), "variant_compact": defaultdict(list),
    }
    for entry in dictionary["entries"]:
        if entry["confidence"] == "high":
            grouped[entry["kind"]][entry["pattern"]].append(entry)
    occurrences: dict[int, set[tuple[int, int, int]]] = defaultdict(set)
    evidence: dict[int, dict[tuple[Any, ...], set[tuple[int, int, int]]]] = defaultdict(lambda: defaultdict(set))
    page_items = [pages] if isinstance(pages, str) else pages
    page_numbers: dict[int, Any] = {}
    for index, page in enumerate(page_items):
        raw = page if isinstance(page, str) else str(page.get("text", ""))
        page_numbers[index] = index + 1 if isinstance(page, str) else page.get("page", index + 1)
        normalized = fold(raw)
        positions = [i for i, char in enumerate(normalized) if char.isalnum()]
        for kind, lookup in grouped.items():
            if not lookup:
                continue
            text = normalized if kind == "exact_fold" else "".join(normalized[i] for i in positions)
            for start, end, pattern in _matches(text, tuple(lookup)):
                left = start if kind == "exact_fold" else positions[start]
                right = end if kind == "exact_fold" else positions[end]
                if (_ascii_word(pattern[0]) and left and _ascii_word(normalized[left - 1])):
                    continue
                if (_ascii_word(pattern[-1]) and right + 1 < len(normalized)
                        and _ascii_word(normalized[right + 1])):
                    continue
                span = (index, left, right + 1)
                for entry in lookup[pattern]:
                    owner = entry["owner"]
                    occurrences[owner].add(span)
                    evidence[owner][(entry["matched_value"], entry["source_column"], kind)].add(span)
    if not occurrences:
        return []
    maximum = max(map(len, occurrences.values()))
    result = []
    for owner, spans in occurrences.items():
        if len(spans) != maximum:
            continue
        details = []
        for (value, column, kind), hits in evidence[owner].items():
            details.append({"matched_value": value, "source_column": column, "kind": kind,
                            "count": len(hits), "occurrences": [
                                {"page": page_numbers[i], "start": start, "end": end}
                                for i, start, end in sorted(hits)]})
        result.append({**dictionary["owners"][owner], "count": len(spans), "confidence": "high",
                       "label": "可能属于", "matched_values": sorted({d["matched_value"] for d in details}),
                       "source_columns": sorted({d["source_column"] for d in details}), "evidence": details})
    return result
