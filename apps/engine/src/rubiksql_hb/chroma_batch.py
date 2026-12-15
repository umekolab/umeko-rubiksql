"""Bound Chroma requests at product boundaries without changing HeavenBase."""

from __future__ import annotations

import sys
import time
from typing import Any, Callable

# Cap each native Chroma write call below the SQL-variable limit and yield
# cooperatively in proportion to chunk duration so PyO3 HNSW writes never
# starve uvicorn/HTTP read endpoints (diagnosis/readiness) via GIL convoying.
_RESPONSIVE_WRITE_BATCH = 64
_WRITE_YIELD_MIN_S = max(0.02, sys.getswitchinterval())
_WRITE_YIELD_MAX_S = 0.15


def max_batch_size(client: Any) -> int:
    """Use this client's SQLite-derived request limit, or the legacy fallback."""
    getter = getattr(client, "get_max_batch_size", None)
    size = getter() if callable(getter) else 5000
    return size if isinstance(size, int) and not isinstance(size, bool) and size > 0 else 5000


class BoundedCollection:
    """Delegate collection behavior while bounding writes and ID lookups.

    Full reads retain Chroma's order and result fields, fetching bounded pages.
    The client is resolved on each operation so HB reconnects retain the limit.
    """

    def __init__(self, collection: Any, client: Callable[[], Any]) -> None:
        self._collection = collection
        self._client = client

    def __getattr__(self, name: str) -> Any:
        return getattr(self._collection, name)

    def _write(self, operation: str, ids: Any, **kwargs: Any) -> Any:
        size = min(max_batch_size(self._client()), _RESPONSIVE_WRITE_BATCH)
        method = getattr(self._collection, operation)
        if ids is None or len(ids) <= size:
            return method(ids=ids, **kwargs)
        # Chroma rejects duplicate IDs in one request. Preserve that behavior
        # even when duplicate positions would fall in different physical calls.
        from chromadb.api.types import validate_ids

        validate_ids(ids)
        total = len(ids)
        for start in range(0, total, size):
            stop = start + size
            payload = {key: value[start:stop] if value is not None else None
                       for key, value in kwargs.items()}
            t0 = time.perf_counter()
            method(ids=ids[start:stop], **payload)
            elapsed = time.perf_counter() - t0
            if stop < total:
                time.sleep(max(_WRITE_YIELD_MIN_S, min(_WRITE_YIELD_MAX_S, elapsed * 0.25)))
        return None

    def add(self, ids: Any = None, **kwargs: Any) -> Any:
        return self._write("add", ids, **kwargs)

    def upsert(self, ids: Any = None, **kwargs: Any) -> Any:
        return self._write("upsert", ids, **kwargs)

    def update(self, ids: Any = None, **kwargs: Any) -> Any:
        return self._write("update", ids, **kwargs)

    def delete(self, ids: Any = None, **kwargs: Any) -> Any:
        size = max_batch_size(self._client())
        filtered = any(kwargs.get(key) is not None for key in ("where", "where_document"))
        oversized_filter = _where_binds(kwargs.get("where")) > size
        if filtered and (ids is None or len(ids) > size or oversized_filter):
            original_ids = ids
            ids = self.get(ids=ids, include=[], **kwargs)["ids"]
            if not ids:
                if oversized_filter:
                    # Ask the provider for its own empty-delete response using
                    # a contradiction, never resend the over-budget predicate.
                    return self._collection.delete(where=_EMPTY_WHERE)
                # Retain the native empty-delete return type (None on older
                # clients, a deleted count on newer clients).
                return self._collection.delete(ids=None if original_ids is None else original_ids[:size], **kwargs)
            kwargs.pop("limit", None)
            kwargs.pop("where", None)
            kwargs.pop("where_document", None)
        if kwargs.get("limit") is not None and not filtered:
            return self._collection.delete(ids=ids, **kwargs)
        if ids is None or len(ids) <= size:
            return self._collection.delete(ids=ids, **kwargs)
        from chromadb.api.types import validate_ids

        validate_ids(ids)
        result = None
        deleted = 0
        for start in range(0, len(ids), size):
            result = self._collection.delete(ids=ids[start:start + size], **kwargs)
            if isinstance(result, dict):
                deleted += result["deleted"]
        return {**result, "deleted": deleted} if isinstance(result, dict) else result

    def get(self, ids: Any = None, **kwargs: Any) -> dict[str, Any]:
        size = max_batch_size(self._client())
        where = kwargs.get("where")
        # The write batch cap is deliberately also our conservative SQL bind
        # budget: Chroma's metadata keys/operators consume binds in addition to
        # membership values. Never truncate a permission or exclusion list.
        if where and _where_binds(where) > size:
            matches = self._filter_ids(where, size)
            kwargs.pop("where")
            if ids is not None:
                from chromadb.api.types import validate_ids

                validate_ids(ids)
                matches.intersection_update(ids)
            # Resolve insertion order before the caller's single global slice.
            ordered = [value for value in self.get(include=[])["ids"] if value in matches]
            if not ordered:
                # Keep the provider's native empty response (including NumPy
                # shapes), without sending an empty ID list or large filter.
                return self._collection.get(where=_EMPTY_WHERE,
                    include=kwargs.get("include", ["metadatas", "documents"]))
            return self.get(ids=ordered, **kwargs)
        # Count the complete predicate, not just its largest membership leaf.
        size = max(1, size - _where_binds(where))
        if ids is not None:
            if len(ids) <= size:
                return self._collection.get(ids=ids, **kwargs)
            from chromadb.api.types import validate_ids

            validate_ids(ids)
            # Limit/offset apply to the combined result rather than each ID chunk.
            limit = kwargs.pop("limit", None)
            offset = kwargs.pop("offset", 0) or 0
            pages = [self._collection.get(ids=ids[start:start + size], **kwargs)
                     for start in range(0, len(ids), size)]
            result = _combine(pages)
            # Chroma returns collection insertion order for ID lookups. Sort by
            # that order via bounded offset reads when an oversized ID set spans
            # multiple requests; HB itself aligns get_many to the caller's IDs.
            positions = {object_id: index for index, object_id in enumerate(self.get(include=[])["ids"])}
            order = sorted(range(len(result["ids"])), key=lambda index: positions[result["ids"][index]])
            stop = None if limit is None else offset + limit
            return _take(result, order[offset:stop])
        limit = kwargs.pop("limit", None)
        offset = kwargs.pop("offset", 0) or 0
        if limit is not None and limit <= size:
            return self._collection.get(limit=limit, offset=offset, **kwargs)
        pages = []
        remaining = limit
        while remaining is None or remaining > 0:
            request_size = size if remaining is None else min(size, remaining)
            page = self._collection.get(limit=request_size, offset=offset, **kwargs)
            pages.append(page)
            count = len(page["ids"])
            offset += count
            if remaining is not None:
                remaining -= count
            if count < request_size:
                break
        return _combine(pages)

    def _filter_ids(self, where: dict[str, Any], budget: int) -> set[str]:
        """Evaluate bounded native predicates, preserving boolean/missing rules.

        Each leaf remains a Chroma filter (including $nin); this avoids an
        application-side reinterpretation of missing metadata or value types.
        No limit or vector ranking is applied to a part.
        """
        if _where_binds(where) <= budget:
            return set(self.get(where=where, include=[])["ids"])
        for operator in ("$and", "$or"):
            if operator in where:
                parts = [self._filter_ids(child, budget) for child in where[operator]]
                return set.intersection(*parts) if operator == "$and" else set.union(*parts)
        field, condition = next(iter(where.items()))
        if isinstance(condition, dict):
            for operator in ("$in", "$nin"):
                if operator in condition:
                    values = condition[operator]
                    width = max(1, budget - 2)
                    parts = [self._filter_ids({field: {operator: values[start:start + width]}}, budget)
                             for start in range(0, len(values), width)]
                    return set.union(*parts) if operator == "$in" else set.intersection(*parts)
        # Large non-membership expressions are not generated by the product.
        # Delegate validation/error reporting to Chroma rather than dropping it.
        return set(self._collection.get(where=where, include=[])["ids"])


_ROW_FIELDS = ("ids", "embeddings", "metadatas", "documents", "uris", "data")
_EMPTY_WHERE = {"$and": [{"__rubik_empty__": {"$eq": True}}, {"__rubik_empty__": {"$ne": True}}]}


def _where_binds(where: Any) -> int:
    if not where:
        return 0
    total = 0
    for field, condition in where.items():
        if field in ("$and", "$or"):
            total += sum(_where_binds(child) for child in condition)
        elif isinstance(condition, dict):
            total += sum(2 + (len(value) if isinstance(value, (list, tuple)) else 1)
                         for value in condition.values())
        else:
            total += 3
    return total


def _combine(pages: list[dict[str, Any]]) -> dict[str, Any]:
    result = dict(pages[0])
    for field in _ROW_FIELDS:
        # Chroma's terminal empty embedding page has shape (0,), whereas
        # nonempty pages have shape (rows, dimension). It adds no rows.
        values = [page[field] for page in pages if page.get(field) is not None and len(page[field])]
        if not values:
            continue
        if field == "embeddings" and hasattr(values[0], "shape"):
            import numpy as np

            result[field] = np.concatenate(values, axis=0)
        else:
            result[field] = [item for value in values for item in value]
    return result


def _take(result: dict[str, Any], order: list[int]) -> dict[str, Any]:
    for field in _ROW_FIELDS:
        value = result.get(field)
        if value is not None:
            result[field] = value[order] if hasattr(value, "shape") else [value[index] for index in order]
    return result


def batch_chroma_backend(backend: Any) -> None:
    """Wrap only this product workspace's HB collection factory, once."""
    if getattr(backend, "identifier", None) != "chroma" or getattr(backend, "_rubik_batched", False):
        return
    original = backend._collection
    backend._collection = lambda entity_id: BoundedCollection(original(entity_id), lambda: backend.client)
    backend._rubik_batched = True
