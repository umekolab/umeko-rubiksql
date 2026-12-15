"""Business-scoped retrieval with optional engine-owned exact resident indexes."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import heavenbase as hb


NEAR_MAX_TOP_K_DEFAULT = 1000


def near_max_top_k(ws: hb.HeavenBase) -> int:
    """Return the workspace's configured HB Near ceiling, or the HB default.

    HB validates this limit again when executing a query. Test doubles without a
    Context use the vendored default from ``heavenbase.query.near.max_top_k``.
    """
    config = getattr(getattr(ws, "context", None), "config", None)
    if config is None or not callable(getattr(config, "get", None)):
        return NEAR_MAX_TOP_K_DEFAULT
    return max(1, int(config.get("heavenbase.query.near.max_top_k", default=NEAR_MAX_TOP_K_DEFAULT)))


def search_vectors(
    ws: hb.HeavenBase,
    entity: type[hb.Entity],
    db_id: str,
    field: str,
    query_vector: list[float],
    top_k: int,
    *,
    where: dict[str, Any] | None = None,
    exact: bool | None = None,
) -> list[dict[str, Any]]:
    """Search within one business database and exclude embeddings from output.

    Args:
        ws: Workspace facade, optionally providing a versioned resident index.
        entity: Knowledge entity to search.
        db_id: Required business database scope.
        field: Vector field to rank.
        query_vector: Embedded business query.
        top_k: Requested result width, clamped to HB's configured Near ceiling.
        where: Additional structured filters, applied by HB before exact Top-K.
        exact: Exhaustive requirement, or the workspace's ``retrieval_exact``
            setting when omitted. The application default is True, independently of the backend pair.

    Returns:
        list[dict[str, Any]]: HB-ranked rows, including object_id and score.
    """
    if top_k <= 0:
        return []
    top_k = min(top_k, near_max_top_k(ws))
    indexed = getattr(ws, "sidecar_search_vectors", None)
    if callable(indexed):
        rows = indexed(entity, db_id, field, query_vector, top_k, where=where, exact=exact)
        if rows is not None:
            return rows
    query = ws.query(entity).where({"db_id": {"$eq": db_id}})
    if where:
        query = query.where(where)
    required = getattr(ws, "_rubiksql_retrieval_exact", True) if exact is None else exact
    fields = [name for name in entity.schema().fields if not name.endswith("_vec")]
    generation = getattr(ws, "_rubiksql_knowledge_generation", None)
    boundary = generation.reading(ws) if generation is not None else nullcontext(getattr(ws, "_rubiksql_retrieval_version", None))
    with boundary as version:
        rows = (
            query.near(
                field,
                query_vector,
                top_k=top_k,
                metric="cosine",
                exact=required,
                cache_version=version if required else None,
            )
            .select(*fields, "score")
            .execute()
            .rows()
        )
    return rows
