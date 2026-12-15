"""Evidence scope for stored knowledge, including records built before p303."""
from __future__ import annotations

from copy import deepcopy

from .schema import ColumnEntity, TableEntity

SAMPLE_VALUES_NOTE = "取值索引可能只覆盖样本，样本外仍可能有其他值；不在索引里不代表不存在。全表极值、不同值数量及完整取值列表必须用 SQL 查询数据源。"
INDEX_VALUES_NOTE = "这里是知识库已存取值，不是数据源完整取值集合；索引记录数不是全表不同值数。请用 SQL 查询完整取值或 COUNT(DISTINCT ...)。"


def table_row_count(row: dict) -> dict:
    """Keep the original value and attribute catalog/bounded/unknown counts."""
    value = row.get("n_rows")
    if isinstance(value, dict):
        return value
    metadata = row.get("knowledge_metadata") or {}
    stats = metadata.get("statistics") or {}
    provenance = metadata.get("n_rows_provenance") or {}
    source = provenance.get("source") or stats.get("row_count_source") or "unknown"
    estimate = provenance.get("is_estimate", stats.get("row_count_is_estimate"))
    if estimate is None:
        if source in {"exact_count", "COUNT", "COUNT(*)", "exact COUNT", "完整读取", "全量统计 COUNT(*)"}:
            estimate = False
        elif source != "unknown":
            estimate = True
    return {"value": value, "is_estimate": estimate, "source": source,
            "scope": provenance.get("scope", "table")}


def sampled_columns(ws, db_id: str) -> set[tuple[str, str]]:
    """Use old column metadata as well as newly stored EnumValue.from_sample."""
    cached_reader = getattr(ws, "sampled_columns", None)
    cached = cached_reader(db_id) if callable(cached_reader) else None
    if cached is not None:
        return cached
    fields = ["table_name", "name", "knowledge_metadata", "profile_metrics"]
    reader = getattr(ws, "catalog_rows", None)
    rows = reader(ColumnEntity, db_id, fields) if callable(reader) else (
        ws.query(ColumnEntity).where({"db_id": {"$eq": db_id}})
        .select(*fields).execute().rows())
    sampled = set()
    for row in rows:
        metadata = row.get("knowledge_metadata") or {}
        metrics = row.get("profile_metrics") or {}
        if (metadata.get("enum_from_sample") or metrics.get("from_sample")
                or (metrics.get("sampling") or {}).get("sampled")):
            sampled.add((row.get("table_name"), row.get("name")))
    return sampled


def annotate_enum_rows(ws, db_id: str, rows: list[dict]) -> list[dict]:
    sampled = sampled_columns(ws, db_id) if rows else set()
    for row in rows:
        row["from_sample"] = bool(row.get("from_sample") or
                                  (row.get("table_name"), row.get("col_name")) in sampled)
        row["scope"] = "sample" if row["from_sample"] else "knowledge_index"
        row["coverage_note"] = SAMPLE_VALUES_NOTE if row["from_sample"] else INDEX_VALUES_NOTE
    return rows


def table_counts(ws, db_id: str) -> dict[str, dict]:
    cached_reader = getattr(ws, "table_counts", None)
    cached = cached_reader(db_id) if callable(cached_reader) else None
    if cached is not None:
        return cached
    fields = ["name", "n_rows", "knowledge_metadata"]
    reader = getattr(ws, "catalog_rows", None)
    rows = reader(TableEntity, db_id, fields) if callable(reader) else (
        ws.query(TableEntity).where({"db_id": {"$eq": db_id}})
        .select(*fields).execute().rows())
    return {row["name"]: table_row_count(row) for row in rows}


def qualify_table_observations(row: dict) -> dict:
    from .sampling import normalized_sampling_metadata
    metadata = deepcopy(row.get("knowledge_metadata") or {})
    statistics = metadata.get("statistics") or {}
    if not statistics.get("sampled"):
        return row
    previous_label = statistics.get("label")
    statistics = normalized_sampling_metadata(statistics)
    metadata["statistics"] = statistics
    row["knowledge_metadata"] = metadata
    for field in ("desc", "profile_desc"):
        if isinstance(row.get(field), str) and previous_label:
            row[field] = row[field].replace(previous_label, statistics.get("label", ""))
    return row


def qualify_column_observations(row: dict) -> dict:
    """Attribute historical raw column/profile reads as well as profile cards."""
    from .sampling import normalized_sampling_metadata
    from .knowledge_profile import _scope_sample_metrics
    metrics = row.get("profile_metrics") or {}
    sampling = metrics.get("sampling") or {}
    if not sampling.get("sampled"):
        return row
    metrics = deepcopy(metrics)
    previous_label = sampling.get("label")
    sampling = normalized_sampling_metadata(sampling)
    _scope_sample_metrics(metrics, sampling)
    if "profile_metrics" in row:
        row["profile_metrics"] = metrics
    for field in ("desc", "profile_desc"):
        if isinstance(row.get(field), str):
            text = row[field]
            if previous_label and previous_label != sampling.get("label"):
                text = text.replace(previous_label, sampling.get("label", ""))
            if not sampling.get("exact") and metrics["statistics_guidance"] not in text:
                text = sampling.get("label", "") + "\n" + metrics["statistics_guidance"] + "\n" + text
            row[field] = text
    return row
