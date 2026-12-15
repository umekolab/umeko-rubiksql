"""Elasticsearch 的采样、计数、统计、画像。

- ``sample_rows``：``SEARCH_SAMPLE``（``function_score`` + ``random_score{seed: 2026, field: "_seq_no"}``），``_source`` 只取所需
  字段，拍平成行；失败由核心退到 ``sample_sql``。不只用 LIMIT 的原因：ES 无 ORDER 的 LIMIT 返回分片内的前几篇文档，
  日志类索引会只采到最早的一天。
- ``catalog_rows``：``_count``（精确且便宜，不含 nested 子文档），所以有界计数恒为 ``SELECT COUNT(*) FROM <t>``——
  核心原来的 ``COUNT(*) FROM (SELECT 1 … LIMIT n)`` 在 xpack 9.4 上报错、7.10 上算错。
- ``statistics = None``：没有库内统计，统计阶段直接跳过。
- ``profile_capabilities``：数值与日期 → 最小、最大、非空数、去重数（近似）；keyword、boolean → 非空数、去重数、高频值；
  text、geo → 不聚合。一律不当成 text（核心会对 text 用 ``substr`` / ``length``）。
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from rubiksql_hb.dialect_traits import DialectTraits, register_traits

__all__ = ["TRAITS", "install", "profile_capabilities"]

_NUMERIC = re.compile(r"^(?:BIGINT|INTEGER|INT|SMALLINT|FLOAT|DOUBLE|REAL|NUMERIC|DECIMAL|DATETIME|TIMESTAMP|DATE)(?:\W|$)")
_KEYWORD = re.compile(r"^(?:VARCHAR|STRING|BOOLEAN|BOOL)(?:\W|$)")
_BASIC = {"non_null_count", "null_count"}


def profile_capabilities(dtype: str) -> tuple[set[str], bool, bool]:
    normalized = " ".join(str(dtype or "").upper().split())
    if _NUMERIC.match(normalized):
        return _BASIC | {"distinct_count", "min", "max"}, False, False
    if _KEYWORD.match(normalized):
        return _BASIC | {"distinct_count", "top_k"}, False, False
    return set(_BASIC), False, False


def _driver(connection: Any) -> Any:
    from ..database.elasticsearch.dialect import _driver_connection

    return _driver_connection(connection)


def _cell(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def sample_rows(connection: Any, relation: Any, names: list[str], size: int) -> tuple[Sequence[Sequence[Any]], str] | None:
    from ..database.elasticsearch.client import SampleRequest, flatten_source
    from ..database.elasticsearch.errors import EsError, is_heavy_query_error

    driver = _driver(connection)
    requested = max(1, min(int(size), 10_000))
    limit = requested
    evidence: list[str] = []
    while True:
        request = SampleRequest(fields=tuple(names), size=limit)
        try:
            body = driver.client.sample(relation.relation, request, evidence=evidence).body
            break
        except EsError as error:
            if not is_heavy_query_error(error) or limit == 1:
                raise
            limit = max(1, limit // 2)
            note = f"服务端限制本次采样工作量，样本上限已减为 {limit:,} 行；统计只描述实际返回的样本。"
            evidence.append(note)
            callback = getattr(driver.client, "progress", None)
            if callback:
                callback({"event": "sample_reduced", "operation": "SEARCH_SAMPLE", "index": relation.relation, "message": note})
    hits = (body.get("hits") or {}).get("hits") or []
    rows = [[_cell(flatten_source(hit.get("_source") or {}, name)) for name in names] for hit in hits]
    method = (f"普通搜索读取样本（最多 {limit:,} 行）" if any("已改用普通搜索" in note for note in evidence)
              else f"随机采样（random_score，种子 {request.seed}，最多 {limit:,} 行）")
    return rows, " ".join([method, *evidence])


def catalog_rows(connection: Any, relation: Any) -> tuple[int | None, str] | None:
    from ..database.elasticsearch.mapping import read_document_count

    client = _driver(connection).client
    evidence: list[str] = []
    count = read_document_count(client, relation.relation, flavor=client.flavor or "", evidence=evidence)
    return count, " ".join(evidence) if evidence else "Elasticsearch _count"


TRAITS = DialectTraits(
    sample_sql=lambda table_sql, columns_sql, size, _estimated: f"SELECT {columns_sql} FROM {table_sql} LIMIT {int(size)}",
    sample_rows=sample_rows,
    bounded_count_sql=lambda table_sql, _threshold: f"SELECT COUNT(*) FROM {table_sql}",
    catalog_rows=catalog_rows,
    statistics=None,
    profile_capabilities=profile_capabilities,
)


def install() -> None:
    register_traits("elasticsearch", TRAITS)
