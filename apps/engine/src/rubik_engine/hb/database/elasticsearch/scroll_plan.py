"""Read the native search DSL from a simple OpenDistro SQL explain response."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from .pseudo_schema import WireSql


def _scan_body(plan: Mapping[str, Any], wire: WireSql) -> Mapping[str, Any]:
    if "root" not in plan:
        return plan
    node = plan["root"]
    if not isinstance(node, Mapping) or node.get("name") != "ProjectOperator":
        raise ValueError("OpenDistro explain 未返回明细投影")
    children = node.get("children")
    if not isinstance(children, list) or len(children) != 1:
        raise ValueError("OpenDistro explain 未返回单索引搜索")
    scan = children[0]
    if isinstance(scan, Mapping) and scan.get("name") == "LimitOperator":
        limit = scan.get("description")
        children = scan.get("children")
        if (not isinstance(limit, Mapping) or limit.get("offset") != 0
                or limit.get("limit") != wire.requested_limit
                or not isinstance(children, list) or len(children) != 1):
            raise ValueError("OpenDistro explain 的行数限制与 SQL 不一致")
        scan = children[0]
    if (not isinstance(scan, Mapping) or scan.get("name") != "ElasticsearchIndexScan"
            or scan.get("children") != [] or not isinstance(scan.get("description"), Mapping)):
        raise ValueError("OpenDistro explain 仍需由 SQL 引擎计算")
    request = scan["description"].get("request")
    prefix = f"ElasticsearchQueryRequest(indexName={wire.relations[0]}, sourceBuilder="
    if not isinstance(request, str) or not request.startswith(prefix):
        raise ValueError("OpenDistro explain 未返回当前索引的搜索请求")
    body, end = json.JSONDecoder().raw_decode(request[len(prefix):])
    if request[len(prefix) + end:] not in {")", ", searchDone=false)"} or not isinstance(body, Mapping):
        raise ValueError("OpenDistro explain 搜索请求的结构无法识别")
    return body


def opendistro_scroll_body(plan: Mapping[str, Any], wire: WireSql) -> dict[str, Any]:
    """Accept native, single-index detail plans whose row semantics we can preserve."""
    body = _scan_body(plan, wire)
    known_keys = {"query", "sort", "_source", "post_filter", "from", "size", "timeout", "track_total_hits"}
    if not body or set(body) - known_keys or body.get("from", 0) != 0:
        raise ValueError("OpenDistro explain 包含无法由滚动查询保留的条件")
    if wire.has_where and not isinstance(body.get("query"), Mapping):
        raise ValueError("OpenDistro explain 未将筛选条件传给 Elasticsearch")
    if wire.ordered and not body.get("sort"):
        raise ValueError("OpenDistro explain 未将排序条件传给 Elasticsearch")
    if any(p.kind == "star" for p in wire.projections):
        source = body.get("_source")
        includes = source.get("includes") if isinstance(source, Mapping) else source
        if not isinstance(includes, list) or not includes or not all(
            isinstance(name, str) and name and not any(char in name for char in "*?.") for name in includes
        ):
            raise ValueError("OpenDistro explain 未提供 SELECT * 的固定列清单")
    return dict(body)
