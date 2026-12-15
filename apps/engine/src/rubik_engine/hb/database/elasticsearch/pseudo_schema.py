"""发出前的标识符适配：剥伪 schema、nlpcn 去引号；保留模型的 SQL 语义。

- 伪 schema：ES 没有 schema，知识库与模型看到的表名是 ``es.<索引>``。用 sqlglot 按风味方言解析，找出 ``exp.Table`` 的
  ``db`` 与三段 ``exp.Column`` 的 ``db`` 中名字等于伪 schema 的标识符，按 ``Identifier.meta`` 的字符位置从**原文**里删掉
  该标识符与其后的 ``.``（从右往左删，原文其他字符一个不动）；出现别的 schema 或解析失败就抛 ``ProgrammingError``，不盲发。
- nlpcn 不认任何标识符引号：把所有带引号的标识符按位置去掉引号；去掉后不是「字母 / 数字 / 中文 / ``_ - . *``」组成的就拒绝。
- DISTINCT、ORDER BY、LIMIT 保留原文，由模型根据源库具体错误修正。``max_limit`` 参数仅保留调用兼容，不截断查询。

调用点只有 ``dbapi.Cursor.execute``：模型的 SQL 与核心经 SQLAlchemy 编译出的 SQL 走同一条路。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from ....sources import sql_dialects

__all__ = ["Projection", "WireSql", "dialect_of", "rewrite_for_wire", "strip_pseudo_schema"]

_NLPCN_NAME = re.compile(r"^[\w\-.*]+$")


class RewriteError(ValueError):
    """改写失败；DB-API 层转成 ``ProgrammingError``（不把没把握的 SQL 发出去）。"""


def dialect_of(flavor: str) -> str:
    return sql_dialects.ES_XPACK if flavor == "xpack" else sql_dialects.ES_BACKTICK


@dataclass(frozen=True, slots=True)
class Projection:
    """SELECT 列表的一项（nlpcn 按它把 ES 原生响应拍平成行）。"""

    #: 结果列名
    name: str
    #: field：明细取 ``_source`` 的路径；group：分组键（第 ``group_index`` 层 bucket 的 key）；agg：聚合（按 ``agg_keys`` 找）；star：``*``
    kind: str
    path: str | None = None
    agg_keys: tuple[str, ...] = ()
    group_index: int | None = None
    #: COUNT(*)：分组结果里没有同名指标时用 bucket 的 doc_count
    count_star: bool = False
    value_accuracy: str | None = None


@dataclass(frozen=True, slots=True)
class WireSql:
    text: str
    has_limit: bool
    #: 有聚合或 GROUP BY
    aggregate: bool
    #: FROM 里有子查询（count_wrap 为假的风味据此拒绝 ``COUNT(*) FROM (…)``）
    from_subquery: bool
    projections: tuple[Projection, ...]
    #: 分组层数（nlpcn 的 aggregations 嵌套深度）
    group_depth: int = 0
    distinct_rewritten: bool = False
    relations: tuple[str, ...] = ()
    #: 服务端明确拒绝原 LIMIT 后，用于本次恢复的实际 LIMIT。
    capped_limit: int | None = None
    #: Top-level model LIMIT, preserved rather than silently reduced.
    requested_limit: int | None = None
    #: A single simple COUNT(*) grouping can safely request smaller composite batches.
    simple_count_group: bool = False
    simple_count: bool = False
    ordered: bool = False
    count_all: bool = False
    sort_columns: tuple[tuple[str, bool], ...] = ()
    scroll_detail: bool = False
    has_where: bool = False


def _parse(sql: str, dialect: str) -> exp.Expression:
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except (ParseError, TokenError) as exc:
        raise RewriteError(f"SQL 无法解析：{str(exc).strip().splitlines()[0] if str(exc).strip() else '未知错误'}") from None
    except Exception as exc:  # noqa: BLE001 —— sqlglot 偶发的其他异常一律按解析失败处理
        raise RewriteError(f"SQL 无法解析：{type(exc).__name__}") from None
    if len(statements) != 1:
        raise RewriteError("一次只能执行一条语句")
    return statements[0]


def _span(ident: exp.Identifier) -> tuple[int, int]:
    meta = ident.meta
    if "start" not in meta or "end" not in meta:
        raise RewriteError("SQL 里有无法定位的标识符")
    return int(meta["start"]), int(meta["end"]) + 1


def _schema_edits(root: exp.Expression, text: str, schema: str) -> tuple[list[tuple[int, int, str]], set[int]]:
    """删掉 ``es.``：每处 (起, 止, 替换为)；另返回被删的标识符 id（nlpcn 去引号时跳过它们）。"""
    edits: list[tuple[int, int, str]] = []
    removed: set[int] = set()
    target = schema.casefold()

    def remove(ident: exp.Identifier) -> None:
        start, end = _span(ident)
        cursor = end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != ".":
            raise RewriteError("伪 schema 后面没有「.」")
        cursor += 1
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        edits.append((start, cursor, ""))
        removed.add(id(ident))

    for table in root.find_all(exp.Table):
        if table.args.get("catalog") is not None:
            raise RewriteError("Elasticsearch 不接受三段式表名")
        db = table.args.get("db")
        if isinstance(db, exp.Identifier):
            if db.name.casefold() != target:
                raise RewriteError(f"Elasticsearch 只能查询 {schema}.<索引>，不认识 schema {db.name}")
            remove(db)
    for column in root.find_all(exp.Column):
        db = column.args.get("db")
        if isinstance(db, exp.Identifier) and db.name.casefold() == target and column.args.get("catalog") is None:
            remove(db)
    return edits, removed


def _apply(text: str, edits: list[tuple[int, int, str]]) -> str:
    out = text
    last = len(text) + 1
    for start, end, replacement in sorted(edits, key=lambda e: e[0], reverse=True):
        if end > last:
            raise RewriteError("SQL 改写位置重叠")
        out = out[:start] + replacement + out[end:]
        last = start
    return out


def strip_pseudo_schema(sql: str, *, schema: str, dialect: str) -> str:
    """只剥伪 schema；``rewrite_for_wire`` 在它之上再做 nlpcn 标识符去引号。"""
    root = _parse(sql, dialect)
    edits, _ = _schema_edits(root, sql, schema)
    return _apply(sql, edits)


def _has_aggregate(select: exp.Select) -> bool:
    return any(item.find(exp.AggFunc) is not None for item in select.expressions)


def _rewrite_distinct(root: exp.Select, dialect: str) -> exp.Select | None:
    """不含聚合的 DISTINCT → GROUP BY 同一组列；做不了（``*``、已有分组、DISTINCT ON）返回 None。"""
    distinct = root.args.get("distinct")
    if not isinstance(distinct, exp.Distinct) or distinct.args.get("on") is not None:
        return None
    if root.args.get("group") is not None or _has_aggregate(root):
        return None
    keys: list[exp.Expression] = []
    for item in root.expressions:
        value = item.this if isinstance(item, exp.Alias) else item
        if isinstance(value, exp.Star) or (isinstance(value, exp.Column) and isinstance(value.this, exp.Star)):
            return None
        keys.append(value.copy())
    rewritten = root.copy()
    rewritten.set("distinct", None)
    rewritten.set("group", exp.Group(expressions=keys))
    return rewritten


def _path(column: exp.Column, tables: set[str], schema: str) -> str:
    """列 → ES 字段路径：伪 schema 与表限定（等于 FROM 里的表名或别名）不算路径。"""
    parts = [part.name for part in column.parts]
    if len(parts) >= 3 and parts[0].casefold() == schema.casefold():
        parts = parts[1:]
    if len(parts) >= 2 and parts[0].casefold() in tables:
        parts = parts[1:]
    return ".".join(parts)


def _func_alias(node: exp.Expression) -> str | None:
    """nlpcn 的 ``date_histogram(field='ts', 'alias'='m')`` 用 alias 参数命名聚合。"""
    for arg in node.find_all(exp.EQ):
        left, right = arg.this, arg.expression
        key = left.name if isinstance(left, (exp.Column, exp.Literal, exp.Identifier)) else None
        if key and key.strip("'\"`").lower() == "alias" and isinstance(right, exp.Literal):
            return str(right.this)
    return None


def _bare_sql(node: exp.Expression, dialect: str) -> str:
    return node.sql(dialect=dialect).replace("`", "").replace('"', "")


def _projections(root: exp.Select, dialect: str, schema: str) -> tuple[tuple[Projection, ...], int]:
    tables: set[str] = set()
    for table in root.find_all(exp.Table):
        tables.add(table.name.casefold())
        if table.alias:
            tables.add(table.alias.casefold())
    group = root.args.get("group")
    group_exprs = list(group.expressions) if group is not None else []
    group_keys: list[str] = []
    for key in group_exprs:
        if isinstance(key, exp.Column):
            group_keys.append(_path(key, tables, schema))
        else:
            group_keys.append(_func_alias(key) or _bare_sql(key, dialect))
    out: list[Projection] = []
    for item in root.expressions:
        alias = item.alias if isinstance(item, exp.Alias) else None
        value = item.this if isinstance(item, exp.Alias) else item
        if isinstance(value, exp.Star) or (isinstance(value, exp.Column) and isinstance(value.this, exp.Star)):
            out.append(Projection(name="*", kind="star"))
            continue
        if isinstance(value, exp.Column):
            path = _path(value, tables, schema)
            name = alias or path
            if path in group_keys:
                out.append(Projection(name=name, kind="group", path=path, group_index=group_keys.index(path)))
            elif alias and alias in group_keys:
                out.append(Projection(name=name, kind="group", path=path, group_index=group_keys.index(alias)))
            else:
                out.append(Projection(name=name, kind="field", path=path))
            continue
        text = _bare_sql(value, dialect)
        if value.find(exp.AggFunc) is not None:
            keys = tuple(dict.fromkeys(k for k in (alias, text, text.upper()) if k))
            count_star = isinstance(value, exp.Count) and isinstance(value.this, exp.Star)
            approximate = any(isinstance(count.this, exp.Distinct) for count in value.find_all(exp.Count))
            out.append(Projection(name=alias or text, kind="agg", agg_keys=keys, count_star=count_star,
                                  value_accuracy="approximate" if approximate else None))
            continue
        own = _func_alias(value)
        matched = next((i for i, g in enumerate(group_exprs) if g == value), None)
        if matched is not None:
            out.append(Projection(name=alias or own or text, kind="group", group_index=matched))
        else:
            out.append(Projection(name=alias or text, kind="field", path=text))
    return tuple(out), len(group_exprs)


def rewrite_for_wire(sql: str, *, schema: str, flavor: str, max_limit: int | None = None,
                     verified_window: tuple[int, int] | None = None,
                     verified_bucket_limit: int | None = None) -> WireSql:
    """发出前的唯一改写。返回改写后的原文与 nlpcn 拍平响应要用的 SELECT 形状。"""
    dialect = dialect_of(flavor)
    text = str(sql).strip().rstrip(";").rstrip()
    root = _parse(text, dialect)
    if not isinstance(root, exp.Select):
        raise RewriteError("Elasticsearch 只执行单条 SELECT 查询")
    distinct_rewritten = False
    # Preserve the first request. A verified window can recover a partial
    # detail result by changing only the top-level numeric LIMIT token.
    edits, removed = _schema_edits(root, text, schema)
    capped_limit = None
    requested_limit = None
    limit = root.args.get("limit")
    value = limit.expression if limit is not None else None
    if isinstance(value, exp.Literal) and not value.is_string:
        try:
            requested_limit = int(value.this)
        except ValueError:
            pass
    from_ = root.args.get("from") or root.args.get("from_")
    from_subquery = bool(from_ is not None and from_.find(exp.Subquery) is not None)
    projections, depth = _projections(root, dialect, schema)
    aggregate = depth > 0 or _has_aggregate(root)
    tables = tuple(root.find_all(exp.Table))
    if verified_window is not None:
        maximum, attempted = verified_window
        if (requested_limit == attempted and 0 < maximum < attempted and isinstance(limit, exp.Limit)
                and isinstance(value, exp.Literal) and "start" in value.meta and "end" in value.meta
                and len(tables) == 1 and not aggregate and not root.args.get("joins")
                and not any(root.args.get(key) for key in ("offset", "distinct", "with", "with_", "having", "qualify"))
                and root.find(exp.Subquery, exp.Window) is None):
            edits.append((int(value.meta["start"]), int(value.meta["end"]) + 1, str(maximum)))
            capped_limit = maximum
    if flavor == "nlpcn":
        for ident in root.find_all(exp.Identifier):
            if not ident.args.get("quoted") or id(ident) in removed:
                continue
            if not _NLPCN_NAME.match(ident.name):
                raise RewriteError(f"nlpcn 不能查询名字里含空格、引号或标点的字段 / 索引：{ident.name}")
            start, end = _span(ident)
            edits.append((start, end, ident.name))
    group = root.args.get("group")
    simple_count_source = (
        len(tables) == 1
        and not any(root.args.get(key) for key in ("offset", "distinct", "order", "joins", "with", "with_", "having", "qualify"))
        and root.find(exp.Subquery, exp.Window) is None
    )
    simple_count = not group and simple_count_source and len(projections) == 1 and projections[0].count_star
    simple_count_group = bool(
        depth == 1 and group is not None and isinstance(group.expressions[0], exp.Column)
        and not any(group.args.get(key) for key in ("rollup", "cube", "grouping_sets"))
        and simple_count_source and any(p.count_star for p in projections)
        and all(p.kind == "group" or p.count_star for p in projections)
    )
    if (simple_count_group and verified_bucket_limit is not None and requested_limit is not None
            and 0 < verified_bucket_limit < requested_limit and isinstance(limit, exp.Limit)
            and isinstance(value, exp.Literal) and "start" in value.meta and "end" in value.meta):
        edits.append((int(value.meta["start"]), int(value.meta["end"]) + 1, str(verified_bucket_limit)))
        capped_limit = verified_bucket_limit
    order = root.args.get("order")
    sort_columns = ()
    if order and all(isinstance(key.this, exp.Column) for key in order.expressions):
        sort_columns = tuple((key.this.name, key.args.get("desc") is True)
                             for key in order.expressions)
    scroll_detail = (
        len(tables) == 1 and isinstance(getattr(from_, "this", None), exp.Table)
        and not aggregate and not any(root.args.get(key) for key in (
            "offset", "distinct", "joins", "with", "with_", "having", "qualify", "hint",
        ))
        and root.find(exp.Subquery, exp.Window) is None
        and (limit is None or requested_limit is not None and requested_limit > 0)
        and all(p.kind == "star" or p.kind == "field" and p.path for p in projections)
        and (len(projections) == 1 or all(p.kind != "star" for p in projections))
        and (order is None or bool(sort_columns))
    )
    return WireSql(
        text=_apply(text, edits),
        has_limit=root.args.get("limit") is not None,
        aggregate=aggregate,
        from_subquery=from_subquery,
        projections=projections,
        group_depth=depth,
        distinct_rewritten=distinct_rewritten,
        relations=tuple(dict.fromkeys(table.name for table in tables)),
        capped_limit=capped_limit,
        requested_limit=requested_limit,
        simple_count_group=simple_count_group,
        simple_count=simple_count,
        ordered=order is not None,
        count_all=(simple_count and root.args.get("where") is None and limit is None
                   and root.args.get("hint") is None and not any(node.comments for node in root.walk())),
        sort_columns=sort_columns,
        scroll_detail=scroll_detail,
        has_where=root.args.get("where") is not None,
    )
