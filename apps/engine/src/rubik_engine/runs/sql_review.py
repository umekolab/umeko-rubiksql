"""run_sql 执行前的两道写法检查：类型不同的列直接比较、本次提问里已经执行过的查询再执行一遍。

这两种是模型探查陌生库时最浪费的写法（09-20 客户现场：拿版本号字符串等于时间列去整表 COUNT；
上一条刚算完的子查询在下一条里原样再算一遍，每条都要等满 120 秒超时）。
把检查结果作为提示交给模型，查询照常执行。解析失败、查不到列类型或无法确认重复时不提示。
文本日期与日期样式字面值直接比较时只给出存储格式提醒，不拒绝执行。
只读守卫仍在 sources/guard.py，这里不替代它。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

import sqlglot
from sqlglot import exp

#: 列类型归成三族，跨族比较时提示模型核对数据库的转换规则。
_FAMILIES: dict[str, frozenset[str]] = {
    "文本": frozenset({"char", "varchar", "nchar", "nvarchar", "text", "tinytext", "mediumtext", "longtext", "string",
                     "clob", "nclob", "varchar2", "nvarchar2", "character", "bpchar", "enum", "set", "json", "uuid"}),
    "数值": frozenset({"int", "integer", "bigint", "smallint", "tinyint", "mediumint", "decimal", "numeric", "float", "double",
                     "real", "number", "int2", "int4", "int8", "float4", "float8", "money", "serial", "bigserial", "dec",
                     "fixed", "boolean", "bool", "bit"}),
    "日期时间": frozenset({"date", "datetime", "timestamp", "time", "year", "timestamptz", "timetz", "datetime2",
                       "smalldatetime", "interval"}),
}
_COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)

#: (table_ref, column) -> 原始类型文本；table_ref 是 SQL 里写的表名（可能带 schema），大小写按调用方处理
TypeLookup = Callable[[str, str], str | None]

#: 各数据库语句超时的报错特征（MySQL 3024、PostgreSQL statement_timeout、Oracle ORA-01013、引擎自己的守卫等）
_TIMEOUT_MARKS = re.compile(r"3024|maximum statement execution time|statement timeout|canceling statement|ORA-01013|"
                            r"timed? ?out|query_timeout|超时", re.IGNORECASE)
#: 超时之后附给模型的话：不要原样重试，换小样本探查
TIMEOUT_GUIDANCE = ("这条查询超过 {seconds:g} 秒被中止。保持本块业务定义、统计期间、指标公式和最终结果范围不变，改写为开销更小的查询后再执行；不要原样重试。"
                    "可以先聚合再关联、移除不必要的关联或重复扫描；以下小样本只用于诊断，不能代替最终统计结果。"
                    "如果是在验证两张表能不能对上：先从一张表 LIMIT 20 取键值，"
                    "用 IN 到另一张表查是否存在（毫秒级）；确认对得上再做完整计数，并把过滤条件（产品、时间范围等）写进两边。"
                    "同一个表或视图再次超时时，先用 SELECT 一列 FROM 它 LIMIT 10 探一下它本身能不能读。")
#: 同一个对象在超时查询里出现到这个次数，就点名提醒模型先做 LIMIT 探针
_PROBE_HINT_AFTER = 2
#: LIMIT 不超过这个数的单表无条件读取可直接交给调用方执行，不重复自动试读。
_PROBE_LIMIT = 100
PROBE_HINT = ("{objects} 在本次提问里已经各超时 {n} 次。先对它执行 SELECT 一两列 FROM 它 LIMIT 10 探一下："
              "能返回时，再带过滤条件、拆开分步查；如果仍然超时，可缩小查询范围，或检查源库是否繁忙。")


def looks_like_timeout(error: str) -> bool:
    return bool(_TIMEOUT_MARKS.search(error or ""))


def _full_name(table: exp.Table) -> str:
    return ".".join(part for part in (table.catalog, table.db, table.name) if part).lower()


def objects_of(sql: str, dialect: str) -> set[str]:
    """语句里引用的全部表/视图（小写、按 SQL 里写的限定名）。"""
    statement = _parse(sql, dialect)
    if statement is None:
        return set()
    return {name for name in (_full_name(t) for t in statement.find_all(exp.Table)) if name}


def probe_target(sql: str, dialect: str) -> str | None:
    """`SELECT 列 FROM 单个对象 LIMIT n`（n ≤ 100，无 WHERE/JOIN/GROUP/聚合/子查询）→ 该对象；其它语句返回 None。"""
    statement = _parse(sql, dialect)
    if not isinstance(statement, exp.Select):
        return None
    tables = list(statement.find_all(exp.Table))
    nested = any(select is not statement for select in statement.find_all(exp.Select))
    if len(tables) != 1 or nested or statement.args.get("joins") or statement.args.get("where") or statement.args.get("group"):
        return None
    if any(statement.find_all(exp.AggFunc)):
        return None
    limit = statement.args.get("limit")
    value = limit.expression if isinstance(limit, exp.Limit) else None
    if not (isinstance(value, exp.Literal) and value.is_int and int(value.this) <= _PROBE_LIMIT):
        return None
    return _full_name(tables[0]) or None


def note_timeout(sql: str, dialect: str, counts: dict[str, int], seconds: int) -> str:
    """模型查询超时只累计次数并给建议，不写入试读冷却、不禁止后续查询。"""
    repeated = []
    for name in sorted(objects_of(sql, dialect)):
        counts[name] = counts.get(name, 0) + 1
        if counts[name] >= _PROBE_HINT_AFTER:
            repeated.append(name)
    if not repeated:
        return ""
    return PROBE_HINT.format(objects="、".join(repeated), n=min(counts[name] for name in repeated))


def type_family(raw: str | None) -> str | None:
    """VARCHAR(36) → 文本；DATETIME → 日期时间；认不出的返回 None（放行）。"""
    base = re.split(r"[\s(]", (raw or "").strip().lower(), maxsplit=1)[0]
    if base.startswith("unsigned "):
        base = base[9:]
    for family, names in _FAMILIES.items():
        if base in names:
            return family
    return None


def _parse(sql: str, dialect: str) -> exp.Expression | None:
    try:
        parsed = sqlglot.parse_one(sql, read=dialect)
    except Exception:  # noqa: BLE001 —— 解析不了的交给只读守卫去报
        return None
    return parsed


def _table_refs(statement: exp.Expression) -> dict[str, str] | None:
    """别名（或裸表名）→ 表引用文本（schema.table）。同一个别名指向两张不同的表时返回 None（不猜）。"""
    refs: dict[str, str] = {}
    for table in statement.find_all(exp.Table):
        full = ".".join(part for part in (table.catalog, table.db, table.name) if part)
        if not full:
            continue
        for key in {table.alias_or_name.lower(), table.name.lower()}:
            if refs.get(key, full) != full:
                return None
            refs[key] = full
    return refs


def review_types(sql: str, dialect: str, lookup: TypeLookup) -> str | None:
    """两侧裸列类型分属不同族时返回提示。"""
    statement = _parse(sql, dialect)
    if statement is None:
        return None
    refs = _table_refs(statement)
    if not refs:
        return None
    sole = next(iter(refs.values())) if len(set(refs.values())) == 1 else None
    for node in statement.find_all(*_COMPARISONS):
        left, right = node.this, node.expression
        if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
            continue
        sides = []
        for column in (left, right):
            table = refs.get(column.table.lower()) if column.table else sole
            raw = lookup(table, column.name) if table else None
            sides.append((column, raw, type_family(raw)))
        (lc, lraw, lfam), (rc, rraw, rfam) = sides
        if lfam and rfam and lfam != rfam:
            return (f"列 {lc.sql(dialect=dialect)}（{lraw}，{lfam}）与 {rc.sql(dialect=dialect)}（{rraw}，{rfam}）类型不同，"
                    "数据库可能做隐式转换，影响匹配结果或索引使用。请结合本次结果判断是否需要显式 CAST。")
    return None


def _normalized(node: exp.Expression, dialect: str) -> str:
    engine = sqlglot.Dialect.get_or_raise(dialect)
    normalized = node.copy()
    for identifier in normalized.find_all(exp.Identifier):
        if not identifier.quoted:
            engine.normalize_identifier(identifier)
    return normalized.sql(dialect=dialect, comments=False)


def review_hints(sql: str, dialect: str, lookup: TypeLookup, *,
                 kind: str | None = None, table_rows: Callable[[str], int | None] | None = None,
                 large_index_rows: int = 100_000) -> list[str]:
    """文本列直接比较日期样式字符串及大索引前导通配 LIKE 提示，不作为拒绝理由。"""
    statement = _parse(sql, dialect)
    if statement is None:
        return []
    refs = _table_refs(statement)
    if not refs:
        return []
    sole = next(iter(refs.values())) if len(set(refs.values())) == 1 else None
    hints: dict[str, str] = {}
    for node in statement.find_all(*_COMPARISONS):
        column, literal = node.this, node.expression
        if isinstance(literal, exp.Column):
            column, literal = literal, column
        if not (isinstance(column, exp.Column) and isinstance(literal, exp.Literal) and literal.is_string):
            continue
        if not re.fullmatch(r"\d{4}([-/.])\d{1,2}\1\d{1,2}(?:[ T].*)?", literal.this):
            continue
        table = refs.get(column.table.lower()) if column.table else sole
        raw = lookup(table, column.name) if table else None
        if type_family(raw) != "文本":
            continue
        shown = column.sql(dialect=dialect)
        hints[shown] = (f"列 {shown}（{raw}）是文本，与日期样式字符串直接比较可能按字典序而非时间顺序判断。"
                        "请用 get_col_info 核对日期存储格式，必要时 LIMIT 读取少量原值；"
                        "确认分隔符、年月日补零及时间部分一致，或按实际存储格式显式解析为日期后再比较。此提示不阻止执行。")
    if kind == "elasticsearch" and table_rows is not None:
        for like_node in statement.find_all(exp.Like, exp.ILike):
            pattern = like_node.expression
            if not (isinstance(pattern, exp.Literal) and pattern.is_string and pattern.this.startswith("%")):
                continue
            target_col = like_node.this
            table = (refs.get(target_col.table.lower()) if isinstance(target_col, exp.Column) and target_col.table else sole)
            if not table:
                continue
            rows = table_rows(table)
            if rows is not None and rows >= large_index_rows:
                shown = target_col.sql(dialect=dialect) if isinstance(target_col, exp.Expression) else table
                hints[f"es_like:{table}:{shown}"] = (
                    f"索引 {table} 文档规模约 {rows:,} 条，对 {shown} 使用前导通配符 LIKE '%...%' 会触发全词典通配扫描，开销高且可能超时；"
                    "若需全文检索建议优先使用 MATCH，或先缩小时间／条件范围。此提示不阻止执行。"
                )
    return list(hints.values())


def _is_correlated(select: exp.Select) -> bool:
    """引用了自己范围之外的表别名 → 相关子查询；同样的文本在不同外层里是合法复用，不算重复。"""
    inside = {t.alias_or_name.lower() for t in select.find_all(exp.Table)} | {t.name.lower() for t in select.find_all(exp.Table)}
    return any(column.table and column.table.lower() not in inside for column in select.find_all(exp.Column))


def _units(sql: str, dialect: str) -> Iterable[tuple[str, str]]:
    """整条语句 + 最外层投影的不相关标量 SELECT；派生表和 CTE 可用于后续读取。"""
    statement = _parse(sql, dialect)
    if statement is None:
        return []
    units = [(_normalized(statement, dialect), statement.sql(dialect=dialect))]
    for select in statement.find_all(exp.Select):
        if select is statement or _is_correlated(select) or not _is_projected_scalar(select, statement):
            continue
        units.append((_normalized(select, dialect), select.sql(dialect=dialect)))
    return units


def review_repeats(sql: str, dialect: str, executed: dict[str, str]) -> str | None:
    """提示整条语句或直接返回的标量统计看起来重复。"""
    for key, shown in _units(sql, dialect):
        previous = executed.get(key)
        if previous is not None:
            return (f"这段查询在本次提问里已经执行过，上次结果：{previous}。本次查询也已执行，请以本次实际结果为准。"
                    f"重复的部分：{shown[:300]}")
    return None


def _is_projected_scalar(select: exp.Select, statement: exp.Expression) -> bool:
    """`SELECT (子查询) AS x, …`：子查询直接出现在最外层投影里，它的结果就是语句结果的一列。"""
    node = select.parent
    while isinstance(node, exp.Subquery | exp.Paren | exp.Alias):
        if node.parent is statement and node.arg_key == "expressions":
            return True
        node = node.parent
    return False


def remember(sql: str, dialect: str, summary: str) -> dict[str, str]:
    """一条成功执行的 run_sql 要记住的键：整条语句，以及最外层投影里的标量子查询（它们的结果模型已经拿到了）。

    FROM 里的派生表、IN 里的键值子查询不记：它们的行从没返回给模型，下一条语句拿它们做新的统计是正常写法，
    拦下来只会让模型白白多走一步（09-20 真机 Q4：同一个 GROUP BY 派生表被连拦三次）。
    """
    statement = _parse(sql, dialect)
    if statement is None:
        return {}
    keys = {_normalized(statement, dialect)}
    for select in statement.find_all(exp.Select):
        if select is not statement and not _is_correlated(select) and _is_projected_scalar(select, statement):
            keys.add(_normalized(select, dialect))
    return dict.fromkeys(keys, summary)


def result_summary(columns: list[str], rows: list[list], row_count: int) -> str:
    """给 review_repeats 用的一行结果摘要：行数 + 第一行的列=值。"""
    if not rows:
        return f"{row_count} 行（空结果）"
    first = "，".join(f"{c}={v}" for c, v in zip(columns, rows[0], strict=False))
    return f"{row_count} 行，第一行：{first[:200]}"
