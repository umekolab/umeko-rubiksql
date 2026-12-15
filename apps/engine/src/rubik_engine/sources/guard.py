"""只读 SQL 守卫。

任一失败即拒绝并把原因作为字符串返回（不是异常），由调用方转给模型。这里只做 sqlglot 层面的判定：
是否单条只读查询、类型不支持的语法（按 ``SqlTraits`` 的能力位）、引用的表是否在范围内、无顶层 LIMIT 时注入行数上限。
方言、引号、大小写都从 ``SqlTraits`` 取，这里不认识任何数据源类型。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect, NormalizationStrategy
from sqlglot.errors import ParseError, TokenError

from .kinds.engine import resolve
from .kinds.model import SqlTraits
from .identifier_case import sql_case

__all__ = ["GuardResult", "check_sql", "folds_upper", "is_select_like"]

_ROOT_TYPES: tuple[type[exp.Expression], ...] = (exp.Select, exp.Union, exp.Except, exp.Intersect)
_BANNED_FUNCTIONS: frozenset[str] = frozenset(
    {"pg_sleep", "sleep", "sleepeachrow", "benchmark", "load_file", "readfile", "writefile", "system", "reflect", "java_method", "load_extension"}
)
_BANNED_PREFIXES: tuple[str, ...] = ("dbms_", "utl_", "xp_", "xpath")
_BANNED_CLAUSES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\binto\s+(outfile|dumpfile)\b"), "INTO OUTFILE / DUMPFILE"),
    (re.compile(r"(?i)\bfor\s+(update|share|no\s+key\s+update|key\s+share)\b"), "FOR UPDATE / FOR SHARE"),
    (re.compile(r"(?i)\block\s+in\s+share\s+mode\b"), "LOCK IN SHARE MODE"),
    (re.compile(r"(?i)^\s*lock\b"), "LOCK"),
)
_WRITE_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.Merge,
    exp.Command,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Set,
    exp.Lock,
    exp.Into,
    # Hive / Spark 的 SELECT TRANSFORM … USING 'script'：执行外部脚本的入口
    exp.QueryTransform,
)
#: ``select_functions`` 为假时 SELECT 列表里仍允许的聚合
_PLAIN_AGGREGATES: tuple[type[exp.Expression], ...] = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)
_BARE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class GuardResult:
    ok: bool
    sql: str
    error: str | None = None
    #: 语句引用的物理表（已补全 schema 的写法）。
    tables: tuple[str, ...] = field(default=())
    #: 拒绝原因的分类：``permission_denied`` 表示引用了存在但无权限的表；其余拒绝为 None（调用方按 ``rejected`` 处理）。
    code: str | None = None
    #: 无权限的表（``denied_tables`` 里的写法）。
    denied: tuple[str, ...] = field(default=())
    #: 已确认同 catalog 后可实际执行的 SQL；不含守卫自动注入的预览 LIMIT。
    execution_sql: str | None = None


def _reject(sql: str, message: str) -> GuardResult:
    return GuardResult(ok=False, sql=sql, error=message)


def check_sql(sql: str, *, traits: SqlTraits, connection: Mapping[str, Any], allowed_tables: set[str], max_rows: int,
              denied_tables: set[str] | frozenset[str] = frozenset(), label: str = "数据库") -> GuardResult:
    """校验并改写一条 SQL。

    Args:
        sql: 模型给出的 SQL。
        traits: 数据源类型的 SQL 特性（``kinds.get(kind).sql``）：方言、引号、大小写、能力位。
        connection: 这条连接（按连接算的特性用它，如 ES 的 SQL 风味）。
        allowed_tables: 范围内的表，形如 ``schema.table``（远端）或 ``table``（SQLite）。
        denied_tables: 知识库里存在但当前用户无权限的表（同一写法）。引用它们时以 ``permission_denied`` 拒绝，
            并把全部无权限的表一次列出，让模型据此换路而不是逐张试错。
        max_rows: 无顶层 LIMIT 时注入 ``LIMIT max_rows + 1``（不超过 ``traits.max_limit``）。
        label: 类型名（``KindDef.label``），只用在给模型的错误句里。
    """
    traits = traits.for_connection(connection)
    dialect = resolve(traits.sqlglot_dialect, connection)
    quote = resolve(traits.identifier_quote, connection)
    text = str(sql or "").strip().rstrip(";").strip()
    if not text:
        return _reject(sql, "SQL 为空。")
    if max_rows < 0:
        return _reject(sql, "max_rows 不能为负。")
    stripped = _strip_comments_and_strings(text)
    if ";" in stripped:
        return _reject(sql, "一次只能执行一条语句，不要用分号连接多条 SQL。")
    for pattern, clause in _BANNED_CLAUSES:
        if pattern.search(stripped):
            return _reject(sql, f"不允许 {clause}：只能执行只读查询。")

    try:
        statements = sqlglot.parse(text, read=dialect)
    except (ParseError, TokenError) as exc:
        return _reject(sql, f"SQL 无法解析：{_first_line(str(exc))}")
    except Exception as exc:  # noqa: BLE001 —— sqlglot 偶发的其他异常一律按解析失败处理
        return _reject(sql, f"SQL 无法解析：{type(exc).__name__}")
    statements = [stmt for stmt in statements if stmt is not None]
    if len(statements) != 1:
        return _reject(sql, "一次只能执行一条语句。")
    root = statements[0]
    if isinstance(root, exp.With):
        root = root.this
    if not isinstance(root, _ROOT_TYPES):
        return _reject(sql, "只能执行 SELECT / WITH … SELECT 只读查询。")

    for node in root.walk():
        if isinstance(node, _WRITE_NODES):
            return _reject(sql, f"不允许 {type(node).__name__.upper()}：只能执行只读查询。")
        if isinstance(node, exp.Func):
            banned = _banned_function(node)
            if banned is not None:
                return _reject(sql, f"不允许调用函数 {banned}。")
        clause = _banned_query_clause(node)
        if clause is not None:
            return _reject(sql, f"不允许 {clause} 子句：查询设置与输出格式由系统控制，去掉它再执行。")

    if traits.ascii_bare_identifiers:
        bare = list(dict.fromkeys(i.name for i in root.find_all(exp.Identifier) if not i.args.get("quoted") and not _BARE_IDENTIFIER.match(i.name)))
        if bare:
            word = "反引号" if quote == "`" else "双引号"
            return _reject(sql, f"{label} 不认没加{word}的中文名：{'、'.join(bare)}。把表名、列名和别名写成 {'、'.join(f'{quote}{n}{quote}' for n in bare)} 再执行。")

    unsupported = _unsupported_syntax(root, traits, label)
    if unsupported is not None:
        return _reject(sql, unsupported)
    mysql_policy = traits.identifier_case == "mysql-server"
    identifier_case = sql_case(traits, connection) if mysql_policy else None
    case_sensitive = identifier_case != "insensitive" if mysql_policy else not traits.case_insensitive_names
    sqlite_like = traits.scope_provider == "sqlite"

    # SQLGlot's scope resolver distinguishes physical tables from CTE references,
    # including quoted CTE names. A global folded alias set can hide a real table.
    physical_tables = None
    cte_names = {cte.alias_or_name.casefold() for cte in root.find_all(exp.CTE)}
    if mysql_policy:
        from sqlglot.optimizer.scope import Scope, traverse_scope
        from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
        scoped = root.copy()
        if identifier_case == "insensitive":
            normalize_identifiers(scoped, dialect=dialect)
        try:
            physical = [node for scope in traverse_scope(scoped)
                        for node, source in scope.selected_sources.values() if not isinstance(source, Scope)]
        except Exception:
            return _reject(sql, "查询中的表或别名无法确定。")
        physical_tables = {node.sql(dialect=dialect) for node in physical}
    referenced: list[str] = []
    denied_hits: list[str] = []
    scope_error: str | None = None
    changed = False
    catalog_changed = False
    configured_catalog = connection.get("catalog") if traits.scope_provider == "trino" else None
    known_catalog = configured_catalog if isinstance(configured_catalog, str) and configured_catalog.strip() else None
    for table in list(root.find_all(exp.Table)):
        if not isinstance(table.this, exp.Identifier):
            return _reject(sql, "不允许在 FROM 中使用表函数或表达式，只能引用范围内的表。")
        name = table.name
        schema = table.args.get("db")
        if physical_tables is None:
            if schema is None and name.casefold() in cte_names:
                continue
        else:
            normalized_table = table.copy()
            if identifier_case == "insensitive":
                normalize_identifiers(normalized_table, dialect=dialect)
            if normalized_table.sql(dialect=dialect) not in physical_tables:
                continue
        had_catalog = table.args.get("catalog") is not None
        resolved = _resolve_table(table, dialect=dialect, quote=quote, case_sensitive=case_sensitive, sqlite_like=sqlite_like, allowed=allowed_tables, identifier_case=identifier_case, known_catalog=known_catalog)
        if isinstance(resolved, str):
            # 不在允许范围：先看是不是「存在但无权限」，把所有这类表收齐后统一报告
            if denied_tables:
                blocked = _resolve_table(table, dialect=dialect, quote=quote, case_sensitive=case_sensitive, sqlite_like=sqlite_like,
                                         allowed=set(denied_tables), identifier_case=identifier_case, known_catalog=known_catalog)
                if not isinstance(blocked, str):
                    if blocked[0] not in denied_hits:
                        denied_hits.append(blocked[0])
                    continue
            scope_error = scope_error or resolved
            continue
        qualified, mutated = resolved
        changed = changed or mutated
        catalog_changed = catalog_changed or had_catalog
        if qualified not in referenced:
            referenced.append(qualified)
    if denied_hits:
        return GuardResult(ok=False, sql=sql, error=f"没有 {'、'.join(denied_hits)} 表的访问权限。", code="permission_denied", denied=tuple(denied_hits))
    if scope_error is not None:
        return _reject(sql, scope_error)

    execution_sql = root.sql(dialect=dialect) if catalog_changed else None
    if root.args.get("limit") is None:
        limit = max_rows + 1 if traits.max_limit is None else min(max_rows + 1, traits.max_limit)
        root = root.limit(limit)
        changed = True
    final_sql = root.sql(dialect=dialect) if changed else text
    if changed and isinstance(statements[0], exp.With):
        final_sql = statements[0].sql(dialect=dialect)
    return GuardResult(ok=True, sql=final_sql, tables=tuple(referenced), execution_sql=execution_sql)


def is_select_like(sql: str, dialect: str) -> bool:
    """最后一道保险：单条、根节点是查询、无写节点与禁用函数。Hive 游标在发往服务端前再核一次。"""
    text = str(sql or "").strip().rstrip(";").strip()
    if not text or ";" in _strip_comments_and_strings(text):
        return False
    try:
        statements = [stmt for stmt in sqlglot.parse(text, read=dialect) if stmt is not None]
    except Exception:  # noqa: BLE001
        return False
    if len(statements) != 1:
        return False
    root = statements[0]
    if isinstance(root, exp.With):
        root = root.this
    if not isinstance(root, _ROOT_TYPES):
        return False
    for node in root.walk():
        if isinstance(node, _WRITE_NODES):
            return False
        if isinstance(node, exp.Func) and _banned_function(node) is not None:
            return False
        if _banned_query_clause(node) is not None:
            return False
    return True


# --------------------------------------------------------------------------- 内部


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else "未知错误"


def _strip_comments_and_strings(text: str) -> str:
    """把字符串与注释挖空（保留换行），用于文本层的粗筛，避免误伤字面量里的分号或关键字。"""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                if text[i] == quote:
                    if i + 1 < n and text[i + 1] == quote:
                        i += 2
                        continue
                    break
                i += 1
            out.append(" ")
            i += 1
        elif text.startswith("--", i):
            while i < n and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            out.append(" ")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _banned_function(node: exp.Func) -> str | None:
    if isinstance(node, exp.Anonymous):
        name = str(node.name or "").casefold()
    else:
        name = str(node.sql_name() or type(node).__name__).casefold()
    qualified = name
    parent = node.parent
    if isinstance(parent, exp.Dot) and parent.expression is node:
        qualified = f"{parent.this.sql().casefold()}.{name}"
    for candidate in (name, qualified):
        if candidate in _BANNED_FUNCTIONS or candidate.startswith(_BANNED_PREFIXES):
            return candidate
    return None


def _banned_query_clause(node: exp.Expression) -> str | None:
    """ClickHouse 的 ``SELECT … SETTINGS`` 能在查询里改掉超时等限制，``FORMAT`` 会改变结果的传输格式：两者都不给模型用。"""
    if isinstance(node, exp.Select):
        if node.args.get("settings"):
            return "SETTINGS"
        if node.args.get("format"):
            return "FORMAT"
    return None


def folds_upper(dialect: str) -> bool:
    """未加引号的标识符是否折成大写（Oracle 一类）；按 sqlglot 方言自己的规则，取不到方言当小写。"""
    try:
        return Dialect.get_or_raise(dialect).NORMALIZATION_STRATEGY is NormalizationStrategy.UPPERCASE
    except Exception:  # noqa: BLE001
        return False


def _normalize(identifier: exp.Identifier, dialect: str, identifier_case: str | None = None) -> str:
    """未加引号的标识符按方言折叠大小写：折大写的方言（Oracle）大写，其余小写；加引号的原样。"""
    name = identifier.name
    if identifier.args.get("quoted"):
        return name
    if identifier_case == "exact":
        return name
    if identifier_case == "lower":
        return name.lower()
    return name.upper() if folds_upper(dialect) else name.lower()


def _unsupported_syntax(root: exp.Expression, traits: SqlTraits, label: str) -> str | None:
    """能力位为假的语法逐类拒绝；给模型的一句说清不支持什么、该怎么改写。七种关系型 / 大数据类型全部支持，不会走到这里。"""
    nodes = list(root.walk())
    if not traits.join and any(isinstance(n, exp.Join) for n in nodes):
        return f"{label} 不支持 JOIN：每条查询只能读一张表。跨表的问题请分别查询，再在回答里合并结果。"
    if not traits.cte and any(isinstance(n, (exp.With, exp.CTE)) for n in nodes):
        return f"{label} 不支持 WITH（CTE）：每条查询只能读一张表，请拆成几条单表查询分别执行。"
    if not traits.union and any(isinstance(n, (exp.Union, exp.Intersect, exp.Except)) for n in nodes):
        return f"{label} 不支持 UNION / INTERSECT / EXCEPT：请分别查询，再在回答里合并结果。"
    if not traits.window and any(isinstance(n, exp.Window) for n in nodes):
        return f"{label} 不支持窗口函数（… OVER (…)）：改用 GROUP BY 聚合，排名、累计、占比在回答里计算。"
    for node in nodes:
        if not isinstance(node, exp.Subquery) or not isinstance(node.this, exp.Query):
            continue
        in_from = isinstance(node.parent, (exp.From, exp.Join))
        if in_from and not traits.subquery_in_from:
            return f"{label} 不支持 FROM 里的子查询：直接查询表，必要时分成几条查询。"
        if not in_from and not traits.subquery_in_where:
            return f"{label} 不支持条件或选择列表里的子查询（IN (SELECT …) 等）：先单独查出取值，再把值写进条件。"
    if not traits.offset and any(isinstance(n, exp.Offset) for n in nodes):
        return f"{label} 不支持 OFFSET：只用 LIMIT 取前若干行。"
    if not traits.like_escape and any(isinstance(n, exp.Escape) for n in nodes):
        return f"{label} 不支持 LIKE … ESCAPE：去掉 ESCAPE，换一种不需要转义的写法。"
    if not traits.select_functions:
        if any(isinstance(n, (exp.Cast, exp.Case, exp.If)) for n in nodes):
            return f"{label} 不支持 CAST / CASE：只选原始列，换算与分档在回答里做。"
        for select in (n for n in nodes if isinstance(n, exp.Select)):
            for item in select.expressions:
                value = item.this if isinstance(item, exp.Alias) else item
                if isinstance(value, (exp.Column, exp.Star, exp.Literal)) or (
                        isinstance(value, _PLAIN_AGGREGATES) and _plain_argument(value)):
                    continue
                return (f"{label} 不支持在 SELECT 里写函数或表达式（{value.sql()}）：只能选列，"
                        "或对列做 COUNT / SUM / AVG / MIN / MAX / COUNT(DISTINCT 列)；换算在回答里做。")
    if not traits.order_by_agg_expr:
        for select in (n for n in nodes if isinstance(n, exp.Select)):
            clauses = [o.this for o in (select.args.get("order").expressions if select.args.get("order") else [])]
            if select.args.get("having") is not None:
                clauses.append(select.args["having"].this)
            if any(c.find(exp.AggFunc) is not None for c in clauses):
                return (f"{label} 的 ORDER BY / HAVING 不能直接写聚合：先在 SELECT 里起别名（如 COUNT(*) AS n），"
                        "再按别名排序或过滤（ORDER BY n DESC、HAVING n > 10）。")
    # Explicit LIMIT bounds are applied by the source adapter, which also
    # reports the actual bound and whether the returned result may be truncated.
    return None


def _plain_argument(aggregate: exp.Expression) -> bool:
    """聚合的参数只能是列、* 或 DISTINCT 列。"""
    argument = aggregate.this
    if isinstance(argument, exp.Distinct):
        return all(isinstance(e, exp.Column) for e in argument.expressions)
    return argument is None or isinstance(argument, (exp.Column, exp.Star))


def _resolve_table(table: exp.Table, *, dialect: str, quote: str, case_sensitive: bool, sqlite_like: bool,
                   allowed: set[str], identifier_case: str | None = None, known_catalog: str | None = None) -> tuple[str, bool] | str:
    """返回 ``(规范化后的表名, 是否改写了 SQL)``，或一条拒绝原因。

    ``case_sensitive``：名字区分大小写（Oracle）；``sqlite_like``：单文件库，表名不带 schema（只认 main / temp）。
    """
    name = _normalize(table.this, dialect, identifier_case)
    schema_node = table.args.get("db")
    catalog_node = table.args.get("catalog")
    def fold(value: str) -> str:
        return value if case_sensitive else value.casefold()

    if catalog_node is not None:
        if not isinstance(catalog_node, exp.Identifier) or known_catalog is None:
            return "当前连接的 catalog 未确定，不允许带 catalog 的三段式表名，请只用 schema.table。"
        if fold(_normalize(catalog_node, dialect, identifier_case)) != fold(known_catalog):
            return "表的 catalog 与当前连接不一致，不在允许范围内。"

    if sqlite_like:
        if schema_node is not None and _normalize(schema_node, dialect) not in ("main", "temp"):
            return f"表 {table.sql()} 不在允许范围内。"
        allowed_names = {fold(item.split(".")[-1]) for item in allowed}
        if fold(name) not in allowed_names:
            prefix, _, rest = name.partition(".")
            if schema_node is None and rest and fold(prefix) in ("main", "temp") and fold(rest) in allowed_names:
                return f'表名 "{name}" 被整体加了引号，SQLite 会当成一张叫 {name} 的表；请写成 {prefix}."{rest}" 或 "{rest}"。'
            return f"表 {name} 不在允许范围内。"
        return name, False

    allowed_pairs: dict[str, str] = {}
    for item in allowed:
        if "." not in item:
            continue
        schema, _, tbl = item.rpartition(".")
        key = f"{fold(schema)}.{fold(tbl)}"
        if identifier_case is not None and key in allowed_pairs and allowed_pairs[key] != item:
            return "允许范围内有大小写无法区分的表名，请使用明确的源表映射。"
        allowed_pairs[key] = item
    if schema_node is not None:
        schema = _normalize(schema_node, dialect, identifier_case)
        key = f"{fold(schema)}.{fold(name)}"
        if key not in allowed_pairs:
            return f"表 {schema}.{name} 不在允许范围内。"
        if catalog_node is not None:
            table.set("catalog", None)
        return allowed_pairs[key], catalog_node is not None
    candidates = [value for key, value in allowed_pairs.items() if key.split(".", 1)[1] == fold(name)]
    if not candidates:
        prefix, _, rest = name.partition(".")
        if rest and f"{fold(prefix)}.{fold(rest)}" in allowed_pairs:
            return f"表名 {quote}{name}{quote} 被整体加了引号，数据库会当成一张叫 {name} 的表；请把 schema 与表名分开加引号，写成 {prefix}.{quote}{rest}{quote}。"
        return f"表 {name} 不在允许范围内。"
    if len(candidates) > 1:
        return f"表名 {name} 在多个 Schema 中存在（{', '.join(sorted(candidates))}），请写成 schema.table。"
    schema, _, _tbl = candidates[0].rpartition(".")
    table.set("db", exp.to_identifier(schema, quoted=case_sensitive or not schema.islower()))
    return candidates[0], True
