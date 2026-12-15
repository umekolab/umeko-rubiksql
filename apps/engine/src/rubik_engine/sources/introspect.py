"""内省：用 SQLAlchemy inspector 读表 / 列 / 主键 / 外键，按表范围展开。

Oracle 的 inspector 返回的是归一化（小写）名字，物理名要经 ``dialect.denormalize_name`` 还原；范围匹配与
``meta.json.tables`` 都用物理名。
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import sqlalchemy as sa
from rubiksql_hb.identifiers import RelationIdentifier

from ..hb.database import DatabaseHandle, StepFailure
from ..hb.database.connectors import CONNECTORS
from ..hb.database.net.errors import driver_errors
from . import kinds
from .allowlist import expand_rules, parse_rules
from .readability import read_relation, retry_source_read
from .redact import public_error, redact
from .spec import SourceSpec
from .identifier_case import case_sensitive

#: 逐表读结构有往返延迟的类型：Hive 一张表一次 DESCRIBE；ClickHouse 走 HTTP，每张表 4 次元数据查询，远端（如 Cloud）每次数百毫秒

__all__ = ["AllTablesFailed", "ColumnInfo", "IdentifierCapacityError", "IntrospectError", "Schema", "TableInfo", "introspect", "sample_values"]


class IntrospectError(RuntimeError):
    """内省失败（message 已脱敏）。"""


class IdentifierCapacityError(IntrospectError):
    """源标识符超出知识字段容量；消息由本地校验生成，可直接说明。"""


class AllTablesFailed(IntrospectError):
    """范围里没有可读表。保留全部跳过原因与第一条原始异常。"""

    #: 消息里列出原因的表数
    SHOWN = 3

    def __init__(self, skipped: list[tuple[str, str]], failures: list[Exception],
                 *, skipped_reasons: dict[str, str] | None = None) -> None:
        self.total = len(skipped)
        self.skipped = skipped
        self.failures = failures
        self.skipped_reasons = skipped_reasons or {}
        #: 其中「读不到任何字段」的张数（ES 空索引或字段被权限滤掉）
        self.no_fields = sum(1 for error in failures if getattr(error, "no_readable_fields", False))
        self.samples = skipped[: self.SHOWN]
        entries = self.samples if self.no_fields else skipped
        shown = "；".join(f"{name}（{_short_reason(reason)}）" for name, reason in entries)
        more = f"；另有 {self.total - len(entries)} 张" if self.total > len(entries) else ""
        super().__init__(f"匹配到 {self.total} 张表，结构全部读取失败：{shown}{more}")


def _short_reason(reason: str, limit: int = 200) -> str:
    """已是中文说明的去掉异常类名前缀（驱动原文保留类名）；限制长度。完整原因在第一张表的异常链里。"""
    import re

    text = reason.strip()
    stripped = re.sub(r"^(?:[A-Za-z_][\w.]*\s*:\s*)+", "", text)
    if re.search(r"[\u4e00-\u9fff]", stripped):
        text = stripped
    return text if len(text) <= limit else text[: limit - 1] + "…"


@dataclass(slots=True)
class ColumnInfo:
    name: str
    type: str
    nullable: bool
    pk: bool
    #: 外键指向，形如 ``table.col``；无外键为 None。
    fk_ref: str | None = None
    #: 数据库里的列注释（Hive DESCRIBE 的 comment 列）；没有为 None。
    comment: str | None = None
    #: 原始注释留给知识实体；comment 继续用于去空白后的展示。
    raw_comment: str | None = None
    default: Any = None
    #: 统计结果槽复用依据；从本次已读取的原始类型保留，不参与知识字段。
    profile_type_signature: str | None = None


@dataclass(slots=True)
class TableInfo:
    schema: str | None
    name: str
    columns: list[ColumnInfo] = field(default_factory=list)
    row_count: int | None = None
    is_view: bool = False
    #: 数据库里的表注释；驱动不支持时为 None。
    comment: str | None = None
    raw_comment: str | None = None
    #: 按约束顺序保留物理列名，不能用列顺序代替复合主键顺序。
    primary_key: list[str] = field(default_factory=list)
    #: inspector 形状，所有标识符都是物理名，保留复合键与跨 schema 引用。
    foreign_keys: list[dict[str, Any]] = field(default_factory=list)
    row_count_estimate: int | None = None
    #: 源库提供的变更观测值，不是精确行数或内容相同的证明。
    source_change: dict[str, Any] | None = None

    @property
    def qualified_name(self) -> str:
        return f"{self.schema}.{self.name}" if self.schema else self.name


@dataclass(slots=True)
class Schema:
    tables: list[TableInfo] = field(default_factory=list)
    #: 结构读不出来、已跳过的表：(``schema.table``, 脱敏后的原因)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    skipped_reasons: dict[str, str] = field(default_factory=dict)

    def table_names(self) -> list[str]:
        return [table.qualified_name for table in self.tables]


def _validate_identifier_capacity(tables: list[TableInfo]) -> None:
    """Reject names that cannot be stored, before metadata reaches model stages.

    Table.name / Column.table_name and Column.name use HB ShortText (255
    characters). Check the actual stable relation ID, including the default
    schema and escaped punctuation; never truncate or rewrite source names.
    """
    for table in tables:
        validate_identifier_capacity(table.schema, table.name, (column.name for column in table.columns))


def validate_identifier_capacity(schema: str | None, name: str, columns: Iterable[str]) -> None:
    limit = 255
    relation = RelationIdentifier(name, schema or "main").stable_id
    if len(relation) > limit:
        raise IdentifierCapacityError(
            f"表名超出知识库支持的 {limit} 字符上限（含库名和转义后为 {len(relation)} 字符），已停止读取。\n"
            f"表：{relation!r}。请缩短名称或使用名称更短的视图后重试。"
        )
    for column in columns:
        if len(column) > limit:
            raise IdentifierCapacityError(
                f"字段名超出知识库支持的 {limit} 字符上限（实际 {len(column)} 字符），已停止读取。\n"
                f"表：{relation!r}；字段：{column!r}。请缩短字段名或使用字段别名更短的视图后重试。"
            )


def introspect(handle: DatabaseHandle, spec: SourceSpec, *, include_counts: bool = True, on_table: Callable[[str, int, int], None] | None = None, checkpoint=None, allow_missing_tables: bool = False, table_enumeration=None, reuse_local_readings: bool = False) -> Schema:
    """读出范围内全部表的结构。SQLite 取全部非 ``sqlite_`` 表并精确数行；远端按 allowlist 展开、不数行。

    ``on_table(qualified_name, index, total)`` 在每张表开始读取时调用（并发时在各自线程里），只用于进度登记，
    它抛出的异常不能改变内省结果，所以这里不捕获它。
    允许沿用统计的构建可以先核对 SQLite 普通表的文件目录，留给构建决定是否需要读数据。
    """
    try:
        engine = handle.engine
        inspector = sa.inspect(engine)
        if table_enumeration is not None:
            inspector = table_enumeration.wrap(inspector)
        dialect = engine.dialect
        kd = kinds.get(spec.kind)
        casefold = kd.caps.reflection_casefold
        bulk_reader = getattr(CONNECTORS[spec.kind], "introspect_schema", None)
        if bulk_reader is not None:
            result = retry_source_read(
                lambda: bulk_reader(engine, spec, checkpoint=checkpoint, on_table=on_table,
                                    allow_missing_tables=allow_missing_tables),
                handle.timeout_s,
            )
            result = _readable_tables(handle, result.tables, result.skipped, [], result.skipped_reasons)
            _validate_identifier_capacity(result.tables)
            return result

        def discover():
            return retry_source_read(
                lambda: _remote_relations(inspector, dialect, spec, allow_missing_tables=allow_missing_tables)
                if kd.remote else _sqlite_relations(inspector),
                handle.timeout_s,
            )

        relation_key = {
            "postgresql": "relations_with_postgresql_views_and_foreign_tables",
            "oracle": "relations_with_oracle_views_and_synonyms",
        }.get(spec.kind, "relations")
        relations = checkpoint.compute(relation_key, discover) if checkpoint else discover()
        tables: list[TableInfo] = []
        skipped: list[tuple[str, str]] = []
        skipped_reasons: dict[str, str] = {}
        failures: list[Exception] = []
        table_details = _table_details_for(handle, engine, inspector, dialect, relations, parallel=kd.caps.parallel_detail and len(relations) > 4, on_table=on_table, checkpoint=checkpoint, casefold=casefold)
        for (schema, name, is_view), details in zip(relations, table_details, strict=True):
            if isinstance(details, Exception):
                qualified = f"{schema}.{name}" if schema else name
                _skip_table(handle, qualified, details, skipped, failures)
                skipped_reasons[qualified] = _structure_skip_reason(details, is_view, handle.secrets)
                continue
            columns = [ColumnInfo(**column) for column in details["columns"]]
            tables.append(
                TableInfo(
                    schema=schema,
                    name=name,
                    columns=columns,
                    is_view=is_view,
                    comment=details["comment"],
                    raw_comment=details.get("raw_comment", details["comment"]),
                    primary_key=details.get("primary_key", [c.name for c in columns if c.pk]),
                    foreign_keys=details.get("foreign_keys", []),
                )
            )
        file_tables = (
            retry_source_read(lambda: _sqlite_file_tables(engine), handle.timeout_s)
            if reuse_local_readings and spec.kind == "sqlite" else frozenset()
        )
        result = _readable_tables(handle, tables, skipped, failures, skipped_reasons, file_tables=file_tables)
        if not kd.remote and include_counts:
            for table in result.tables:
                table.row_count = _count_rows(handle, table.name)
        if not CONNECTORS[spec.kind].skip_unavailable_relations:
            _validate_identifier_capacity(result.tables)
        return result
    except (IntrospectError, StepFailure):
        raise
    except Exception as exc:  # noqa: BLE001 —— 驱动 / SQLAlchemy 异常统一脱敏
        raise IntrospectError(f"内省失败：{public_error(exc, handle.secrets)}") from exc


def _skip_table(handle, name, error, skipped, failures) -> None:
    from ..knowledge.builder import BuildCancelled
    from ..knowledge.pause import BuildInterrupted

    if any(isinstance(cause, (BuildCancelled, BuildInterrupted)) for cause in driver_errors(error)):
        raise error
    failures.append(error)
    skipped.append((name, public_error(error, handle.secrets)))


def _readable_tables(handle, candidates, skipped, failures, skipped_reasons=None, *,
                     file_tables: frozenset[str] = frozenset()) -> Schema:
    if skipped_reasons is None:
        skipped_reasons = {}
    # Elasticsearch already checks document reads as part of reflecting columns.
    if handle.kd.kind == "elasticsearch":
        tables = candidates
    else:
        tables = []
        for table in candidates:
            if table.columns and not table.is_view and table.schema is None and table.name in file_tables:
                # SQLite local tables share file access. A rebuild can check
                # their schema and decide on reuse without reading a table row.
                tables.append(table)
                continue
            try:
                read_relation(handle, table.schema, table.name, has_columns=bool(table.columns))
            except Exception as exc:
                _skip_table(handle, table.qualified_name, exc, skipped, failures)
                skipped_reasons[table.qualified_name] = _structure_skip_reason(
                    exc, table.is_view, handle.secrets, reading=True,
                )
            else:
                tables.append(table)
    if not tables and failures:
        raise AllTablesFailed(skipped, failures, skipped_reasons=skipped_reasons) from failures[0]
    return Schema(tables=tables, skipped=skipped, skipped_reasons=skipped_reasons)


def _structure_skip_reason(error: Exception, is_view: bool, secrets=(), *, reading: bool = False) -> str:
    from rubiksql_hb.knowledge_profile import _driver_errors, _elasticsearch_diagnostic, _failure_code, _failure_note

    if summary := _elasticsearch_diagnostic(error):
        return redact(summary, secrets)
    code = _failure_code(error)
    if code == "permission":
        return "当前账号没有读取权限。" if reading else "当前账号没有读取对象结构的权限。"
    if code == "invalid_view":
        return _failure_note(error)
    if code == "timeout":
        return "读取对象数据超时。" if reading else "读取对象结构超时。"
    for item in _driver_errors(error):
        if getattr(item, "no_readable_fields", False):
            return redact(str(item), secrets)
    if any(isinstance(item, sa.exc.NoSuchTableError) for item in _driver_errors(error)):
        return "数据库返回该对象不存在。"
    if is_view and any(getattr(item, "sqlite_errorcode", None) == 1 for item in _driver_errors(error)):
        return "SQLite 无法解析这个视图，请核对它依赖的表和字段。"
    return "数据库未能读取这个对象的数据。" if reading else "数据库未能返回这个对象的结构。"


def sample_values(handle: DatabaseHandle, table: str, column: str, *, limit: int = 201) -> list[tuple[str, int]] | None:
    """一列的取值与次数（按次数降序）。distinct 数超过 ``limit - 1`` 返回 None（不适合做枚举）。

    ``table`` 为 ``schema.table`` 或 ``table``（必须来自内省结果，这里只做引号包裹，不做别的校验）。
    """
    quote = handle.engine.dialect.identifier_preparer.quote
    parts = table.split(".")
    qualified = ".".join(quote(part) for part in parts)
    col = quote(column)
    sql = f"SELECT {col} AS v, COUNT(*) AS n FROM {qualified} WHERE {col} IS NOT NULL GROUP BY {col} ORDER BY n DESC"
    sql += _limit_clause(handle.kd.sql.limit_style, limit)
    raw = handle.execute(sql, max_rows=limit)
    if raw.error is not None:
        raise IntrospectError(f"采样 {table}.{column} 失败：{public_error(raw.error, handle.secrets)}")
    if raw.truncated or len(raw.rows) >= limit:
        return None
    values: list[tuple[str, int]] = []
    for row in raw.rows:
        value = row.get("v")
        if value is None:
            continue
        values.append((_text(value), int(row.get("n") or 0)))
    return values


# --------------------------------------------------------------------------- 内部


def _sqlite_relations(inspector: sa.Inspector) -> list[tuple[str | None, str, bool]]:
    names = [(None, name, False) for name in inspector.get_table_names() if not name.lower().startswith("sqlite_")]
    names += [(None, name, True) for name in inspector.get_view_names() if not name.lower().startswith("sqlite_")]
    return names


def _sqlite_file_tables(engine: sa.Engine) -> frozenset[str]:
    """Only ordinary SQLite tables are backed by a B-tree in the local file."""
    with engine.connect() as connection:
        names = connection.execute(sa.text(
            "SELECT name FROM main.sqlite_schema WHERE type = 'table' AND rootpage > 0"
        )).scalars()
        return frozenset(names)


def _table_details_for(
    handle: DatabaseHandle,
    engine: Any,
    inspector: sa.Inspector,
    dialect: Any,
    relations: list[tuple[str | None, str, bool]],
    *,
    parallel: bool,
    on_table: Callable[[str, int, int], None] | None = None,
    checkpoint=None,
    casefold: bool = False,
) -> list[dict[str, Any] | Exception]:
    """逐表取列和表注释；注册表声明 ``parallel_detail`` 的类型白名单大时用有界并发（每个线程自己的 inspector 与连接）。

    读失败的表在结果里是那个异常（不写入检查点，续跑时重读），由调用方决定跳过还是整体失败。
    """
    total = len(relations)
    order = {(schema, name): i for i, (schema, name, _) in enumerate(relations)}
    connector = CONNECTORS.get(getattr(dialect, "name", None))

    def one(inspector_: sa.Inspector, schema: str | None, name: str) -> dict[str, Any] | Exception:
        if on_table is not None:
            on_table(f"{schema}.{name}" if schema else name, order[(schema, name)], total)
        try:
            return read_one(inspector_, schema, name)
        except Exception as exc:  # noqa: BLE001 —— 暂停与取消由 introspect 抛出
            return exc

    def read_one(inspector_: sa.Inspector, schema: str | None, name: str) -> dict[str, Any]:
        internal = getattr(handle.connector, "is_internal_relation", None)
        if internal is not None and internal(name):
            raise IntrospectError("这是 ClickHouse 物化视图的内部存储表，请查询物化视图。")
        reflect_schema = _reflection_name(dialect, schema, casefold) if schema is not None else None
        reflect_name = _reflection_name(dialect, name, casefold)
        def read():
            details = retry_source_read(
                lambda: _table_metadata(inspector_, dialect, reflect_name, reflect_schema), handle.timeout_s,
            )
            if getattr(connector, "skip_unavailable_relations", False):
                validate_identifier_capacity(schema, name, (column["name"] for column in details["columns"]))
            return details
        return checkpoint.compute(json.dumps([schema, name]), read) if checkpoint is not None else read()

    concurrency = getattr(getattr(handle, "runtime", None), "build_concurrency", None)
    cap = getattr(concurrency, "manual_cap", None) or getattr(concurrency, "maximum", None)
    workers = max(1, min(4, int(__import__("os").environ.get("RUBIK_HIVE_DESCRIBE_CONCURRENCY", "4") or 4)))
    if isinstance(cap, int) and cap > 0:
        workers = min(workers, cap)
    if not parallel or workers <= 1:
        results = [one(inspector, schema, name) for schema, name, _ in relations]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda rel: one(sa.inspect(engine), rel[0], rel[1]), relations))
    if getattr(dialect, "name", None) == "elasticsearch":
        # A bad index must not hold up the rest of the allowlist. Successful
        # units are already durable; retry only failed indices after their peers.
        # A fresh inspector also forgets an incomplete reflection cache.
        from ..knowledge.builder import BuildCancelled
        from ..knowledge.pause import BuildInterrupted

        for index, result in enumerate(results):
            if not isinstance(result, Exception):
                continue
            if any(isinstance(cause, (BuildCancelled, BuildInterrupted)) for cause in driver_errors(result)):
                raise result
            schema, name, _ = relations[index]
            notify = getattr(getattr(handle, "runtime", None), "build_progress", None)
            if notify:
                notify({"event": "index_retry", "operation": "introspect", "index": name,
                        "message": f"其余索引已读取，正在重新读取索引 {name} 的结构"})
            results[index] = one(sa.inspect(engine), schema, name)
    return results


def _table_comment(inspector: sa.Inspector, name: str, schema: str | None) -> str | None:
    raw = _raw_table_comment(inspector, name, schema)
    return raw.strip() or None if raw is not None else None


def _raw_table_comment(inspector: sa.Inspector, name: str, schema: str | None, **options) -> str | None:
    getter = getattr(inspector, "get_table_comment", None)
    if not callable(getter):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            raw = getter(name, schema=schema, **options)
        except NotImplementedError:
            return None
    if not isinstance(raw, dict) or raw.get("text") is None:
        return None
    return str(raw["text"])


def _remote_relations(inspector: sa.Inspector, dialect: Any, spec: SourceSpec, *, allow_missing_tables: bool = False) -> list[tuple[str | None, str, bool]]:
    kd = kinds.get(spec.kind)
    rules = parse_rules("\n".join(spec.allowlist), kd.allowlist, kd.caps.pseudo_schema)
    exact_names = case_sensitive(spec.kind, connection=spec.connection, dialect=dialect)
    connector = CONNECTORS[spec.kind]
    catalog: list[tuple[str, str]] = []
    views: set[tuple[str, str]] = set()
    for schema in dict.fromkeys(rule.schema for rule in rules):
        reflect_schema = _reflection_name(dialect, schema, kd.caps.reflection_casefold)
        table_names, view_names = connector.list_relations(inspector, reflect_schema, [rule for rule in rules if rule.schema == schema])
        for name in table_names:
            catalog.append((schema, _physical_name(dialect, name)))
        for name in view_names:
            physical = _physical_name(dialect, name)
            catalog.append((schema, physical))
            views.add((schema, physical))
    selected = expand_rules(rules, catalog, case_sensitive=exact_names,
                            allow_empty=allow_missing_tables or connector.skip_unavailable_relations, style=kd.allowlist)
    return [(schema, name, (schema, name) in views) for schema, name in selected]


def _columns(inspector: sa.Inspector, dialect: Any, name: str, schema: str | None) -> list[ColumnInfo]:
    return [ColumnInfo(**column) for column in _table_metadata(inspector, dialect, name, schema, include_comment=False)["columns"]]


def _table_metadata(inspector: sa.Inspector, dialect: Any, name: str, schema: str | None, *, include_comment: bool = True) -> dict[str, Any]:
    options = {"oracle_resolve_synonyms": True} if getattr(dialect, "name", None) == "oracle" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 连接器声明反射是否还需确认数据读取权限，构建只收录可读取的关系。
        connector = CONNECTORS.get(getattr(dialect, "name", None))
        reflection_options = getattr(connector, "column_reflection_options", {})
        raw_columns = inspector.get_columns(name, schema=schema, **reflection_options, **options)
        pk_names: list[str] = []
        try:
            pk = inspector.get_pk_constraint(name, schema=schema, **options)
            pk_names = list(pk.get("constrained_columns") or [])
        except NotImplementedError:
            pass
        fk_refs: dict[str, str] = {}
        foreign_keys: list[dict[str, Any]] = []
        try:
            for fk in inspector.get_foreign_keys(name, schema=schema, **options):
                normalized = dict(fk)
                for key in ("constrained_columns", "referred_columns"):
                    normalized[key] = [_physical_name(dialect, value) for value in fk.get(key) or []]
                for key in ("referred_schema", "referred_table"):
                    normalized[key] = _physical_name(dialect, fk[key]) if fk.get(key) is not None else None
                foreign_keys.append(normalized)
                referred = _physical_name(dialect, fk.get("referred_table") or "")
                referred_schema = fk.get("referred_schema") or schema
                target = f"{_physical_name(dialect, referred_schema)}.{referred}" if referred_schema else referred
                for local, remote in zip(fk.get("constrained_columns") or [], fk.get("referred_columns") or [], strict=False):
                    fk_refs.setdefault(str(local), f"{target}.{_physical_name(dialect, remote)}")
        except NotImplementedError:
            pass
    columns: list[ColumnInfo] = []
    for raw in raw_columns:
        col_name = raw.get("name")
        columns.append(
            ColumnInfo(
                name=_physical_name(dialect, col_name),
                type=_type_text(raw.get("type")),
                nullable=bool(raw.get("nullable", True)),
                pk=col_name in pk_names,
                fk_ref=fk_refs.get(col_name),
                comment=(str(raw.get("comment")).strip() or None) if raw.get("comment") else None,
                raw_comment=str(raw["comment"]) if raw.get("comment") is not None else None,
                default=raw.get("default"),
                profile_type_signature=_profile_type_signature(raw.get("type"), dialect),
            )
        )
    raw_comment = _raw_table_comment(inspector, name, schema, **reflection_options, **options) if include_comment else None
    return {
        "columns": [asdict(column) for column in columns],
        "comment": raw_comment.strip() or None if raw_comment is not None else None,
        "raw_comment": raw_comment,
        "primary_key": [_physical_name(dialect, name) for name in pk_names],
        "foreign_keys": foreign_keys,
    }


def _profile_type_signature(value: Any, dialect: Any) -> str | None:
    """Keep native type details lost by str(type), without another source read."""
    if not isinstance(value, sa.types.TypeEngine):
        return None
    try:
        sql_type = value.compile(dialect=dialect)
    except Exception:  # unsupported/custom types keep a separate result slot
        return None
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}:{sql_type}"


def _type_text(value: Any) -> str:
    try:
        return str(value)
    except Exception:  # noqa: BLE001
        return type(value).__name__.upper()


def _count_rows(handle: DatabaseHandle, name: str) -> int | None:
    quote = handle.engine.dialect.identifier_preparer.quote
    raw = handle.execute(f"SELECT COUNT(*) AS n FROM {quote(name)}", max_rows=1)
    if raw.error is not None or not raw.rows:
        return None
    try:
        return int(raw.rows[0].get("n") or 0)
    except (TypeError, ValueError):
        return None


def _requires_normalize(dialect: Any) -> bool:
    # SQLAlchemy 只有 Oracle 方言要求名字规范化（现有连接器里唯一为真的；ES 方言显式为假）
    return bool(getattr(dialect, "requires_name_normalize", False))


def _reflection_name(dialect: Any, physical: str, casefold: bool = False) -> str:
    """物理名 → inspector 认识的名字（Oracle 全大写名会被折成小写；注册表声明 ``reflection_casefold`` 的全部 casefold）。"""
    if casefold:
        return physical.casefold()
    if _requires_normalize(dialect):
        return str(dialect.normalize_name(physical))
    return physical


def _physical_name(dialect: Any, reflected: str) -> str:
    """inspector 返回的名字 → 物理名（Oracle 小写名还原为大写；带 quote 标记的原样）。"""
    if not _requires_normalize(dialect):
        return reflected
    if getattr(reflected, "quote", None) is True:
        return str(reflected)
    return str(dialect.denormalize_name(reflected))


def _limit_clause(limit_style: str, limit: int) -> str:
    if limit_style == "fetch_first":
        return f" FETCH FIRST {int(limit)} ROWS ONLY"
    return f" LIMIT {int(limit)}"


def _text(value: Any) -> str:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<binary length={len(bytes(value))}>"
    return str(value)
