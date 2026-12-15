"""内省：``_resolve/index`` → 关系；字段能力、映射和 SQL → 列。

- 关系：索引是 table，别名与数据流是 view；白名单里加双引号的规则直接成为一张「模式」关系，不展开；``_resolve/index``
  403 / 404 时退到 ``GET /<模式>/_alias`` 的键。规则按编码后的请求行分批，保留全部匹配关系，不按索引数量截取。
- 列：只取叶子字段，``object`` 展平成点分路径；``_`` 开头的元字段不列；多字段各成一列（``name`` 与 ``name.keyword``，
  opendistro 例外：它解析不了 ``name.keyword``，只列父字段）；类型按下表；跨索引类型冲突全是数值 → Float，否则 String
  并注释「类型冲突」；nested 下的叶子照列并注释；不支持 SQL 的类型不列、在表注释里记个数；每张表最多 1500 列。
- 表注释取 ``_meta.description``（有 ``_meta.table`` 时写成「表名：说明」）。
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Any
from urllib.parse import urlencode

import sqlalchemy as sa

from ..net.errors import AuthRejected, ConnectError, EndpointMissing, PermissionDenied
from .client import EsHttpClient, EsTimeout, Op, _failed_shards, _path
from .errors import EsError, is_permission_denied, is_transient_error
from .field_discovery import READ_ERRORS, FieldVisibility, attempt, describe_fields, error_detail, select_fields

__all__ = ["MAX_COLUMNS", "EsGeoPoint", "NoReadableFields", "Relations", "TableShape", "explain_no_fields", "list_relations", "read_table", "sa_type"]

MAX_COLUMNS = 1500
_NLPCN_NAME = re.compile(r"^[\w\-.*]+$")

_INTEGER = frozenset({"long", "integer", "short", "byte", "unsigned_long"})
_FLOAT = frozenset({"double", "float", "half_float", "scaled_float"})
_STRING = frozenset({"keyword", "constant_keyword", "wildcard", "ip", "version"})
_TEXT = frozenset({"text", "match_only_text", "search_as_you_type"})
# SQL metadata may call a mapped date column datetime or timestamp.
_DATE = frozenset({"date", "date_nanos", "datetime", "timestamp"})
_GEO = frozenset({"geo_point"})
_CONTAINERS = frozenset({"object", "nested"})


class EsGeoPoint(sa.types.UserDefinedType):
    """geo_point：只读显示（转成字符串），画像不聚合。"""

    cache_ok = True

    def get_col_spec(self, **_kw: Any) -> str:
        return "GEO_POINT"

    def __str__(self) -> str:
        return "GEO_POINT"


class EsBinary(sa.types.UserDefinedType):
    """OpenDistro JDBC 以 Base64 文本返回 binary 字段。"""

    cache_ok = True

    def get_col_spec(self, **_kw: Any) -> str:
        return "BINARY"


def sa_type(es_type: str) -> Any | None:
    """ES 字段类型 → SQLAlchemy 类型；None = 不支持 SQL。"""
    if es_type in _INTEGER:
        return sa.BigInteger()
    if es_type in _FLOAT:
        return sa.Float()
    if es_type in _STRING:
        return sa.String()
    if es_type in _TEXT:
        return sa.Text()
    if es_type == "boolean":
        return sa.Boolean()
    if es_type in _DATE:
        return sa.DateTime(timezone=True)
    if es_type in _GEO:
        return EsGeoPoint()
    return None


def _column_type(kind: str, flavor: str) -> Any | None:
    if flavor == "opendistro":
        if kind == "binary":
            return EsBinary()
        if kind in _CONTAINERS:
            return sa.JSON()
    return sa_type(kind)


@dataclass(slots=True)
class Relations:
    tables: list[str] = field(default_factory=list)
    views: list[str] = field(default_factory=list)
    closed: set[str] = field(default_factory=set)
    rejected: dict[str, EsError | EsTimeout | ConnectError] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)


def _patterns(rules: Iterable[tuple[str, bool]]) -> tuple[list[str], list[str]]:
    """规则 → (要展开的通配 / 名字, 原样当表的模式)。ES 不认 ``?``，展开时换成 ``*``，再由白名单精确筛。"""
    expand: list[str] = []
    literal: list[str] = []
    for pattern, is_literal in rules:
        if is_literal:
            literal.append(pattern)
        else:
            expand.append(pattern.replace("?", "*"))
    return list(dict.fromkeys(expand)), list(dict.fromkeys(literal))


def _relation_batches(patterns: list[str], resolve: Op = Op.RESOLVE_INDEX) -> list[str]:
    """Keep both discovery endpoints within ES's default 4kb HTTP initial line.

    Use the client's actual path builder, including validation, percent encoding
    and fixed parameters. Never shorten the allowlist by replacing names with a
    wildcard. Count the method, HTTP version and CRLF conservatively as well.
    """
    def fits(index: str) -> bool:
        for op in (resolve, Op.ALIASES, Op.MAPPING):
            path, params = _path(op, index=index, task=None, flavor=None)
            target = path + ("?" + urlencode(params) if params else "")
            if len(f"{op.method} {target} HTTP/1.1\r\n".encode("ascii")) > 4096:
                return False
        return True

    batches: list[str] = []
    current = ""
    for pattern in patterns:
        candidate = f"{current},{pattern}" if current else pattern
        if fits(candidate):
            current = candidate
            continue
        if not fits(pattern):
            raise ValueError("索引范围的单项名称超过 Elasticsearch 默认的 4096 字节请求行上限")
        if current:
            batches.append(current)
        current = pattern
    if current:
        batches.append(current)
    return batches


def list_relations(client: EsHttpClient, rules: Iterable[tuple[str, bool]], *, scope: bool = False) -> Relations:
    """白名单规则下推：``_resolve/index`` 只返回有权限看到的索引、别名与数据流。"""
    rules = tuple(rules)
    expand, literal = _patterns(rules)
    explicit = {name for name, _ in rules if "*" not in name and "?" not in name}
    out = Relations()
    resolve = Op.RESOLVE_SCOPE if scope else Op.RESOLVE_INDEX

    def allowed(name: str, attributes: Iterable[str] = ()) -> bool:
        hidden = (name.startswith((".", "security-auditlog-")) or name == "index_owner_info"
                  or bool({"hidden", "system"}.intersection(attributes)))
        return not hidden or name in explicit

    def discover(joined: str) -> None:
        try:
            body = client.call(resolve, index=joined).body or {}
        except READ_ERRORS as exc:
            errors = [exc]
            names = joined.split(",")
            for op in (Op.ALIASES, Op.MAPPING, Op.FIELD_CAPS):
                try:
                    body = client.call(op, index=joined).body
                except READ_ERRORS as error:
                    errors.append(error)
                    continue
                if not body:
                    continue
                candidates = body.get("indices", []) if op is Op.FIELD_CAPS else sorted(body)
                found = [name for name in candidates if isinstance(name, str) and allowed(name)
                         and any(fnmatchcase(name, pattern) for pattern in names)]
                if op is Op.ALIASES:
                    # Aliases attached to an allowlisted concrete index are
                    # trustworthy catalog metadata even when their names differ
                    # from the index pattern. Query scope still expands the
                    # original allowlist after discovery.
                    aliases = {alias for backing, info in body.items() for alias in info.get("aliases", {})
                               if allowed(alias) and (backing in found or any(fnmatchcase(alias, pattern) for pattern in names))}
                    out.views.extend(sorted(aliases))
                    found += sorted(aliases)
                elif op is Op.MAPPING:
                    # Mapping replies can name only an alias's backing index.
                    # Retain an explicitly authorized alias as the request target.
                    out.views.extend(name for name in names if name in explicit and name not in found)
                    found += [name for name in names if name in explicit and name not in found]
                if not found:
                    continue
                out.tables.extend(name for name in found if name not in out.views)
                label = {Op.ALIASES: "索引别名接口", Op.MAPPING: "字段映射接口", Op.FIELD_CAPS: "字段能力接口返回的具体索引列表"}[op]
                note = " ".join(error_detail(error) for error in errors) + f" 已改用{label}列出索引。"
                out.notes.update(dict.fromkeys(found, note))
                return
            if len(names) > 1:
                # A single forbidden name can reject the entire batch.
                for name in names:
                    discover(name)
                return
            out.notes[joined] = "已尝试列出索引、读取别名、读取映射和字段能力。 " + " ".join(error_detail(error) for error in errors)
            relevant = next((error for error in errors if not isinstance(error, EsError) or error.status != 404), None)
            if relevant is not None:
                out.rejected[joined] = relevant
            return
        for item in body.get("indices") or []:
            name = item.get("name")
            attributes = item.get("attributes") or ()
            if name and allowed(name, attributes):
                out.tables.append(name)
                if "closed" in attributes:
                    out.closed.add(name)
        for item in (body.get("aliases") or []) + (body.get("data_streams") or []):
            name = item.get("name")
            if name and allowed(name, item.get("attributes") or ()):
                out.views.append(name)

    for joined in _relation_batches(expand, resolve):
        try:
            discover(joined)
        except (EsError, EsTimeout, ConnectError) as error:
            if not scope:
                raise
            out.rejected.update(dict.fromkeys(joined.split(","), error))
    # Retry failed discovery units only after other patterns have been read.
    # Fields alone do not prove which indices exist: only use concrete names
    # that an endpoint actually returned and still satisfy the allowlist.
    for pattern in tuple(out.rejected):
        out.rejected.pop(pattern, None)
        discover(pattern)
    denied_patterns = [pattern for pattern, error in out.rejected.items()
                       if ("*" in pattern or "?" in pattern) and isinstance(error, EsError)
                       and error.status != 401 and is_permission_denied(error)]
    if denied_patterns and not explicit and not literal:
        # Some role matchers reject the wildcard string while permitting a
        # metadata list. Read it with the same account, then retain only names
        # covered by the configured allowlist before issuing any index reads.
        try:
            aliases = client.call(Op.ALL_ALIASES).body
        except READ_ERRORS as error:
            for pattern in denied_patterns:
                out.notes[pattern] += f" 全量别名列表也未读到。{error_detail(error).rstrip('。')}。"
        else:
            patterns = [pattern for pattern, is_literal in rules if not is_literal]
            recovered: set[str] = set()
            for index, info in aliases.items():
                if allowed(index) and any(fnmatchcase(index, pattern) for pattern in patterns):
                    out.tables.append(index)
                    recovered.add(index)
                for alias in info.get("aliases", {}):
                    if allowed(alias) and any(fnmatchcase(alias, pattern) for pattern in patterns):
                        out.views.append(alias)
                        recovered.add(alias)
            for pattern in denied_patterns:
                matches = {name for name in recovered if fnmatchcase(name, pattern)}
                if matches:
                    note = out.notes[pattern] + " 已按原白名单从别名列表取得具体索引名，后续逐个读取。"
                    out.notes.update(dict.fromkeys(matches, note))
                    out.rejected.pop(pattern, None)
                else:
                    out.notes[pattern] += " 全量别名列表未返回符合原白名单的名称。"
    if not scope:
        # Listing APIs may be forbidden even when the account can read an
        # exact target. Introspection will still read that target's columns
        # under the same account and skip it if none are readable.
        discovered = set(out.tables) | set(out.views)
        out.tables.extend(name for name in expand if name in explicit and name in out.notes and name not in discovered)
        if expand and not out.tables and not out.views:
            if out.rejected and not literal:
                pattern, error = next(iter(out.rejected.items()))
                if pattern in denied_patterns:
                    error.diagnostic = f"{wildcard_permission_hint(pattern)} {out.notes[pattern]}"
                raise error
            _raise_if_unprivileged(client, expand)
    out.tables += [name for name in literal if allowed(name) and name not in out.tables]
    out.tables = list(dict.fromkeys(out.tables))
    out.views = list(dict.fromkeys(out.views))
    return out


def wildcard_permission_hint(pattern: str) -> str:
    return (f"账号无权列出模式 {pattern} 匹配的索引。部分 Ranger／ACL 策略按请求中的模式字符串鉴权，"
            "具体索引可读时，通配模式仍可能被拒绝。请在白名单填写已获授权的具体索引名。")


_READ_PRIVILEGES = ("read", "view_index_metadata")


def _raise_if_unprivileged(client: EsHttpClient, patterns: list[str]) -> None:
    """白名单一个都没展开出来时，分清「没有这样的索引」与「账号没权限、所以看不到」：``_resolve/index`` 对后者也是空。

    只在有 ``_has_privileges`` 的集群（X-Pack security）上判；OSS 等没有这个接口的照旧按「没有匹配到」处理。
    """
    from ..net.errors import PermissionDenied

    try:
        body = client.call(Op.HAS_PRIVILEGES, body={"index": [{"names": patterns, "privileges": list(_READ_PRIVILEGES)}]}).body or {}
    except READ_ERRORS:
        return
    permissions = body.get("index")
    if not isinstance(permissions, Mapping):
        return
    missing = {name: [p for p in _READ_PRIVILEGES if not privs.get(p)]
               for name, privs in permissions.items() if name in patterns and isinstance(privs, Mapping)}
    missing = {name: privs for name, privs in missing.items() if privs}
    if missing:
        detail = "；".join(f"{name} 缺 {'、'.join(privs)}" for name, privs in missing.items())
        raise PermissionDenied(f"当前账号没有读取这些索引的权限。{detail}。请核对 read 和 view_index_metadata 权限。")


@dataclass(slots=True)
class TableShape:
    columns: list[dict[str, Any]]
    comment: str | None
    #: ``_field_caps`` 里的叶子字段数（含没列出的：类型不支持、名字查询不了）；列为空时据此判断原因
    fields_seen: int = 0
    #: ``_mapping`` 里的字段数；``_mapping`` 拿不到时为 None
    mapping_fields: int | None = None
    field_count: int = 0
    skipped_types: dict[str, int] = field(default_factory=dict)
    mapping_status: int | None = None
    mapping_found: bool = False
    has_mapping: bool = False
    columns_source: str | None = None
    visibility_note: str = ""
    visibility_unverified: str = ""
    discovery: tuple[str, ...] = ()
    field_caps_error: EsError | None = None
    field_case_conflicts: tuple[tuple[str, ...], ...] = ()
    field_case_indices: tuple[str, ...] = ()
    #: Text fields without a keyword sub-field -> analyzer label (from _mapping).
    analyzed_text_fields: dict[str, str] = field(default_factory=dict)
    #: True when the index mapping explicitly sets _source.enabled = false.
    source_disabled: bool = False

    def discovery_message(self, message: str) -> str:
        return f"{message} {'，'.join(self.discovery)}。" if self.discovery else message


class NoReadableFields(sa.exc.NoSuchTableError):
    """索引（别名、模式）在，但读不到任何能用 SQL 查询的字段。message 是中文原因，``hint`` 是对应建议。

    失败分类按 ``no_readable_fields`` 认它（不 import 本模块）；历史记录只剩文字时认消息里的「读不到任何字段」。
    """

    no_readable_fields = True

    def __init__(self, relation: str, message: str, *, reason: str, hint: str, doc_count: int | None = None) -> None:
        super().__init__(message)
        self.relation = relation
        self.reason = reason  # empty | filtered | unsupported | unknown
        self.hint = hint
        self.doc_count = doc_count


_GRANT_HINT = ("请给账号补上该索引的 read（含全部字段）与 view_index_metadata 权限；"
               "MRS Ranger 模式请给具体用户授目标索引 read 和 view_index_metadata，勿使用 elasticsearch 组。"
               "停用 Ranger 后的用户角色（ACL）模式请在 Manager 角色授予目标索引读权限。")


def explain_no_fields(client: EsHttpClient, relation: str, shape: TableShape) -> NoReadableFields:
    """列为空时分清原因：字段都不能进 SQL、空索引（``_count`` 为 0 且没有映射），还是有文档却读不到字段（权限过滤）。"""
    if shape.field_case_conflicts:
        message, _ = explain_empty_fields(relation, shape)
        return NoReadableFields(relation, message, reason="unsupported",
                                hint="请管理员将仅大小写不同的字段改成不同名称，或选择没有该冲突的具体索引。")
    if shape.discovery:
        count_notes: list[str] = []
        try:
            count = None if shape.skipped_types else read_document_count(
                client, relation, flavor=client.flavor or "", evidence=count_notes)
        except EsError as error:
            error.diagnostic = shape.discovery_message(" ".join(dict.fromkeys(count_notes)))
            raise
        message, group = explain_empty_fields(relation, shape, documents=count)
        reason = {"空索引": "empty", "缺少字段元数据权限": "filtered"}.get(
            group, "unsupported" if shape.skipped_types else "unknown")
        hint = "请根据各接口的返回结果核对该索引，或从「允许查询的表」移除这个索引。"
        return NoReadableFields(relation, message, reason=reason, hint=hint, doc_count=count)
    if shape.fields_seen:
        return NoReadableFields(
            relation, f"索引 {relation} 读不到任何字段：它的 {shape.fields_seen} 个字段类型都不支持 SQL，或者名字这种 SQL 插件查询不了。",
            reason="unsupported", hint="这个索引不能用 SQL 查询，请把它从「允许查询的表」里去掉。")
    try:
        doc_count = read_document_count(client, relation, flavor=client.flavor or "")
    except EsError as exc:
        if exc.status == 403:
            return NoReadableFields(
                relation, f"索引 {relation} 读不到任何字段，也没有权限统计文档数：账号能看到这个索引，但没有读取它的权限。",
                reason="filtered", hint=_GRANT_HINT)
        doc_count = None
    except (ValueError, TypeError):
        doc_count = None
    if doc_count == 0 and not shape.mapping_fields:
        return NoReadableFields(
            relation, f"索引 {relation} 读不到任何字段：这是一个空索引，没有文档，也没有字段映射。",
            reason="empty", hint="写入数据或建好字段映射后重试；不需要它就从「允许查询的表」里去掉。", doc_count=0)
    if doc_count is not None:
        mapped = f"映射里有 {shape.mapping_fields} 个字段，" if shape.mapping_fields else ""
        return NoReadableFields(
            relation, f"索引 {relation} 读不到任何字段：它有 {doc_count} 条文档，{mapped}但字段都被过滤掉了，账号可能没有读取字段的权限。",
            reason="filtered", hint=_GRANT_HINT, doc_count=doc_count)
    return NoReadableFields(
        relation, f"索引 {relation} 读不到任何字段：可能是空索引，或者账号没有读取字段的权限。",
        reason="unknown", hint="确认索引里有数据；" + _GRANT_HINT)


def explain_empty_fields(name: str, shape: TableShape, *, documents: int | None = None) -> tuple[str, str]:
    index = f"索引 {name}"
    if shape.field_case_conflicts:
        owners = "、".join(shape.field_case_indices) or name
        fields = "；".join(" / ".join(group) for group in shape.field_case_conflicts)
        return (f"索引 {owners} 的字段 {fields} 仅大小写不同。当前查询目录不能区分这些同名字段，"
                "已停止读取该索引。请管理员将字段改成不同名称，或选择没有该冲突的具体索引。", "字段大小写冲突")
    if shape.skipped_types:
        types = "、".join(f"{kind} {count} 个" for kind, count in sorted(shape.skipped_types.items()))
        group = {"nested": "只有 nested 字段", "object": "只有 object 字段"}.get(next(iter(shape.skipped_types))) if len(shape.skipped_types) == 1 else None
        message = f"{index} 返回了当前 SQL 接口不支持的字段类型或写法（{types}），且未找到可查询字段。"
        return shape.discovery_message(message), group or "字段类型或写法不支持"
    if shape.mapping_status == 200 and not shape.has_mapping and documents == 0:
        return shape.discovery_message(f"{index} 没有返回字段映射，当前账号可见的文档数为 0。"), "空索引"
    group = {401: "缺少字段元数据权限", 403: "缺少字段元数据权限", 404: "找不到字段映射"}.get(
        shape.mapping_status, "看不到字段")
    if group == "看不到字段" and shape.mapping_status is None and "超时" in shape.discovery_message(""):
        group = "读取超时"
    message = f"{index} 未找到当前账号可查询的字段。"
    if group == "看不到字段":
        message += "请核对索引映射和角色的字段级安全设置（X-Pack 的 field_security 或 OpenDistro／OpenSearch 的 fls）。"
    return shape.discovery_message(message), group


def read_document_count(client: EsHttpClient, name: str, *, flavor: str, evidence: list[str] | None = None) -> int | None:
    """统计当前账号能读到的文档。只有精确且完整的结果才作为计数。"""
    notes = [] if evidence is None else evidence
    count_error = None
    try:
        body = client.call(Op.COUNT, index=name).body
        if not _failed_shards(body):
            return body["count"]
        notes.append("文档计数只返回了部分分片的结果。")
    except READ_ERRORS as error:
        count_error = error
        notes.append(getattr(error, "diagnostic", None) or f"文档计数接口{error_detail(error)}。")
    for legacy in (False, True):
        try:
            body = client.call(Op.SEARCH_COUNT, index=name, legacy=legacy).body
        except READ_ERRORS as error:
            notes.append(getattr(error, "diagnostic", None) or f"搜索计数接口{error_detail(error)}。")
            if not legacy and isinstance(error, EsError) and error.status == 400:
                continue
            break
        total = body["hits"]["total"]
        complete = not body.get("timed_out") and not _failed_shards(body)
        if complete and type(total) is int:
            notes.append("已改用搜索接口统计可见文档。")
            return total
        if complete and isinstance(total, Mapping) and total.get("relation") == "eq":
            notes.append("已改用搜索接口统计可见文档。")
            return total["value"]
        notes.append("搜索未返回精确文档数，文档总数未知。")
        break
    if isinstance(count_error, EsError) and (
        count_error.kinds() & {"index_closed_exception", "indexclosedexception", "index_not_found_exception", "indexnotfoundexception"}
        or count_error.status in (401, 403) and (
            flavor in ("opendistro", "opensearch") and "indices:data/read/search" in count_error.reason
            or "security_exception" in count_error.kinds() and "unauthorized" in count_error.reason
        )
    ):
        raise count_error
    return None


def _walk_mapping(properties: Mapping[str, Any], prefix: str, out: dict[str, dict[str, Any]],
                  *, nested_paths: tuple[str, ...] = ()) -> None:
    """mapping 的属性树 → {路径: {order, meta, nested, multi_parent, has_keyword}}（按 mapping 里的顺序）。"""
    for name, spec in properties.items():
        if not isinstance(spec, Mapping):
            continue
        path = f"{prefix}{name}"
        kind = spec.get("type") or ("object" if "properties" in spec else None)
        paths = (*nested_paths, path) if kind == "nested" else nested_paths
        source_only = spec.get("enabled") is False or spec.get("index") is False
        if "properties" in spec and isinstance(spec["properties"], Mapping):
            container = out.setdefault(path, {"order": len(out), "kind": kind, "container": True, "nested": bool(paths),
                                              "nested_paths": paths, "source_only": source_only})
            if spec.get("enabled") is False:
                container["enabled"] = False
            _walk_mapping(spec["properties"], path + ".", out, nested_paths=paths)
            continue
        entry = out.setdefault(path, {"order": len(out), "kind": kind, "nested": bool(paths),
                                      "nested_paths": paths, "source_only": source_only})
        if spec.get("doc_values") is False:
            entry["doc_values"] = False
        if spec.get("index") is False:
            entry["index"] = False
        if spec.get("enabled") is False:
            entry["enabled"] = False
        if kind == "alias" and isinstance(spec.get("path"), str) and spec["path"].strip():
            entry["alias_target"] = spec["path"].strip()
        if kind in _DATE and isinstance(spec.get("format"), str) and spec["format"].strip():
            entry["date_format"] = spec["format"].strip()
        if isinstance(spec.get("analyzer"), str) and spec["analyzer"].strip():
            entry["analyzer"] = spec["analyzer"].strip()
        if isinstance(spec.get("search_analyzer"), str) and spec["search_analyzer"].strip():
            entry["search_analyzer"] = spec["search_analyzer"].strip()
        if isinstance(spec.get("meta"), Mapping):
            entry["meta"] = dict(spec["meta"])
        subfields = spec.get("fields")
        if isinstance(subfields, Mapping):
            for sub, sub_spec in subfields.items():
                child = out.setdefault(f"{path}.{sub}", {"order": len(out), "nested": bool(paths), "nested_paths": paths})
                child["multi_parent"] = path
                if isinstance(sub_spec, Mapping) and sub_spec.get("type") == "keyword":
                    entry["keyword_child"] = f"{path}.{sub}"


def _mapping_flags(body: Mapping[str, Any]) -> dict[str, bool]:
    source_disabled = False
    for index_body in body.values():
        if not isinstance(index_body, Mapping):
            continue
        mappings = index_body.get("mappings")
        if not isinstance(mappings, Mapping):
            continue
        typed = [mappings] if "properties" in mappings or "_meta" in mappings or "_source" in mappings else [
            item for item in mappings.values() if isinstance(item, Mapping)
        ]
        for mapping in typed:
            src_cfg = mapping.get("_source")
            if isinstance(src_cfg, Mapping) and src_cfg.get("enabled") is False:
                source_disabled = True
    return {"source_disabled": source_disabled}


def _merge_mappings(body: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], str | None]:
    tree: dict[str, dict[str, Any]] = {}
    comment = None
    for index_body in body.values():
        mappings = index_body["mappings"]
        # ES 6 wraps properties in a document type.
        typed = [mappings] if "properties" in mappings or "_meta" in mappings else [
            item for item in mappings.values() if isinstance(item, Mapping)
        ]
        for mapping in typed:
            meta = mapping.get("_meta")
            if comment is None and isinstance(meta, Mapping):
                description = str(meta.get("description") or "").strip()
                table = str(meta.get("table") or "").strip()
                if description or table:
                    comment = f"{table}：{description}" if table and description else (description or table)
            properties = mapping.get("properties")
            if isinstance(properties, Mapping):
                _walk_mapping(properties, "", tree)
    # Resolve ES 7.10 field aliases (type="alias", path=<target>) when falling back to _mapping.
    for entry in tree.values():
        if entry.get("kind") == "alias" and entry.get("alias_target"):
            target_path = entry["alias_target"]
            target = tree.get(target_path)
            if isinstance(target, Mapping) and target.get("kind") and target.get("kind") != "alias":
                entry["kind"] = target["kind"]
                entry["alias_of"] = target_path
                for k in ("doc_values", "index", "enabled", "date_format", "analyzer", "search_analyzer", "keyword_child"):
                    if k in target and k not in entry:
                        entry[k] = target[k]
    return tree, comment


def _metadata_may_recover(error: BaseException) -> bool:
    return (is_transient_error(error)
            or isinstance(error, ConnectError) and not isinstance(error, (AuthRejected, PermissionDenied, EndpointMissing)))


def read_table(client: EsHttpClient, relation: str, *, flavor: str, for_build: bool = False) -> TableShape:
    """按顺序读取索引列，备用元数据需有同一账号的读取证据。"""
    evidence: list[str] = []
    caps_error = None
    retryable_metadata_error = None
    fields: Mapping[str, Mapping[str, Any]] = {}
    try:
        caps = client.call(Op.FIELD_CAPS, index=relation).body or {}
        fields = caps.get("fields") or {}
        if not isinstance(fields, Mapping):
            fields = {}
            evidence.append("字段能力接口响应无法解析")
    except READ_ERRORS as error:
        caps_error = error if isinstance(error, EsError) else None
        if for_build and _metadata_may_recover(error):
            retryable_metadata_error = error
        evidence.append(f"字段能力接口{error_detail(error)}")
    except (AttributeError, TypeError, ValueError):
        evidence.append("字段能力接口响应无法解析")

    tree: dict[str, dict[str, Any]] = {}
    comment = None
    mapping_status = None
    mappings = {}
    has_mapping = False
    mapping_error = None
    try:
        response = client.call(Op.MAPPING, index=relation)
        mapping_status = response.status
        mappings = response.body or {}
        tree, comment = _merge_mappings(mappings)
        has_mapping = bool(tree) or any("properties" in entry["mappings"] for entry in mappings.values())
    except READ_ERRORS as error:
        mapping_status = error.status if isinstance(error, EsError) else None
        mapping_error = error_detail(error)
        if for_build and _metadata_may_recover(error):
            retryable_metadata_error = error
    except (AttributeError, TypeError, ValueError):
        mappings, tree, comment = {}, {}, None
        mapping_error = "响应无法解析"

    if retryable_metadata_error is not None:
        # SQL alternatives can prove visibility but can omit native types,
        # comments and multi-fields. A build must replay this index before it
        # checkpoints any such reduced shape.
        raise retryable_metadata_error

    shape = _shape_columns(fields, tree, comment, flavor, column_limit=MAX_COLUMNS)
    if shape.columns:
        shape.columns_source = "field_caps"
        if mapping_error:
            evidence.append(mapping_error)
    else:
        if not evidence:
            caps_result = (f"返回 {shape.field_count} 个字段，均不可用" if shape.field_count
                           else "仅返回元字段" if fields else "返回空")
            evidence.append(f"字段能力接口{caps_result}")
        shape = _discover_fallback(client, relation, flavor, shape, tree, comment, mapping_error, evidence)
    shape.mapping_status = mapping_status
    shape.mapping_fields = len(tree) if mapping_status == 200 and not mapping_error else None
    shape.mapping_found = bool(mappings)
    shape.has_mapping = has_mapping
    shape.field_caps_error = caps_error
    shape.discovery = tuple(evidence)
    if _mapping_flags(mappings).get("source_disabled"):
        shape.source_disabled = True
        src_note = "该索引禁用了 _source 字段，不支持原始文档明细返回与候选值样本读取"
        shape.comment = f"{shape.comment}。{src_note}" if shape.comment else src_note
    _check_field_case(shape, mappings, relation)
    return shape


def _check_field_case(shape: TableShape, mappings: Mapping[str, Any], relation: str) -> None:
    conflicts = shape.field_case_conflicts
    if not conflicts:
        return
    conflicting_names = {name for group in conflicts for name in group}
    owners = []
    for index, index_body in mappings.items():
        tree, _ = _merge_mappings({index: index_body})
        if conflicting_names.intersection(tree):
            owners.append(index)
    shape.field_case_indices = tuple(owners) or (relation,)
    shape.columns = []


def _discover_fallback(client: EsHttpClient, relation: str, flavor: str, original: TableShape,
                       tree: Mapping[str, Any], comment: str | None, mapping_error: str | None,
                       evidence: list[str]) -> TableShape:
    visibility = FieldVisibility(client, relation, {name: info["nested_paths"] for name, info in tree.items()
                                                    if info.get("nested_paths")})
    source_only = {name for name, info in tree.items() if info.get("source_only")}
    for source, label in (("mapping", "映射接口"), ("sql_describe", "SQL DESCRIBE")):
        if source == "mapping":
            if mapping_error:
                evidence.append(f"{label}{mapping_error}")
                continue
            candidates = {name: info["kind"] for name, info in tree.items() if info.get("kind")}
        else:
            candidates = attempt(lambda: describe_fields(client, relation, flavor), label, evidence)
            if candidates is None:
                continue
        visible = visibility.check(candidates, source_only=source_only)
        verified = {name: kind for name, kind in candidates.items() if name in visible}
        shape = _fallback_shape(verified, tree, comment, flavor)
        if shape.columns:
            shape.columns_source = source
            shape.visibility_note = visibility.summary()
            shape.visibility_unverified = visibility.unverified_note()
            return shape
        if not original.skipped_types and shape.skipped_types:
            original.skipped_types = shape.skipped_types
        result = f"返回 {len(candidates)} 个字段，未证实有可查询字段" if candidates else "返回空"
        evidence.append(f"{label}{result}")

    selected = select_fields(client, relation, flavor, visibility, source_only, evidence)
    shape = _fallback_shape(selected, tree, comment, flavor)
    if shape.columns:
        shape.columns_source = "sql_select"
        shape.visibility_note = visibility.summary()
        shape.visibility_unverified = visibility.unverified_note()
        return shape
    if selected:
        evidence.append("SQL 样本中的可见字段类型或写法不受支持")
    if not original.skipped_types and shape.skipped_types:
        original.skipped_types = shape.skipped_types
    if summary := visibility.summary():
        evidence.append(summary)
    return original


def _fallback_shape(fields: Mapping[str, str], tree: Mapping[str, Any], comment: str | None, flavor: str) -> TableShape:
    typed = {name: {kind or tree.get(name, {}).get("kind") or "未知类型": {}} for name, kind in fields.items()}
    return _shape_columns(typed, tree, comment, flavor)


def _analyzer_label(info: Mapping[str, Any]) -> str:
    analyzer = info.get("analyzer")
    search_analyzer = info.get("search_analyzer")
    if analyzer and search_analyzer and search_analyzer != analyzer:
        return f"分词器 {analyzer}（搜索分词器 {search_analyzer}）"
    if analyzer:
        return f"分词器 {analyzer}"
    if search_analyzer:
        return f"搜索分词器 {search_analyzer}"
    return ""


def _shape_columns(fields: Mapping[str, Mapping[str, Any]], tree: Mapping[str, Any],
                   comment: str | None, flavor: str, *, column_limit: int | None = None) -> TableShape:
    match_function = "MATCH_QUERY" if flavor == "opendistro" else "MATCH"
    columns: list[dict[str, Any]] = []
    skipped_types: Counter[str] = Counter()
    field_count = 0
    unsupported = 0
    skipped_names = 0
    seen = 0
    names_by_case: dict[str, list[str]] = {}
    analyzed_text_fields: dict[str, str] = {}

    def order(path: str) -> tuple[int, str]:
        return (tree.get(path, {}).get("order", 10**9), path)

    for path in sorted(fields, key=order):
        by_type = fields[path]
        if path.startswith("_") or not isinstance(by_type, Mapping):
            continue
        by_type = {t: info for t, info in by_type.items() if isinstance(t, str) and isinstance(info, Mapping)}
        if not by_type or any(info.get("metadata_field") for info in by_type.values()):
            continue
        field_count += 1
        if set(by_type) - _CONTAINERS:
            seen += 1
        if set(by_type) <= _CONTAINERS and flavor != "opendistro":
            skipped_types.update(by_type.keys())
            continue
        types = list(by_type) if flavor == "opendistro" else [t for t in by_type if t not in _CONTAINERS]
        parent = _multi_parent(path, fields, tree)
        if parent is not None and flavor in ("opendistro", "opensearch"):
            skipped_types["多字段子字段"] += 1
            continue  # opendistro 解析不了 name.keyword，直接用父字段
        if flavor == "nlpcn" and not _NLPCN_NAME.match(path):
            skipped_names += 1
            skipped_types["字段名含空格或标点"] += 1
            continue
        comment_parts: list[str] = []
        if flavor == "opendistro" and path.casefold().startswith("udf_"):
            comment_parts.append("MRS OpenDistro SQL 不支持查询以 UDF_ 开头的字段")
        meta = tree.get(path, {}).get("meta") or {}
        if meta.get("description"):
            comment_parts.append(str(meta["description"]))
        supported = [t for t in types if _column_type(t, flavor) is not None]
        if not supported:
            unsupported += 1
            skipped_types.update(types)
            continue
        if len(supported) > 1:
            if all(t in _INTEGER | _FLOAT for t in supported):
                column_type: Any = sa.Float()
            else:
                column_type = sa.String()
            comment_parts.append("类型冲突：" + "、".join(f"{t}（{', '.join((by_type[t].get('indices') or [])[:3]) or '部分索引'}）" for t in supported))
            primary = "keyword"
        else:
            primary = supported[0]
            column_type = _column_type(primary, flavor)
        if primary in _CONTAINERS:
            comment_parts.append(f"{primary} 字段，以 JSON 显示")
        if primary == "binary":
            comment_parts.append("二进制字段，以 Base64 文本显示")
        if primary in _TEXT:
            keyword = _keyword_child(path, fields, tree)
            info = tree.get(path, {})
            analyzer_text = _analyzer_label(info)
            if keyword and flavor == "nlpcn":
                prefix = f"全文字段（{analyzer_text}）" if analyzer_text else "全文字段"
                comment_parts.append(f"{prefix}，不能分组、排序或聚合；用 {keyword}")
            elif keyword:
                prefix = f"全文字段（{analyzer_text}）" if analyzer_text else "全文字段"
                comment_parts.append(f"{prefix}；分组、排序、等值比较按精确值进行")
            else:
                analyzed_text_fields[path] = info.get("analyzer") or info.get("search_analyzer") or "default"
                detail = f"无 keyword 子字段，{analyzer_text}" if analyzer_text else "无 keyword 子字段"
                comment_parts.append(f"全文字段：不能分组、排序或等值比较，只能做全文检索（{match_function}）；{detail}，等值比较（=）可能匹配不到原文")
        if parent is not None:
            comment_parts.append(f"{parent} 的精确值子字段")
        field_info = tree.get(path, {})
        if field_info.get("alias_of"):
            comment_parts.append(f"字段别名，指向 {field_info['alias_of']}")
        if field_info.get("date_format"):
            comment_parts.append(f"日期格式 {field_info['date_format']}")
        if field_info.get("enabled") is False:
            comment_parts.append("enabled=false：未建立索引，不能过滤、分组或排序，仅返回原始值")
        else:
            if field_info.get("index") is False:
                comment_parts.append("index=false：未建立倒排索引，不能用于 WHERE 精确条件过滤")
            non_agg = (field_info.get("doc_values") is False
                       or (primary not in _TEXT | _CONTAINERS | _GEO | {"binary"}
                           and any(meta.get("aggregatable") is False for meta in by_type.values())))
            if non_agg:
                comment_parts.append("doc_values 已禁用：不能分组、排序或聚合")
        if field_info.get("nested") or _under_nested(path, fields):
            comment_parts.append("nested 字段：不能与外层字段混合聚合")
        names_by_case.setdefault(path.casefold(), []).append(path)
        columns.append({"name": path, "type": column_type, "nullable": True, "default": None,
                        "comment": "；".join(comment_parts) or None})
    notes = [comment] if comment else []
    if unsupported:
        notes.append(f"另有 {unsupported} 个字段类型不支持 SQL，未列出")
    if skipped_names:
        notes.append(f"另有 {skipped_names} 个字段的名字含空格或标点，这种 SQL 插件查询不了，未列出")
    if column_limit is not None and len(columns) > column_limit:
        notes.append(f"字段超过 {column_limit} 个，只列出前 {column_limit} 个（另有 {len(columns) - column_limit} 个）")
        columns = columns[:column_limit]
    return TableShape(columns=columns, comment="。".join(notes) if notes else None, fields_seen=seen,
                      mapping_fields=len(tree), field_count=field_count, skipped_types=dict(skipped_types),
                      field_case_conflicts=tuple(tuple(group) for group in names_by_case.values() if len(group) > 1),
                      analyzed_text_fields=analyzed_text_fields)


def _multi_parent(path: str, fields: Mapping[str, Any], tree: Mapping[str, Any]) -> str | None:
    """``name.keyword`` 这类多字段子字段的父字段；``address.city`` 这种对象子字段返回 None。"""
    if tree.get(path, {}).get("multi_parent"):
        return str(tree[path]["multi_parent"])
    if "." not in path:
        return None
    parent = path.rsplit(".", 1)[0]
    types = fields.get(parent)
    if isinstance(types, Mapping) and types and not set(types) & _CONTAINERS:
        return parent
    return None


def _keyword_child(path: str, fields: Mapping[str, Any], tree: Mapping[str, Any]) -> str | None:
    if tree.get(path, {}).get("keyword_child"):
        return str(tree[path]["keyword_child"])
    for candidate, types in fields.items():
        if candidate.startswith(path + ".") and "." not in candidate[len(path) + 1:] and isinstance(types, Mapping) and "keyword" in types:
            return candidate
    return None


def _under_nested(path: str, fields: Mapping[str, Any]) -> bool:
    parts = path.split(".")
    for i in range(1, len(parts)):
        types = fields.get(".".join(parts[:i]))
        if isinstance(types, Mapping) and "nested" in types:
            return True
    return False
