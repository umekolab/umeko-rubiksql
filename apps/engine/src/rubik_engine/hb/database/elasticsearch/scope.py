"""检查白名单内每个索引，并把可查询结果和跳过原因一起返回。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ....sources.allowlist import expand_rules, parse_rules
from ..net.errors import ConnectError
from .client import EsTimeout
from .errors import EsError, classify
from .field_discovery import error_detail
from .mapping import explain_empty_fields, list_relations, read_document_count, read_table, wildcard_permission_hint

if TYPE_CHECKING:
    from ....sources.spec import SourceSpec
    from .runtime import EsRuntime


@dataclass(frozen=True, slots=True)
class IndexCheck:
    name: str
    documents: int | None = None
    fields: int | None = None
    reason: str | None = None
    group: str | None = None
    note: str | None = None
    columns_source: str | None = None


class IndexScopeError(RuntimeError):
    def __init__(self, indices: list[IndexCheck]):
        super().__init__("\n".join(item.reason for item in indices if item.reason)
                         or "白名单没有匹配到可查询的 Elasticsearch 索引。")


def _problem(name: str, error: EsError | EsTimeout | ConnectError, *, pattern: bool,
             discovery_note: str | None = None) -> IndexCheck:
    if isinstance(error, EsError):
        if error.kinds() & {"index_closed_exception", "indexclosedexception"}:
            return IndexCheck(name, reason=error.diagnostic or _closed(name).reason, group="索引已关闭")
        if classify(error) in ("auth", "permission"):
            if pattern:
                reason = wildcard_permission_hint(name)
                return IndexCheck(name, reason=f"{reason} {discovery_note or error_detail(error)}", group="无法列出索引")
            return IndexCheck(name, reason=error.diagnostic or f"索引 {name} 的读取请求{error_detail(error)}。", group="没有读取权限")
        if error.status == 404 and error.kinds() & {"index_not_found_exception", "indexnotfoundexception"}:
            return IndexCheck(name, reason=f"索引 {name} 不存在或对当前账号不可见。 {error_detail(error)}", group="索引不存在")
        return IndexCheck(name, reason=error.diagnostic or f"读取索引 {name} 的字段信息失败（HTTP {error.status}）。", group="读取失败")
    if isinstance(error, EsTimeout):
        return IndexCheck(name, reason=getattr(error, "diagnostic", None) or f"读取索引 {name} 超时。", group="读取超时")
    return IndexCheck(name, reason=getattr(error, "diagnostic", None) or f"没有收到索引 {name} 的读取结果。", group="读取失败")


def _closed(name: str) -> IndexCheck:
    return IndexCheck(name, reason=f"索引 {name} 已关闭。请管理员打开索引，或从白名单移除。", group="索引已关闭")


def _check(runtime: EsRuntime, name: str, *, unresolved: bool, discovery_note: str | None = None) -> IndexCheck:
    from ....sources.introspect import IdentifierCapacityError, validate_identifier_capacity

    client = runtime.client()
    pattern = "*" in name
    try:
        try:
            shape = read_table(client, name, flavor=runtime.flavor_name)
        except (EsError, EsTimeout, ConnectError) as error:
            return _problem(name, error, pattern=pattern)
        except Exception as error:  # noqa: BLE001 — isolate per-index metadata parsing failures (#169)
            return IndexCheck(name, reason=f"读取索引 {name} 的字段信息失败（{type(error).__name__}）。", group="读取失败")
        if shape.field_case_conflicts:
            reason, group = explain_empty_fields(name, shape)
            return IndexCheck(name, fields=shape.field_count, reason=reason, group=group)
        count_notes: list[str] = []
        try:
            documents = read_document_count(client, name, flavor=runtime.flavor_name, evidence=count_notes)
        except (EsError, EsTimeout, ConnectError) as error:
            if shape.columns_source in (None, "field_caps") or not isinstance(error, EsError) or error.status not in (401, 403):
                problem = _problem(name, error, pattern=pattern)
                reason = " ".join((problem.reason or "", *count_notes))
                return IndexCheck(name, fields=shape.field_count, reason=shape.discovery_message(reason),
                                  group=problem.group)
            documents = None
    finally:
        client.close()
    if not shape.columns:
        error = shape.field_caps_error
        if error and error.kinds() & {"index_closed_exception", "indexclosedexception", "index_not_found_exception", "indexnotfoundexception"}:
            problem = _problem(name, error, pattern=pattern)
            return IndexCheck(name, documents, shape.field_count, shape.discovery_message(problem.reason or ""), problem.group)
        if (unresolved or pattern) and shape.mapping_status == 200 and not shape.mapping_found:
            problem = _no_match(name, pattern=pattern)
            return IndexCheck(name, documents, shape.field_count, shape.discovery_message(problem.reason or ""), problem.group)
        reason, group = explain_empty_fields(name, shape, documents=documents)
        return IndexCheck(name, documents, shape.field_count, " ".join(filter(None, (reason, *count_notes, discovery_note))), group)
    try:
        validate_identifier_capacity(runtime.kd.caps.pseudo_schema, name, (column["name"] for column in shape.columns))
    except IdentifierCapacityError as error:
        return IndexCheck(name, documents, shape.field_count, str(error), "索引名或字段名过长")
    notes = []
    if discovery_note:
        notes.append(discovery_note)
    source_label = {"mapping": "字段映射", "sql_describe": "SQL DESCRIBE", "sql_select": "SQL LIMIT 1"}.get(shape.columns_source)
    if source_label:
        notes.append(shape.discovery_message(f"已改用{source_label}读取可查询字段。字段来源为{source_label}。"))
    elif shape.discovery:
        notes.extend(shape.discovery)
    if shape.visibility_note:
        notes.append(shape.visibility_note)
    if shape.mapping_status == 403:
        notes.append("读取字段映射被拒绝（HTTP 403）")
    notes.extend(count_notes)
    return IndexCheck(name, documents, len(shape.columns), note="，".join(notes) or None, columns_source=shape.columns_source)


def _no_match(name: str, *, pattern: bool) -> IndexCheck:
    subject = f"模式 {name} 没有匹配到当前账号可见的索引" if pattern else f"当前账号看不到索引 {name}"
    return IndexCheck(name, reason=f"{subject}。请核对索引名和账号权限。", group="没有匹配到索引")


def check_indices(runtime: EsRuntime, spec: SourceSpec) -> list[IndexCheck]:
    kd = spec.kind_def
    rules = parse_rules("\n".join(spec.allowlist), kd.allowlist, kd.caps.pseudo_schema)
    client = runtime.client()
    try:
        relations = list_relations(client, ((rule.pattern, rule.literal) for rule in rules), scope=True)
    finally:
        client.close()
    catalog = [(kd.caps.pseudo_schema, name) for name in relations.tables + relations.views]
    targets: dict[str, IndexCheck | None] = {}
    unresolved: set[str] = set()
    for rule in rules:
        matches = expand_rules([rule], catalog, case_sensitive=False, allow_empty=True)
        for _, name in matches:
            targets.setdefault(name, _closed(name) if name in relations.closed else None)
        if matches:
            continue
        name = rule.pattern
        error = relations.rejected.get(name.replace("?", "*"))
        if rule.is_wildcard:
            note = relations.notes.get(name.replace("?", "*"))
            problem = _problem(name, error, pattern=True, discovery_note=note) if error else _no_match(name, pattern=True)
            if note and not (problem.reason or "").endswith(note):
                problem = IndexCheck(name, reason=f"{problem.reason} {note}", group=problem.group)
            targets.setdefault(name, problem)
        else:
            # The exact name came from the user. Check it even if discovery itself
            # was refused, using only that account's normal metadata permissions.
            unresolved.add(name)
            targets.setdefault(name, None)

    def check(item: tuple[str, IndexCheck | None]) -> IndexCheck:
        name, result = item
        return result or _check(runtime, name, unresolved=name in unresolved, discovery_note=relations.notes.get(name))

    bc = getattr(runtime, "build_concurrency", None)
    cap = getattr(bc, "manual_cap", None) or getattr(bc, "maximum", None)
    workers = min(4, max(1, len(targets)))
    if isinstance(cap, int) and cap > 0:
        workers = min(workers, cap)
    if workers <= 1:
        return [check(item) for item in targets.items()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Each worker needs the source operation's recovery progress callback.
        checks = [pool.submit(copy_context().run, check, item) for item in targets.items()]
        return [future.result() for future in checks]
