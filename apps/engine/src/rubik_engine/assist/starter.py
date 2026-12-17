"""Build starter suggestions from knowledge, then verify source-level SQL read-only.

Table examples are reference-checked drafts; only source starter items execute SQL.
No generated values replace the independently collected column date profiles.
"""
from __future__ import annotations

from ..hb.aux_model_pages import complete_value, retain_inline, stream_with_result_pages

import asyncio
import json
import re
import time
from contextlib import nullcontext
from dataclasses import dataclass
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

import sqlglot
from sqlglot.optimizer.qualify import qualify
from sqlglot.schema import MappingSchema

from ..errors import Unprocessable
from ..concurrency.pools import finish_pool_task, run_in_pool, save_in_pool, submit_in_pool
from ..knowledge.safety import Schema
from ..knowledge.profile import ANSWERS as JSON_ANSWERS
from ..knowledge.profile_requests import AdaptiveLimit, START_CONCURRENCY, congestion_failure
from ..llm.adaptive import request_with_timeout
from ..llm.public_errors import ModelTimeoutError, model_error_message
from ..llm.waits import model_stall_s, request_class
from ..llm.validation_feedback import format_validation_error
from ..sources import open_database
from ..sources.guard import check_sql
from ..sources.diagnostics import explain_failure
from ..sources.kinds import get as get_kind
from ..sources.kinds.engine import resolve
from ..sources.redact import public_error
from ..storage.db import now_iso
from ..utils.jsonish import strip_fence
from ..utils.timing import Stopwatch

SQL_TIMEOUT_S = 20
SQL_ROWS = 100
TABLE_BATCH_SIZE = 20
SOURCE_CANDIDATES = 16
MAX_STARTERS = 12
DESCRIPTION_MAX_CHARS = 200
MAX_PROMPT_CHARS = 60_000
TABLE_CONTEXT_CHARS = 4_000
MAX_MODEL_COLUMNS = 16
_HAN = re.compile(r"[\u3400-\u9fff]")
_TEMP = re.compile(r"(?:^|[_.-])(?:tmp|temp|backup|bak|test|staging)(?:$|[_.-])", re.I)
_EVENT = re.compile(r"date|time|日期|时间", re.I)
_AMOUNT = re.compile(r"amount|price|balance|revenue|cost|金额|价格|余额|收入|费用", re.I)
CHINESE_INSTRUCTION = "无论元数据使用什么语言，所有问题和业务对象概括必须使用中文；物理表名、字段名只放在 SQL 和引用字段中，问题中用中文业务称呼。"
CONNECTION_ERROR = "生成时连不上数据库，推荐问题没能验证"
SINGLE_ROW_REASON = "结果只有一行，不适合这个问题"
_MULTI_ROW = re.compile(r"变化|趋势|走势|对比|比较|排名|排行|占比|比例|(?<![当之以])前\s*(?:\d+|[一二三四五六七八九十百两]+)|top\s*\d+|trend|ranking|comparison|share", re.I)
AUTO_ERROR = {"message": "推荐问题暂未生成，知识库仍可正常使用。", "detail": "没有可用的推荐问题，请重新生成。"}
_BIRTH = re.compile(r"birth|(?:^|[\s_])dob|出生|生日|生年月", re.I)


def parse_payload(text: str, *, strict: bool = False) -> dict[str, Any]:
    try:
        payload = json.loads(strip_fence((text or "").strip()))
    except (ValueError, TypeError):
        if strict:
            raise
        return {}
    if strict and not isinstance(payload, (dict, list)):
        raise ValueError("JSON 顶层必须是对象或数组")
    return payload if isinstance(payload, dict) else {"items": payload} if isinstance(payload, list) else {}


def chinese_text(text):
    """Require Chinese prose, while allowing short business acronyms such as DC."""
    count = len(_HAN.findall(str(text or "")))
    return count >= 2 and count >= len(re.findall(r"[A-Za-z]{2,}", str(text or "")))


def _json(value):
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def _column_key(column):
    text = " ".join(str(column.get(k) or "") for k in ("name", "desc", "datatype"))
    return (not bool(_EVENT.search(text) and not _BIRTH.search(text)),
            not bool(_AMOUNT.search(text)), not bool(column.get("desc")),
            not bool(re.search(r"(?:^|_)id$|status|category|类别|状态", text, re.I)), str(column.get("name", "")))


def model_tables(tables):
    """Keep the baseline table view inline and retain the omitted full records."""
    out = []
    for table in tables:
        row = {k: str(table[k] or "")[:DESCRIPTION_MAX_CHARS] if k == "desc" else table[k]
               for k in ("relation_id", "name", "desc", "n_rows") if k in table}
        row["columns"] = []
        for column in sorted(table.get("columns", []), key=_column_key):
            col = {k: str(column[k] or "")[:DESCRIPTION_MAX_CHARS] if k == "desc" else column[k]
                   for k in ("name", "datatype", "desc") if k in column}
            if len(_json(row)) + len(_json(col)) + 1 > TABLE_CONTEXT_CHARS:
                continue
            row["columns"].append(col)
            if len(row["columns"]) >= MAX_MODEL_COLUMNS:
                break
        out.append(row)
    full = [{**{key: str(table[key] or "") if key == "desc" else table[key]
                 for key in ("relation_id", "name", "desc", "n_rows") if key in table},
             "columns": [{key: str(column[key] or "") if key == "desc" else column[key]
                          for key in ("name", "datatype", "desc") if key in column}
                         for column in sorted(table.get("columns", []), key=_column_key)]}
            for table in tables]
    return retain_inline(out, full)


def source_context(tables, rules, imported, table_cache, *, case_sensitive_names=False):
    """Retain eligible source inputs without character-based selection.

The existing temporary-table preference and physical-reference validity filter
remain semantic selection rules; paging never widens the permitted catalog.
"""
    def priority(table):
        cols = table.get("columns", [])
        text = [" ".join(str(c.get(k) or "") for k in ("name", "desc", "datatype")) for c in cols]
        described = bool(str(table.get("desc") or "").strip()) or any(c.get("desc") for c in cols)
        useful = len(cols) <= 64 and any(_EVENT.search(t) and not _BIRTH.search(t) for t in text) and any(_AMOUNT.search(t) for t in text)
        profiled = any(c.get("profile_metrics") for c in cols)
        rows = table.get("n_rows")
        return (not described, not useful, not profiled, -(rows if isinstance(rows, (int, float)) else 0), table["relation_id"])
    eligible = [t for t in tables if not _TEMP.search(t["relation_id"])] or tables
    selected, size = [], 2
    for table in sorted(eligible, key=priority):
        row = model_tables([table])[0]
        cost = len(_json(row)) + 1
        if size + cost <= 36_000:
            selected.append(row)
            size += cost
    names = {t["relation_id"] for t in selected}
    context = {"tables": selected, "catalog_table_count": len(tables)}
    def pack(rows, budget):
        result, used = [], 2
        for row in rows:
            cost = len(_json(row)) + 1
            if used + cost <= budget:
                result.append(row)
                used += cost
        return result
    context["rules"] = pack(({k: str(r[k])[:500] for k in ("title", "desc") if k in r} for r in rules), 2_000)
    context["imported_examples"] = pack(({k: e[k] for k in ("question", "sql", "tables") if k in e}
        for e in imported if isinstance(e, dict) and all(_physical_table(n, names, case_sensitive_names=case_sensitive_names) for n in e.get("tables", []))), 6_000)
    context["table_examples"] = pack(({"relation_id": name, "items": table_cache[name].get("items", [])[:2]}
        for name in sorted(names) if name in table_cache), 8_000)
    all_names = {table["relation_id"] for table in eligible}
    full = {"tables": complete_value(model_tables(sorted(eligible, key=priority))), "catalog_table_count": len(tables),
            "rules": [{key: str(rule[key]) for key in ("title", "desc") if key in rule} for rule in rules],
            "imported_examples": [{key: example[key] for key in ("question", "sql", "tables") if key in example} for example in imported
                if isinstance(example, dict) and all(_physical_table(name, all_names, case_sensitive_names=case_sensitive_names) for name in example.get("tables", []))],
            "table_examples": [{"relation_id": name, "items": table_cache[name].get("items", [])}
                               for name in sorted(all_names) if name in table_cache]}
    return retain_inline(context, full)


def bounded_prompt(prefix, context):
    prompt = prefix + "\n" + _json(context)
    return retain_inline(prompt, prefix + "\n" + _json(complete_value(context)))


def _physical_table(name: Any, tables: set[str], *, case_sensitive_names=False) -> str | None:
    """Resolve only an exact relation_id or an unambiguous bare table alias."""
    if not isinstance(name, str):
        return None
    if name in tables:
        return name
    if "." in name:
        return None
    return Schema([{"name": table} for table in tables], [], case_sensitive_names=case_sensitive_names).table(name)


def _dialect_instruction(dialect: str, notes: tuple[str, ...] = (), *, extract: bool = True) -> str:
    hint = f"当前数据库 SQL 方言为 {dialect}。"
    if not extract:
        hint += "SQLite 日期年份用 CAST(STRFTIME('%Y', 日期列) AS INTEGER)，日期用 DATE(日期列)，不要使用 EXTRACT。"
    if notes:
        # 类型的方言须知（SqlTraits.prompt_notes，英文），与问答上下文同一份
        hint += "方言须知：" + " ".join(notes)
    return hint


def normalize_references(sql: str, tables: set[str], dialect: str, columns=None) -> str:
    """Repair quoting of catalog identities and SQL-local aliases, never add references.

    Only an exact catalog path may be split into parts. Literals/comments remain
    data; unknown physical identifiers still go through the unchanged guards.
    """
    try:
        roots = [r for r in sqlglot.parse(sql, read=dialect) if r is not None]
        if len(roots) != 1:
            return sql
        root = roots[0]
        known_columns = {c["name"] for name in tables for c in (columns or {}).get(name, [])}
        paths = {f"{name}.{c['name']}": (name, c['name']) for name in tables for c in (columns or {}).get(name, [])}
        # Projected aliases are SQL-local names, not additional catalog columns.
        aliases = {n.alias for n in root.find_all(sqlglot.exp.Alias)}
        aliases.update(n.name for n in root.find_all(sqlglot.exp.TableAlias))
        aliases.update(c.name for n in root.find_all(sqlglot.exp.TableAlias) for c in (n.args.get("columns") or []))
        ctes = {n.alias_or_name for n in root.find_all(sqlglot.exp.CTE)}
        def physical_table(name):
            # Construct each catalog segment as an identifier directly.
            parts = name.split(".")
            return sqlglot.exp.Table(**{key: sqlglot.exp.to_identifier(part, quoted=True)
                for key, part in zip(("this", "db", "catalog"), reversed(parts))})
        for table in root.find_all(sqlglot.exp.Table):
            if table.db or not isinstance(table.this, sqlglot.exp.Identifier):
                continue
            if table.this.args.get("quoted") and table.name in tables and "." in table.name:
                physical = physical_table(table.name)
                for key in ("this", "db", "catalog"):
                    table.set(key, physical.args.get(key))
        # Hive parses double-quoted expressions as strings. Only a double-quoted
        # token exactly matching a catalog column path is an identifier repair.
        for literal in list(root.find_all(sqlglot.exp.Literal)):
            start = literal.meta.get("start")
            if literal.is_string and start is not None and sql[start:start + 1] == '"' and literal.this in paths:
                literal.replace(sqlglot.exp.column(literal.this, quoted=True))
        for column in list(root.find_all(sqlglot.exp.Column)):
            if column.table in tables and column.args.get("table").args.get("quoted") and not column.db:
                physical = physical_table(column.table)
                column.set("table", physical.this.copy())
                column.set("db", physical.args.get("db"))
                column.set("catalog", physical.args.get("catalog"))
            if column.table or not isinstance(column.this, sqlglot.exp.Identifier) or not column.this.args.get("quoted"):
                continue
            if column.name in paths and column.name not in known_columns:
                table_name, column_name = paths[column.name]
                physical = physical_table(table_name)
                column.set("this", sqlglot.exp.to_identifier(column_name, quoted=True))
                column.set("table", physical.this.copy())
                column.set("db", physical.args.get("db"))
                column.set("catalog", physical.args.get("catalog"))
        physical_parts = {part for name in tables for part in name.split(".")}
        for identifier in root.find_all(sqlglot.exp.Identifier):
            if identifier.name in known_columns | physical_parts | aliases | ctes:
                identifier.set("quoted", True)
        return root.sql(dialect=dialect)
    except Exception:
        return sql


@dataclass(frozen=True)
class VerificationResult:
    accepted: bool
    reason: str | None = None
    detail: str | None = None
    connection_failed: bool = False

    def __bool__(self):
        return self.accepted


def _execution_failure(error, *, timed_out=False):
    exc = error if isinstance(error, BaseException) else RuntimeError(str(error or "推荐问题 SQL 超时"))
    chain, current = [], exc
    while current is not None and all(current is not previous for previous in chain):
        chain.append(current)
        current = (getattr(current, "source_error", None) or getattr(current, "orig", None)
                   or current.__cause__ or current.__context__)
    text = " | ".join(public_error(e) for e in chain)
    connection = any(isinstance(e, ConnectionError) for e in chain) or bool(re.search(
        r"connection refused|can'?t connect|could not connect|unable to connect|failed to establish.*connection|"
        r"no route to host|network is unreachable|10061|actively refused|连接被拒绝|无法连接", text, re.I))
    diagnosis = explain_failure(text)
    connection = connection or bool(diagnosis and diagnosis[0] in {"resolve", "tls", "handshake"})
    return VerificationResult(False, CONNECTION_ERROR if connection else "SQL 验证超时" if timed_out else "SQL 执行失败",
                              text, connection)


def checked_items(raw: Any, tables: set[str], kind: str, columns=None, *, reference_tables=None,
                  connection: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Use the existing SQL AST guard, including physical refs omitted by the model.

    ``kind`` is the source kind; its ``SqlTraits`` (with ``connection`` for per-connection traits) give the dialect.
    """
    kd = get_kind(kind)
    dialect = resolve(kd.sql.sqlglot_dialect, connection or {})
    from ..sources.identifier_case import case_sensitive
    exact = kd.sql.identifier_case == "mysql-server" and case_sensitive(kind, connection=connection)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        question = re.sub(r"\s+", " ", str(item.get("question") or "")).strip()
        declared = item.get("tables") or []
        if not chinese_text(question) or len(question) > 120 or question in seen or not isinstance(declared, list):
            continue
        declared = [_physical_table(t, tables if reference_tables is None else reference_tables, case_sensitive_names=exact) for t in declared]
        if any(t is None or t not in tables for t in declared):
            continue
        normalized = normalize_references(str(item.get("sql") or ""), tables, dialect, columns)
        guard = check_sql(normalized, traits=kd.sql, connection=connection or {}, label=kd.label,
                          allowed_tables=tables, max_rows=SQL_ROWS)
        if not guard.ok or not guard.tables:
            continue
        sql = guard.sql
        if columns is not None:
            schema = MappingSchema(dialect=dialect)
            try:
                for name in tables:
                    schema.add_table(name, {c["name"]: "UNKNOWN" for c in columns.get(name, [])}, dialect=dialect)
                qualify(sqlglot.parse_one(guard.sql, read=dialect), dialect=dialect, schema=schema,
                        infer_schema=False, validate_qualify_columns=True, identify=False)
            except Exception:
                continue
        if not kd.sql.extract:
            # 没有 EXTRACT 的方言（SQLite）：年份改写成 STRFTIME，表名一律加引号
            tree = sqlglot.parse_one(sql, read=dialect)
            for extract in list(tree.find_all(sqlglot.exp.Extract)):
                if extract.this.name.casefold() == "year":
                    extract.replace(sqlglot.exp.Cast(
                        this=sqlglot.exp.Anonymous(this="STRFTIME", expressions=[
                            sqlglot.exp.Literal.string("%Y"), extract.expression.copy()]),
                        to=sqlglot.exp.DataType.build("INTEGER")))
            cte_names = {cte.alias_or_name.casefold() for cte in tree.find_all(sqlglot.exp.CTE)}
            for table in tree.find_all(sqlglot.exp.Table):
                if table.args.get("db") is None and table.name.casefold() in cte_names:
                    continue
                for identifier in table.parts:
                    identifier.set("quoted", True)
            sql = tree.sql(dialect=dialect)
        refs = list(dict.fromkeys([*declared, *(_physical_table(t, tables, case_sensitive_names=exact) or t for t in guard.tables)]))
        out.append({"question": question, "sql": sql, "tables": refs, **({"kind": item["kind"]} if isinstance(item.get("kind"), str) else {})})
        seen.add(question)
    return out


def _date_value(value: Any) -> str | None:
    if isinstance(value, (datetime, date)):
        return value.isoformat()[:10]
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10]).isoformat()
        except ValueError:
            return None
    return None


def overview(payload: dict[str, Any], tables: list[dict[str, Any]]) -> dict[str, Any]:
    available = {t["relation_id"]: t for t in tables}
    names = set(available)
    selected: list[dict[str, str]] = []
    starts: list[str] = []
    ends: list[str] = []
    raw = payload.get("overview") or payload
    for chosen in raw.get("event_date_columns", []) if isinstance(raw, dict) else []:
        if not isinstance(chosen, dict):
            continue
        name = _physical_table(chosen.get("table"), names)
        if name is None:
            continue
        table = available[name]
        col = next((c for c in table.get("columns", []) if c["name"] == chosen.get("column")), None)
        if col is None or _BIRTH.search(" ".join(str(col.get(k) or "") for k in ("name", "desc", "knowledge_metadata"))):
            continue
        metrics = col.get("profile_metrics") or {}
        start, end = _date_value(metrics.get("min")), _date_value(metrics.get("max"))
        if not start or not end or start > end or metrics.get("min_truncated") or metrics.get("max_truncated"):
            continue
        selected.append({"table": name, "column": col["name"]})
        starts.append(start)
        ends.append(end)
    group = raw.get("table_group", "") if isinstance(raw, dict) else ""
    return {"table_group": str(group or "")[:500] if chinese_text(group) else "业务数据", "event_date_columns": selected,
            "date_start": min(starts) if starts else None, "date_end": max(ends) if ends else None, "table_count": len(tables)}


class StarterGenerator:
    def __init__(self, service):
        self.service = service

    def _sql(self, source) -> tuple[str, dict[str, Any], tuple[str, ...]]:
        """``(sqlglot 方言, 连接, 方言须知)``，都由类型的 SqlTraits 给；只有按连接算方言的类型（ES 风味）才读连接。"""
        traits = get_kind(source["kind"]).sql
        connection: dict[str, Any] = {}
        if callable(traits.sqlglot_dialect):
            connection = dict(self.service.catalog.source_spec(source["id"]).connection)
        if traits.identifier_case == "mysql-server":
            connection["lower_case_table_names"] = 0 if source.get("case_sensitive_names", True) else 1
        return resolve(traits.sqlglot_dialect, connection), connection, tuple(traits.prompt_notes(connection))

    def knowledge(self, source):
        tables = self.service.catalog.source_tables(source["id"])["tables"]
        tables = [{**t, "relation_id": t.get("relation_id") or t["name"]} for t in tables]
        ws, meta = self.service.workspaces.open(source["id"], source["active_version"], expected_dimension=None, lease=True)
        try:
            from ..sources.identifier_case import configured_view
            ws, _ = configured_view(ws, meta, self.service.catalog.source_spec(source["id"]))
            where = {"db_id": {"$eq": source["id"]}}
            examples = ws.rows(ws.entities.Example, where, select=["question", "sql", "tables"])
            rules = ws.rows(ws.entities.Rule, where, select=["title", "desc"])
            return tables, examples, rules
        finally:
            self.service.workspaces.release(source["id"], source["active_version"])

    async def ask(self, prompt):
        with request_class("background"):
            try:
                return await request_with_timeout(self._ask(prompt), model_stall_s())
            except TimeoutError as exc:
                raise ModelTimeoutError(model_error_message(exc)) from exc

    async def _ask(self, prompt):
        source = await save_in_pool(self.service.catalog.get_source, self._source_id)
        model = await save_in_pool(self.service.source_chat, source)
        if model is None:
            raise Unprocessable("尚未配置对话模型，请先在「模型」里添加", code="chat_model_missing")
        client = await save_in_pool(self.service.models.chat_client, model.id)
        actual_model = model.model
        messages = [{"role": "user", "content": prompt}]
        # Match the existing description/conversion correction budget: retry
        # only the rejected answer, retaining the original prompt and response.
        for answer in range(1, JSON_ANSWERS + 1):
            text = ""
            async for chunk in stream_with_result_pages(client, messages, tools=None,
                                             system="你是 RubikSQL 数据分析助手。仅返回 JSON；所有 SQL 必须只读且只使用输入中的物理表。" + CHINESE_INSTRUCTION):
                text += chunk.text
                actual_model = getattr(chunk, "model", None) or actual_model
            try:
                return parse_payload(text, strict=True), actual_model
            except (ValueError, TypeError) as exc:
                reason = format_validation_error(exc, submitted=text, json_location_separator="")
                if answer == JSON_ANSWERS:
                    raise Unprocessable(f"模型连续 {JSON_ANSWERS} 次未返回有效 JSON：{reason}", code="assist_invalid_json",
                                        detail={"reason": reason}) from exc
                messages += [{"role": "assistant", "content": text},
                             {"role": "user", "content": f"上一条回答不是有效 JSON：{reason}。请修正 JSON 格式并返回完整结果；"
                              "保留原有业务问题和只读 SQL，不要添加解释或 Markdown 围栏。"}]

    async def table_examples(self, source, tables, previous, changed_tables):
        names = {t["relation_id"] for t in tables}
        kept = {n: {**v, "version": source["active_version"]} for n, v in previous.items()
                if n in names and not v.get("error") and v.get("items")
                and ((v.get("version") == source["active_version"] and len(v["items"]) >= 2)
                     or (changed_tables is not None and n not in changed_tables))
                and all(chinese_text(i.get("question")) for i in v.get("items", []))}
        save = getattr(self.service, "_save_table_examples_batch", None)
        if kept and save is not None:
            await save_in_pool(save, source, kept)
        pending = [t for t in tables if t["relation_id"] not in kept]
        # Read the same shared endpoint window used by the physical transport;
        # admission and outcome feedback stay with that transport.
        endpoint_limit = None
        if self.service is not None and getattr(self.service, "models", None) is not None:
            model = await save_in_pool(self.service.source_chat, source)
            if model is not None:
                endpoint_limit = getattr(await save_in_pool(self.service.models.chat_client, model.id), "adaptive_limiter", None)
        local_limit = AdaptiveLimit(None, window=START_CONCURRENCY)
        dialect, connection, notes = await save_in_pool(self._sql, source)

        async def batch(group):
            payload, _ = await self.ask(bounded_prompt(_dialect_instruction(dialect, notes, extract=get_kind(source["kind"]).sql.extract) + CHINESE_INSTRUCTION + "为每张表生成 2-3 条具体可回答的业务问题，配只读 SQL 与 tables。只返回 "
                '{"table_examples":{"物理表名":[{"question":"...","sql":"...","tables":["..."]}]}}。'
                "每张表的问题只能使用该物理表，禁止 JOIN 或引用其他表。table_examples 的键和 tables 必须使用输入中的 relation_id。"
                "SQL 中的物理表名须按数据库方言正确引用，关键词表名必须加标识符引号。"
                "不要提不存在的字段。采用中文业务口吻，不出现 SQL、原始表名和字段名。"
                "表和字段说明可能已缩短，仅展示关键字段，物理表名、字段名和类型保持完整。表结构：", model_tables(group)))
            supplied = payload.get("table_examples") or {}
            supplied = supplied if isinstance(supplied, dict) else {}
            canonical = {name: items for name, items in supplied.items() if name in names}
            for name, items in supplied.items():
                physical = _physical_table(name, names, case_sensitive_names=get_kind(source["kind"]).sql.identifier_case == "mysql-server" and source.get("case_sensitive_names", True))
                if physical is not None:
                    canonical.setdefault(physical, items)
            results = {}
            for table in group:
                name = table["relation_id"]
                items = checked_items(canonical.get(name, []), {name}, source["kind"], {name: table.get("columns", [])},
                                      reference_tables=names, connection=connection)[:3]
                results[name] = {"version": source["active_version"], "items": items,
                                 **({"error": "生成结果未达到两条有效的单表问题，请重新生成。"} if len(items) < 2 else {})}
            return results
        groups, group, size = [], [], 2
        for table in pending:
            cost = len(_json(model_tables([table])[0])) + 1
            if group and (len(group) >= TABLE_BATCH_SIZE or size + cost > 55_000):
                groups.append(group)
                group, size = [], 2
            group.append(table)
            size += cost
        if group:
            groups.append(group)
        tasks, results, next_group = {}, {}, 0
        build = getattr(endpoint_limit, "build", None)
        workload = build() if callable(build) else nullcontext()
        workload.__enter__()
        try:
            while next_group < len(groups) or tasks:
                while next_group < len(groups) and len(tasks) < (endpoint_limit.current if endpoint_limit is not None else local_limit.window):
                    task = asyncio.create_task(batch(groups[next_group]))
                    tasks[task] = (next_group, local_limit.epoch)
                    next_group += 1
                if not tasks:
                    await asyncio.sleep(0.05)
                    continue
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in sorted(done, key=lambda task: (task.cancelled() or task.exception() is None, tasks[task][0])):
                    index, epoch = tasks.pop(task)
                    try:
                        results[index] = task.result()
                    except Exception as exc:
                        results[index] = exc
                        completed = {table["relation_id"]: {"version": source["active_version"], "items": [],
                                     "error": exc.message if isinstance(exc, ModelTimeoutError) else
                                     "表内示例生成失败，请重新生成。"} for table in groups[index]}
                        if endpoint_limit is None and congestion_failure(exc):
                            local_limit.congested(epoch)
                    else:
                        completed = results[index]
                        if endpoint_limit is None:
                            local_limit.success(epoch)
                    kept.update(completed)
                    if save is not None:
                        await save_in_pool(save, source, completed)
        finally:
            try:
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                workload.__exit__(None, None, None)
        for result in (results[index] for index in range(len(groups))):
            if isinstance(result, BaseException):
                raise result
            kept.update(result)
        return kept

    def execute(self, source, item, limiter):
        control = getattr(limiter, "database_concurrency", limiter)
        before = getattr(limiter, "_before_source_statement", None)
        handle = None
        register = getattr(limiter, "register", None)
        unregister = getattr(limiter, "unregister", None)
        try:
            spec = self.service.catalog.source_spec(source["id"])
            connection = dict(spec.connection)
            # Hive connection config otherwise overrides the explicit statement timeout.
            connection["query_timeout_s"] = SQL_TIMEOUT_S
            handle = open_database(spec.kind, connection, sqlite_path=connection.get("path"), timeout_s=SQL_TIMEOUT_S,
                                   source_key=source["id"], max_connections=1, build=True)
            if register:
                register(handle)
            if before:
                before()
            started = time.monotonic()
            with control.measure(("starter", "verify")) if control is not None else nullcontext():
                if not handle.is_readonly(item["sql"]):
                    return VerificationResult(False, "SQL 未通过只读检查")
                result = handle.execute(item["sql"], max_rows=SQL_ROWS)
                load = getattr(limiter, "_load", None)
                if load is not None:
                    load.statement_finished(time.monotonic() - started)
                if result.error is not None or result.timed_out:
                    if control is not None:
                        control.failed(result.error or TimeoutError("starter SQL timeout"))
                    return _execution_failure(result.error, timed_out=result.timed_out)
                if not result.rows:
                    return VerificationResult(False, "结果为空")
                multiple = item.get("kind") in {"trend", "ranking", "share", "comparison"} or _MULTI_ROW.search(item.get("question", ""))
                if multiple and len(result.rows) < 2:
                    return VerificationResult(False, SINGLE_ROW_REASON)
                return VerificationResult(True)
        except Exception as exc:
            return _execution_failure(exc)
        finally:
            if handle is not None and unregister:
                unregister(handle)
            if handle is not None:
                handle.dispose()

    async def verify(self, source, items, limiter=None):
        control = getattr(limiter, "database_concurrency", limiter)
        # Admission is dynamic: reuse the build's current cap after each completion.
        pending, running, accepted = list(enumerate(items)), {}, []
        self.verification_outcomes = []
        try:
            while pending or running:
                cap = min(2, max(1, int(getattr(control, "current", 2))))
                # The local verification handles share a one-connection pool.
                # A second checkout cannot observe cancellation while queued.
                if source["kind"] == "sqlite":
                    cap = 1
                while pending and len(running) < cap:
                    index, item = pending.pop(0)
                    task = asyncio.create_task(finish_pool_task(submit_in_pool("starter", self.execute, source, item, limiter)))
                    running[task] = (index, item)
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    index, item = running.pop(task)
                    try:
                        verdict = task.result()
                        self.verification_outcomes.append({**item, "accepted": bool(verdict),
                            "reason": getattr(verdict, "reason", None), "detail": getattr(verdict, "detail", None),
                            "connection_failed": getattr(verdict, "connection_failed", False)})
                        if verdict:
                            accepted.append((index, item))
                    except Exception as exc:
                        verdict = _execution_failure(exc)
                        self.verification_outcomes.append({**item, **verdict.__dict__})
        finally:
            for task in running:
                task.cancel()
            if running:
                await finish_pool_task(asyncio.gather(*running, return_exceptions=True))
        return [item for _, item in sorted(accepted)]

    async def generate(self, source, *, previous=None, changed_tables=None, limiter=None, allow_empty=False):
        self._source_id = source["id"]
        watch = Stopwatch()
        tables, imported, rules = await finish_pool_task(submit_in_pool("starter", self.knowledge, source))
        names = {t["relation_id"] for t in tables}
        dialect, connection, notes = await save_in_pool(self._sql, source)
        table_cache = await self.table_examples(source, tables, previous or {}, changed_tables)
        context = source_context(tables, rules, imported, table_cache, case_sensitive_names=get_kind(source["kind"]).sql.identifier_case == "mysql-server" and source.get("case_sensitive_names", True))
        payload, model = await self.ask(bounded_prompt(
            _dialect_instruction(dialect, notes, extract=get_kind(source["kind"]).sql.extract) + CHINESE_INSTRUCTION + f"生成约 {SOURCE_CANDIDATES} 条互不重复、具体且能用现有数据回答的业务问题。优先保留已有示例的 SQL/tables，将英文示例问题改写为中文，"
            "采用中文业务人员口吻，不出现 SQL 或原始表名、字段名；SQL 必须可以直接执行，只用输入物理表和字段。"
            "tables 中的表名必须使用输入中的 relation_id。"
            "SQL 中的物理表名须按数据库方言正确引用，关键词表名必须加标识符引号。"
            "表和字段说明可能已缩短，仅展示选中表的关键字段，物理表名、字段名和类型保持完整。catalog_table_count 是全库表数。"
            "最前面两个问题必须是入门概览（记录有多少、有哪些类别或状态、最早和最晚业务日期），kind=overview；其余按趋势、排名、占比和对比排列。返回 "
            '{"items":[{"question":"...","sql":"...","tables":["..."],"kind":"overview|trend|ranking|share|comparison"}],'
            '"overview":{"table_group":"业务表组概括","event_date_columns":[{"table":"物理表名","column":"事件日期字段"}]}}。'
            "table_group 只返回如‘英雄、阵营、能力’这样的简短业务对象短语，不写表关系或整段介绍。"
            "事件日期必须有明确业务含义；出生日期、生日、人口属性日期不能作为数据时间范围。不要猜日期边界，程序会读取列统计。", context))
        candidates = payload.get("items") if isinstance(payload.get("items"), list) else []
        raw = [*imported[:MAX_STARTERS], *candidates[:SOURCE_CANDIDATES]]
        items = await self.verify(source, checked_items(raw, names, source["kind"],
            {t["relation_id"]: t.get("columns", []) for t in tables}, connection=connection), limiter)
        outcomes = getattr(self, "verification_outcomes", [])
        unavailable = next((row for row in outcomes if row.get("connection_failed")), None)
        if not items and not allow_empty:
            if unavailable:
                raise Unprocessable(CONNECTION_ERROR, code="assist_source_unreachable",
                                    detail=unavailable.get("detail"))
            raise Unprocessable("没有通过只读执行且返回非空结果的推荐问题", code="assist_empty")
        top = [i for i in items if i.get("kind") == "overview"][:2]
        note = "概览问题不足两条，已保留其他通过验证的推荐问题。" if items and len(top) < 2 else None
        imported_questions = {i.get("question") for i in imported if isinstance(i, dict)}
        preferred = [i for i in items if i not in top and i["question"] in imported_questions]
        rest = [i for i in items if i not in top and i not in preferred]
        order = {"trend": 0, "ranking": 1, "share": 2, "comparison": 3}
        rest.sort(key=lambda i: order.get(i.get("kind"), 4))
        items = (top + preferred + rest)[:MAX_STARTERS]
        table_failures = [name for name, row in table_cache.items() if row.get("error")]
        error = AUTO_ERROR.copy() if not items else {"message": "推荐问题已生成，部分表内示例暂不可用。",
                 "detail": f"{len(table_failures)} 张表没有生成至少两条有效示例，请重新生成。"} if table_failures else None
        if not items and unavailable:
            error = {"message": CONNECTION_ERROR, "detail": unavailable.get("detail") or CONNECTION_ERROR}
        return {"questions": [i["question"] for i in items], "items": items, "overview": overview(payload, tables),
                "model": model, "generated_model": model, "generated_at": now_iso(), "elapsed_ms": watch.ms,
                "table_examples": table_cache, "table_examples_version": source["active_version"], "version": source["active_version"],
                "verification_drops": [{k: row[k] for k in ("question", "tables", "reason")} for row in outcomes if not row["accepted"]],
                **({"error": error} if error else {}), **({"note": note} if note else {})}
