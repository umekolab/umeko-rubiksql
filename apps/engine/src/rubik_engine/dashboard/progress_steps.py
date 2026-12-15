"""Per-block generation facts published with ``dashboard.progress``.

Every fact comes from a call the block actually made: knowledge reads, the SQL
the model submitted (only table/field names and counts leave the engine), each
query's row count and duration, every result validation and its outcome, and
the accepted chart binding. Nothing here estimates remaining time or invents a
step; a step with no real record is simply absent.

The trail is an ordered list of finished steps. Entries carry a block-local
sequence number so a client can merge overlapping deliveries. Entries may also
carry a free ``label`` (and ``round``) supplied by other engine code, for
example an automatic re-run; clients render such labels as given.
"""
from __future__ import annotations

from datetime import datetime, timezone
import time

from .models import referenced_fields

KNOWLEDGE_TOOLS = frozenset({"get_rules", "get_examples", "expand_examples", "query_knowledge", "query_spec",
                             "get_db_info", "read_dashboard_template"})
SCHEMA_TOOLS = frozenset({"get_tab_info", "get_col_info", "search_columns", "search_values", "list_temp_tables"})
SQL_TOOLS = frozenset({"run_sql", "run_sql_base", "submit_final_sql", "save_sql_as_table"})
#: Steps sent with each event; earlier ones were delivered by earlier events.
TRAIL_SENT = 6
#: Entries kept per block, bounding memory on very long runs.
TRAIL_KEPT = 80

#: Short public reasons for a rejected submission, by the runner's own error code.
REJECTION_REASONS = {
    "dashboard_invalid_output": "结果格式需修正",
    "dashboard_invalid_binding": "图表字段与结果列不符",
    "dashboard_invalid_frame": "引用的结果不存在",
    "dashboard_frame_mismatch": "图表与提交的查询不符",
    "dashboard_invalid_lineage": "缺少来源查询",
    "dashboard_invalid_result": "结果与口径声明不符",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sql_names(sql: str) -> tuple[list[str], list[str]]:
    """Table and column names referenced by a statement; never the statement text."""
    try:
        import sqlglot
        from sqlglot import exp
        statement = sqlglot.parse_one(sql)
    except Exception:  # noqa: BLE001 - unparseable SQL simply contributes no names
        return [], []
    ctes = {cte.alias_or_name.lower() for cte in statement.find_all(exp.CTE)}
    tables = list(dict.fromkeys(table.name for table in statement.find_all(exp.Table)
                                if table.name and table.name.lower() not in ctes))
    columns = list(dict.fromkeys(column.name for column in statement.find_all(exp.Column)
                                 if column.name and column.name != "*"))
    return tables, columns


class BlockSteps:
    """Facts of one block's generation, owned by its StageProgress (event-loop thread only)."""

    def __init__(self):
        self.started = time.monotonic()
        self.seq = 0
        self.entries: list[dict] = []
        self.rules = 0
        self.knowledge_reads = 0
        self.tables: list[str] = []
        self.fields: list[str] = []
        self.sql_count = 0
        self.sql_timeouts = 0
        self.sql_failed = 0
        self.python_count = 0
        self.last_sql: dict | None = None
        self.validations = 0
        self.rejections = 0
        self.tool: str | None = None
        self.writing: str | None = None
        self.writing_insight = False
        self.round: int | None = None
        self.round_label: str | None = None
        self.schema_noted = False

    # -- trail -------------------------------------------------------------
    def add(self, kind: str, **facts) -> dict:
        self.seq += 1
        entry = {"seq": self.seq, "kind": kind, "at": _now(),
                 "t": round(time.monotonic() - self.started, 1),
                 **{key: value for key, value in facts.items() if value is not None}}
        if self.round is not None and "round" not in entry:
            entry["round"] = self.round
        self.entries.append(entry)
        del self.entries[:-TRAIL_KEPT]
        return entry

    # -- model stream ------------------------------------------------------
    def stream_tool(self, name: str | None, insight: bool = False) -> bool:
        """Record the tool whose call the model is currently writing. True when it changed."""
        changed = (name, insight) != (self.writing, self.writing_insight)
        self.writing, self.writing_insight = name, insight
        return changed

    # -- tools -------------------------------------------------------------
    def tool_started(self, name: str) -> None:
        self.tool = name
        self.writing, self.writing_insight = None, False

    def tool_finished(self, name: str, arguments: dict, outcome, frame=None, result=None, timed_out=False) -> list[dict]:
        """Turn one finished tool call into trail entries (possibly none)."""
        self.tool = None
        added: list[dict] = []
        ok = bool(getattr(outcome, "ok", False))
        if name == "get_rules":
            rows = getattr(outcome, "result", None)
            count = sum(1 for row in rows if isinstance(row, dict) and not row.get("error")) if isinstance(rows, list) else 0
            self.knowledge_reads += 1
            if ok:
                self.rules += count
                added.append(self.add("knowledge", rules=count, reads=self.knowledge_reads))
        elif name in KNOWLEDGE_TOOLS:
            self.knowledge_reads += 1
            if ok:
                added.append(self.add("knowledge_read", tool=name, reads=self.knowledge_reads))
        elif name in SCHEMA_TOOLS:
            self.knowledge_reads += 1
            table = arguments.get("table_name") or arguments.get("table") if isinstance(arguments, dict) else None
            if isinstance(table, str) and table:
                self._tables([table.rsplit(".", 1)[-1]])
            if ok:
                added.append(self.add("schema_read", tool=name, table=table if isinstance(table, str) else None,
                                      tables=len(self.tables) or None))
        elif name in SQL_TOOLS:
            sql = arguments.get("sql") if isinstance(arguments, dict) else None
            if isinstance(sql, str):
                tables, columns = sql_names(sql)
                self._tables(tables)
                for column in columns:
                    if column not in self.fields and len(self.fields) < 200:
                        self.fields.append(column)
                if not self.schema_noted and (tables or columns):
                    self.schema_noted = True
                    added.append(self.add("schema", tables=self.tables[:4], table_count=len(self.tables),
                                          field_count=len(self.fields)))
            self.sql_count += 1
            if ok and frame is not None:
                summary = str(getattr(outcome, "summary", "") or "")
                self.last_sql = {"index": self.sql_count, "rows": int(frame.row_count),
                                 "seconds": round(max(0, int(frame.elapsed_ms or 0)) / 1000, 2),
                                 **({"reused": True} if "复用" in summary else {}),
                                 **({"final": True} if name == "submit_final_sql" else {})}
                added.append(self.add("sql", **self.last_sql))
            elif timed_out:
                self.sql_timeouts += 1
                self.last_sql = {"index": self.sql_count, "timed_out": True}
                added.append(self.add("sql_timeout", index=self.sql_count))
            else:
                self.sql_failed += 1
                self.last_sql = {"index": self.sql_count, "failed": True}
                added.append(self.add("sql_retry", index=self.sql_count))
        elif name == "run_python":
            self.python_count += 1
            if ok and frame is not None:
                added.append(self.add("python", rows=int(frame.row_count)))
            else:
                added.append(self.add("python_retry"))
        elif name == "finish":
            self.validations += 1
            extra = getattr(outcome, "extra", {}) or {}
            if extra.get("dashboard_caption_advice") and result is not None:
                # The structure passed; the engine only advises the model once about numbers in its reading.
                added.append(self.add("validate_passed", attempt=self.validations))
                added.append(self.chart(result))
                added.append(self.add("insight_review", attempt=self.validations))
            elif ok and result is not None:
                added.append(self.add("validate_passed", attempt=self.validations))
                added.append(self.chart(result))
                if result.insight:
                    added.append(self.add("insight", chars=len(result.insight)))
            elif not ok:
                if extra.get("dashboard_density_review"):
                    added.append(self.add("validate_review", attempt=self.validations))
                else:
                    self.rejections += 1
                    code = getattr(outcome, "error", None)
                    added.append(self.add("validate_rejected", attempt=self.validations,
                                          reason=REJECTION_REASONS.get(code, "结果需要修正")))
        elif ok:
            added.append(self.add("tool", tool=name))
        if not ok and name not in SQL_TOOLS and name not in {"run_python", "finish"}:
            # A failed read/search is still an attempt inside the same block.
            # Publish ordinary recovery progress; the tool event retains its
            # technical detail and only the block's terminal state is an error.
            added.append(self.add("tool_retry", tool=name))
        return added

    def _tables(self, names) -> None:
        for name in names:
            if name and name not in self.tables and len(self.tables) < 24:
                self.tables.append(name)

    def start_round(self, number: int, label: str | None = None) -> dict:
        self.round, self.round_label = int(number), label
        return self.add("round", round=int(number), label=label)

    def chart(self, result) -> dict:
        """Chart binding of an accepted result; a chart the page cannot draw is shown as a table."""
        fields = len(referenced_fields(result.encoding)) if getattr(result, "encoding", None) is not None else None
        facts = {"chart": str(result.type), "fields": fields,
                 "rows": len(result.data.rows) if getattr(result, "data", None) is not None else None}
        if getattr(result, "display_as_table", False):
            facts["as_table"] = True
        return self.add("chart", **facts)

    def begin_round(self, number, label=None) -> None:
        """Round of the engine's automatic re-run (1 = first run); a later round opens with its label."""
        number = int(number)
        if number > 1:
            self.start_round(number, label)
        else:
            self.round = number

    def note(self, label: str, **facts) -> dict:
        """A step described by other engine code; clients show ``label`` as given."""
        return self.add("note", label=str(label), **facts)

    # -- summary -----------------------------------------------------------
    def phase(self, step: str | None) -> str:
        if step in {"model", "generating"}:
            name = self.writing
            if name in SQL_TOOLS or name == "explain_sql":
                return "sql_write"
            if name == "finish":
                return "insight" if self.writing_insight else "chart"
            if name in KNOWLEDGE_TOOLS:
                return "knowledge"
            if name in SCHEMA_TOOLS:
                return "schema"
            if name == "run_python":
                return "python"
            return "thinking"
        if step == "tool":
            name = self.tool
            if name == "finish":
                return "validate"
            if name in SCHEMA_TOOLS:
                return "schema"
            return "knowledge" if name in KNOWLEDGE_TOOLS or name is None else "tool"
        return {"sql": "sql_run", "python": "python", "retrieval": "knowledge", "finishing": "saving",
                "preparing": "preparing", "queued": "queued"}.get(step or "", step or "preparing")

    def summary(self, step: str | None, trail: bool) -> dict:
        detail = {"phase": self.phase(step)}
        for key, value in (("rules", self.rules), ("knowledge_reads", self.knowledge_reads),
                           ("table_count", len(self.tables)), ("field_count", len(self.fields)),
                           ("sql_count", self.sql_count), ("sql_timeouts", self.sql_timeouts),
                           ("sql_failed", self.sql_failed), ("python_count", self.python_count),
                           ("validations", self.validations), ("rejections", self.rejections),
                           ("round", self.round)):
            if value:
                detail[key] = value
        if self.tables:
            detail["tables"] = self.tables[:4]
        if self.last_sql:
            detail["last_sql"] = dict(self.last_sql)
        if self.round_label:
            detail["round_label"] = self.round_label
        if self.writing:
            detail["writing"] = self.writing
        if self.tool and step == "tool":
            detail["active_tool"] = self.tool
        if trail and self.entries:
            detail["trail"] = [dict(entry) for entry in self.entries[-TRAIL_SENT:]]
        return detail
