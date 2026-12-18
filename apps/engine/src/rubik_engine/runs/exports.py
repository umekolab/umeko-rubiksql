"""Background CSV exports. Only atomically completed files are downloadable.

An exactly matching complete original row store is reused when available.
Otherwise SQL is rerun; metadata identifies the actual path and completeness.
"""

from __future__ import annotations

import asyncio
import csv
import errno
import json
import logging
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from contextlib import closing, nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from ..errors import Conflict, Gone, NotFound
from ..hb.database.elasticsearch.client import es_progress
from ..hb.database.elasticsearch.errors import EsError
from ..sources.kinds import get as get_kind
from ..storage.db import Database, now_iso
from .completeness import result_completeness
from .tool_results import ToolResultPages

log = logging.getLogger(__name__)

# Initial attempt plus two bounded retries; waits remain explicitly cancellable.
_RETRY_DELAYS = (0.1, 0.5)


def _error_chain(exc: BaseException) -> Iterator[BaseException]:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = getattr(exc, "orig", None) or exc.__cause__ or exc.__context__


def _transient_failure(exc: BaseException) -> bool:
    """Retry transport/resource contention, never SQL/permission/completeness errors."""
    for exc in _error_chain(exc):
        if isinstance(exc, _ExportQueryTimedOut):
            return False
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return True
        if isinstance(exc, OSError):
            return exc.errno in {None, errno.EAGAIN, errno.EBUSY, errno.EINTR, errno.ETIMEDOUT,
                                 errno.ECONNRESET, errno.ECONNABORTED, errno.ECONNREFUSED, errno.EPIPE}
        if isinstance(exc, sqlite3.OperationalError) and getattr(exc, "sqlite_errorcode", None) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            return True
        if getattr(exc, "connection_invalidated", False):
            return True
    return False


class _ExportCancelled(Exception):
    pass


class _ExportQueryTimedOut(Exception):
    """Repeating an executed statement must not restart its spent SQL budget."""


class ExportService:
    def __init__(self, db: Database, directory: Path) -> None:
        self.db, self.directory = db, directory
        self._lock = threading.RLock()
        self._jobs: dict[str, tuple[threading.Thread, threading.Event, object]] = {}
        self._recovery_messages: dict[str, str] = {}
        self._closing = False
        self._session_snapshots = None

    @property
    def session_snapshots(self):
        with self._lock:
            if self._session_snapshots is None:
                from .session_snapshots import SessionSnapshotStore
                self._session_snapshots = SessionSnapshotStore(self.directory / "session-inputs")
            return self._session_snapshots

    @staticmethod
    def _identity(run_id, frame_id, source, sql, owner):
        return {"run_id": run_id, "frame_id": frame_id, "sql": sql, "source_id": source.id,
                "user": owner, "knowledge_version": getattr(source.meta, "version", None),
                "permission_scope": sorted(source.allowed_tables)}

    def start(self, run_id: str, frame_id: str, source, sql: str, *, sqlite_session_path: str | None = None,
              owner: str = "") -> dict:
        """Queue without waiting for the database or disk; own an independent handle."""
        export_id = "export_" + uuid4().hex
        now = now_iso()
        expires = (datetime.now(UTC) + timedelta(days=7)).isoformat()
        # No credentials or source URLs are persisted in export metadata.
        with self._lock:
            identity = self._identity(run_id, frame_id, source, sql, owner)
            request = {**identity, "sqlite_session_path": sqlite_session_path}
            meta = {"reexecuted": False, "reused": False,
                    "completeness": result_completeness(saved=0, read=0, exhausted=False, source_meta={},
                        identity=identity, saving=not self._closing, error="cancelled" if self._closing else "")}
            # The queue row and its original inputs must survive together.
            self.db.execute("INSERT INTO result_exports(export_id,run_id,frame_id,source_id,status,created_at,updated_at,expires_at,result_meta_json,request_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (export_id, run_id, frame_id, source.id, "cancelled" if self._closing else "queued",
                             now, now, expires, json.dumps(meta), json.dumps(request)))
            if not self._closing:
                self._launch(export_id, source, sql, sqlite_session_path, run_id, frame_id, owner)
        return self.get(run_id, export_id)

    def _launch(self, export_id, source, sql, sqlite_session_path, run_id, frame_id, owner):
        cloned = replace(source, _handle=None, _query_lease=None,
                         _open_cancelled=threading.Event(), _open_lock=threading.Lock())
        cancelled = threading.Event()
        for attempt in range(len(_RETRY_DELAYS) + 1):
            thread = threading.Thread(target=self._execute,
                args=(export_id, cloned, sql, cancelled, sqlite_session_path, run_id, frame_id, owner),
                name="csv-" + export_id, daemon=True)
            self._jobs[export_id] = (thread, cancelled, cloned)
            try:
                thread.start()
                return
            except (RuntimeError, OSError):
                self._jobs.pop(export_id, None)
                if attempt < len(_RETRY_DELAYS):
                    cancelled.wait(_RETRY_DELAYS[attempt])
        self.db.execute("UPDATE result_exports SET status='failed',error='完整导出无法启动，自动重试已用尽',updated_at=? WHERE export_id=?",
                        (now_iso(), export_id))

    def _request_record(self, row):
        request = json.loads(row["request_json"] or "null")
        if request is None:
            # Older jobs already persisted the complete request identity. The
            # retained frame is the authority for their materialized session.
            record = json.loads(row["result_meta_json"] or "{}").get("completeness") or {}
            keys = ("run_id", "frame_id", "source_id", "sql", "user", "knowledge_version", "permission_scope")
            if not all(key in record for key in keys):
                raise ValueError("original export identity unavailable")
            request = {key: record[key] for key in keys}
            frame = self.db.one("SELECT result_meta_json FROM frames WHERE run_id=? AND frame_id=?", (row["run_id"], row["frame_id"]))
            if frame is None:
                raise ValueError("original frame unavailable")
            request["sqlite_session_path"] = json.loads(frame["result_meta_json"] or "{}").get("session_snapshot_path")
        if (request.get("run_id") != row["run_id"] or request.get("frame_id") != row["frame_id"]
                or request.get("source_id") != row["source_id"] or not isinstance(request.get("permission_scope"), list)):
            raise ValueError("original export identity mismatch")
        return request

    def resume(self, run_id, export_id, frame_id, source, sql, *, sqlite_session_path=None, owner=""):
        """Restart only after the ordinary frame authorization path has passed."""
        with self._lock:
            row = self.db.one("SELECT * FROM result_exports WHERE run_id=? AND export_id=?", (run_id, export_id))
            if row is None or row["status"] not in {"queued", "running"} or self._closing:
                raise Conflict("导出不能恢复", code="export_not_recoverable")
            request = self._request_record(row)
            expected = {**self._identity(run_id, frame_id, source, sql, owner), "sqlite_session_path": sqlite_session_path}
            if request != expected:
                raise Conflict("原导出输入或权限已变化，不能自动恢复", code="export_identity_changed")
            if export_id in self._jobs:
                return self.get(run_id, export_id)
            self._discard_files(export_id)
            self.db.execute("UPDATE result_exports SET status='queued',rows_written=0,row_count=NULL,error=NULL,request_json=?,updated_at=? WHERE export_id=?",
                            (json.dumps(request), now_iso(), export_id))
            self._launch(export_id, source, sql, sqlite_session_path, run_id, frame_id, owner)
            return self.get(run_id, export_id)

    def request(self, run_id: str, frame_id: str, source, sql: str, *, sqlite_session_path: str | None = None,
                owner: str = "") -> dict:
        """Deduplicate an explicit request while allowing terminal failures to retry."""
        with self._lock:
            previous = self.for_frame(run_id, frame_id)
            record = previous.get("completeness") if previous else None
            identity = self._identity(run_id, frame_id, source, sql, owner)
            matches = (record and all(record.get(key) == value for key, value in identity.items() if key != "frame_id")
                       and frame_id in record.get("frame_ids", [record.get("frame_id")]))
            if (matches and previous["status"] in {"queued", "running", "success"}
                    and (previous["status"] != "success" or record.get("complete"))):
                return previous
            return self.start(run_id, frame_id, source, sql, sqlite_session_path=sqlite_session_path, owner=owner)

    def save_python(self, run_id: str, frame_id: str, output: dict) -> dict:
        """Publish complete Python output; retain partial lineage without a full CSV."""
        export_id = "export_" + uuid4().hex
        now = now_iso()
        expires = (datetime.now(UTC) + timedelta(days=7)).isoformat()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db.execute("INSERT INTO result_exports(export_id,run_id,frame_id,source_id,status,created_at,updated_at,expires_at) VALUES (?,?,?,?,?,?,?,?)",
                        (export_id, run_id, frame_id, "__python__", "running", now, now, expires))
        supplied_record = output.get("completeness")
        if supplied_record and not supplied_record.get("complete"):
            # The computation succeeded on its explicitly partial inputs. Keep its
            # result record visible without turning it into a complete-download claim
            # or raising an execution error back into the Python tool.
            self.db.execute("UPDATE result_exports SET status='incomplete',row_count=NULL,result_meta_json=?,updated_at=? WHERE export_id=?",
                            (json.dumps({"completeness": supplied_record, "notice": output.get("notice", ""),
                                         "reexecuted": False, "reused": True}), now_iso(), export_id))
            return self.get(run_id, export_id)
        count = 0
        try:
            with Path(output["path"]).open(encoding="utf-8") as source, self._path(export_id, True).open("w", encoding="utf-8-sig", newline="") as target:
                writer = csv.writer(target)
                writer.writerow(output["columns"])
                for line in source:
                    writer.writerow(json.loads(line))
                    count += 1
            if count != output["row_count"]:
                raise ValueError("Python output row count is incomplete")
            self._path(export_id, True).replace(self._path(export_id))
            record = supplied_record or result_completeness(saved=count, read=count, exhausted=True, source_meta={},
                identity={"run_id": run_id, "frame_id": frame_id, "sql": "", "source_id": "__python__",
                          "user": "", "knowledge_version": None, "permission_scope": []})
            self.db.execute("UPDATE result_exports SET status='success',rows_written=?,row_count=?,result_meta_json=?,updated_at=? WHERE export_id=?",
                            (count, count, json.dumps({"completeness": record, "notice": output.get("notice", ""),
                                                      "reexecuted": False, "reused": True}), now_iso(), export_id))
        except BaseException:
            self._discard_files(export_id)
            self.db.execute("UPDATE result_exports SET status='failed',rows_written=?,row_count=NULL,error='Python 完整结果导出失败',updated_at=? WHERE export_id=?",
                            (count, now_iso(), export_id))
            raise
        return self.get(run_id, export_id)

    def _path(self, export_id: str, partial: bool = False) -> Path:
        return self.directory / (export_id + (".part" if partial else ".csv"))

    def _discard_files(self, export_id: str) -> None:
        for partial in (True, False):
            try:
                self._path(export_id, partial).unlink(missing_ok=True)
            except OSError:
                log.warning("Cannot remove export file %s", export_id)

    def _saved_store(self, run_id, frame_id, source, sql, owner, cancelled, budget):
        """Resolve only the persisted frame's authorized original row store."""
        try:
            frame = self.db.one("SELECT source_id,sql,result_meta_json FROM frames WHERE run_id=? AND frame_id=?", (run_id, frame_id))
            if not frame or frame["source_id"] != source.id:
                return None
            source_meta = json.loads(frame["result_meta_json"] or "{}")
            if (sql == (source_meta.get("export_sql") or frame["sql"])
                    and source_meta.get("possibly_truncated") and source_meta.get("truncation_kind") == "shards"):
                prior = source_meta.get("completeness") or {}
                record = result_completeness(saved=prior.get("saved_row_count", 0), read=prior.get("read_row_count", 0),
                                             exhausted=False, source_meta=source_meta,
                                             identity=self._identity(run_id, frame_id, source, sql, owner))
                return None, [], record, source_meta
            if frame["sql"] != sql:
                return None
            result_id = source_meta.get("result_id")
            if not isinstance(result_id, str) or not re.fullmatch(r"[0-9a-f]{32}", result_id):
                return None
            directory = self.directory.parent / "tool-results"
            snapshot = json.loads((directory / (result_id + ".json")).read_text(encoding="utf-8"))
            scope = snapshot.get("scope") or {}
            expected_source = {"id": source.id, "version": getattr(source.meta, "version", None),
                               "tables": sorted(source.allowed_tables)}
            if (scope.get("owner") != owner or scope.get("run_id") != run_id
                    or snapshot.get("frame_id") != frame_id or expected_source not in scope.get("sources", [])):
                return None
            store = snapshot.get("row_store") or {}
            filename = store.get("file", "")
            if not re.fullmatch(r"[0-9a-f]{32}\.rows\.sqlite", filename):
                return None
            path = directory / filename
            expected = {"run_id": run_id, "source_id": source.id,
                        "user": owner, "permission_scope": expected_source["tables"],
                        "knowledge_version": expected_source["version"]}
            deadline = time.monotonic() + budget
            while True:
                if cancelled.is_set():
                    raise _ExportCancelled()
                state = ToolResultPages._sql_state(path, store.get("count", 0))
                record = state["completeness"]
                if (not record or str(record.get("sql", "")).strip() != sql.strip()
                        or any(record.get(key) != value for key, value in expected.items())):
                    return None
                if frame_id not in record.get("frame_ids", [record.get("frame_id")]):
                    return None
                if record["status"] != "saving":
                    if not record["complete"]:
                        if (record.get("source_bounds") or {}).get("truncation_kind") == "shards":
                            return None, [], record, state["source_meta"]
                        return None
                    return path, snapshot["payload"]["metadata"]["columns"], record, state["source_meta"]
                if time.monotonic() >= deadline:
                    return None
                cancelled.wait(0.05)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            return None

    def _record_recovery(self, export_id: str, event: dict) -> None:
        if event.get("event") in {"request_retry", "request_recovered"} and isinstance(event.get("message"), str):
            with self._lock:
                self._recovery_messages[export_id] = event["message"]

    def _execute(self, export_id: str, source, sql: str, cancelled: threading.Event, sqlite_session_path: str | None = None,
                 run_id: str = "", frame_id: str = "", owner: str = "") -> None:
        try:
            for attempt in range(len(_RETRY_DELAYS) + 1):
                try:
                    progress = (es_progress(lambda event: self._record_recovery(export_id, event), phase="export")
                                if source.kind == "elasticsearch" else nullcontext())
                    with progress:
                        self._execute_attempt(export_id, source, sql, cancelled, sqlite_session_path, run_id, frame_id, owner)
                    return
                except BaseException as exc:
                    self._discard_files(export_id)
                    if (cancelled.is_set() or isinstance(exc, _ExportCancelled)
                            or attempt == len(_RETRY_DELAYS) or not _transient_failure(exc)):
                        raise
                    with self._lock:
                        if cancelled.is_set():
                            raise _ExportCancelled()
                        self.db.execute("UPDATE result_exports SET status='queued',rows_written=0,row_count=NULL,error=NULL,updated_at=? WHERE export_id=? AND status IN ('queued','running')",
                                        (now_iso(), export_id))
                    if cancelled.wait(_RETRY_DELAYS[attempt]):
                        raise _ExportCancelled()
        except BaseException as exc:
            status = "cancelled" if cancelled.is_set() or isinstance(exc, _ExportCancelled) else "failed"
            if self._closing:
                # Shutdown interrupts IO, whereas cancel() is a user decision.
                # Its terminal cancelled row is excluded by the UPDATE below.
                status = "queued"
            error = ("服务重启后自动恢复导出" if status == "queued" else
                     "导出已取消" if status == "cancelled" else "完整导出未完成，可重新发起导出")
            if status == "failed" and source.kind == "elasticsearch":
                diagnostic = next((cause.diagnostic for cause in _error_chain(exc)
                                   if isinstance(cause, EsError) and cause.diagnostic), None)
                if diagnostic:
                    progress = self.db.one("SELECT rows_written FROM result_exports WHERE export_id=?", (export_id,))
                    rows = progress["rows_written"] if progress else 0
                    error = (f"完整导出未完成，已读取 {rows} 行。" if rows else "完整导出未完成。") + diagnostic
            self.db.execute("UPDATE result_exports SET status=?,row_count=NULL,error=?,updated_at=? WHERE export_id=? AND status IN ('queued','running')",
                            (status, error, now_iso(), export_id))
            self._discard_files(export_id)
        finally:
            with self._lock:
                self._jobs.pop(export_id, None)
                self._recovery_messages.pop(export_id, None)

    def _execute_attempt(self, export_id, source, sql, cancelled, sqlite_session_path, run_id, frame_id, owner):
        rows_written = 0
        try:
            budget = float(source.spec.connection.get("query_timeout_s") or source.sql_timeout_s)
            if cancelled.is_set():
                raise _ExportCancelled()
            self.db.execute("UPDATE result_exports SET status='running',updated_at=? WHERE export_id=? AND status='queued'", (now_iso(), export_id))
            saved = self._saved_store(run_id, frame_id, source, sql, owner, cancelled, budget)
            self.directory.mkdir(parents=True, exist_ok=True)
            if saved:
                path, columns, record, source_meta = saved
                if path is None:
                    notice = record["source_bounds"].get("source_result_notice")
                    self.db.execute(
                        "UPDATE result_exports SET status='incomplete',error=?,result_meta_json=?,updated_at=? WHERE export_id=? AND status='running'",
                        (notice or "本次 SQL 查询可能缺少分片，不能生成完整 CSV。请重新提问。", json.dumps({
                            "completeness": record, "reexecuted": False, "reused": False,
                        }), now_iso(), export_id),
                    )
                    return
                self.db.execute("UPDATE result_exports SET result_meta_json=? WHERE export_id=?",
                                (json.dumps({"reexecuted": False, "reused": True, "completeness": record}), export_id))
                with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db, self._path(export_id, True).open("w", encoding="utf-8-sig", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(columns)
                    for body, in db.execute("SELECT body FROM result_rows ORDER BY id"):
                        if cancelled.is_set():
                            raise _ExportCancelled()
                        row = json.loads(body)
                        writer.writerow([row.get(column) for column in columns])
                        rows_written += 1
                source_meta = {**source_meta, "completeness": record, "reused": True, "reexecuted": False,
                               "row_count_exact": record["complete"], "row_count_lower_bound": rows_written}
            elif sql.strip():
                rows_written, source_meta = self._rerun(export_id, source, sql, cancelled, sqlite_session_path,
                                                       budget, run_id, frame_id, owner)
            else:
                raise ValueError("完整日期计数记录已不可用")
            self.db.execute("UPDATE result_exports SET result_meta_json=? WHERE export_id=?",
                            (json.dumps(source_meta), export_id))
            if not source_meta["completeness"]["complete"]:
                raise ValueError("CSV requires a complete result")
            # Close/flush must succeed before publication. Cancellation and publication
            # share the lock, so a cancelled job can never become successful later.
            with self._lock:
                if cancelled.is_set():
                    raise _ExportCancelled()
                self._path(export_id, True).replace(self._path(export_id))
                self.db.execute("UPDATE result_exports SET status='success',rows_written=?,row_count=?,result_meta_json=?,updated_at=? WHERE export_id=? AND status='running'",
                                (rows_written, rows_written, json.dumps(source_meta), now_iso(), export_id))
        except BaseException:
            progress = self.db.one("SELECT rows_written FROM result_exports WHERE export_id=?", (export_id,))
            rows_written = max(rows_written, progress["rows_written"] if progress else 0)
            self.db.execute("UPDATE result_exports SET rows_written=? WHERE export_id=?", (rows_written, export_id))
            raise

    def _rerun(self, export_id, source, sql, cancelled, sqlite_session_path, budget, run_id, frame_id, owner):
        from .result_save_concurrency import background_save_slot

        # Reused stores never enter this context. Reruns share admission and
        # adaptive health feedback with background drains, before opening a
        # physical source connection or executing a statement.
        with background_save_slot(source, (owner, tuple(sorted(source.allowed_tables))), cancelled):
            return self._rerun_admitted(export_id, source, sql, cancelled, sqlite_session_path,
                                        budget, run_id, frame_id, owner)

    def _rerun_admitted(self, export_id, source, sql, cancelled, sqlite_session_path, budget, run_id, frame_id, owner):
        from rubiksql_hb.tools.sql import stream_sql_rows
        from ..hb.main_runtime import ExternalRelationScope, _relation_refs
        rows_written = read_count = 0
        source_meta = {}
        reexecuted = False
        last_progress = time.monotonic()
        lease = None
        try:
            kd = get_kind(source.kind)
            if not kd.remote:
                target = "sqlite:///" + Path(source.spec.connection["path"]).resolve().as_posix()
                external_scope = None
            else:
                source._handle, lease = source.open_query_handle(timeout_s=budget, cancelled=cancelled)
                target = source._handle.facade
                external_scope = ExternalRelationScope(provider=kd.sql.scope_provider, relations=_relation_refs(source),
                    catalog=source.spec.connection.get("catalog") if kd.caps.schema_levels == 2 else None)
            self.directory.mkdir(parents=True, exist_ok=True)
            self.db.execute("UPDATE result_exports SET result_meta_json=? WHERE export_id=?",
                            (json.dumps({"reexecuted": True, "reused": False,
                                "completeness": result_completeness(saved=0, read=0, exhausted=False, source_meta={},
                                    identity=self._identity(run_id, frame_id, source, sql, owner), saving=True)}), export_id))
            reexecuted = True
            with stream_sql_rows(target, sql, external_scope=external_scope,
                                 timeout_sec=budget, cancelled=cancelled.is_set,
                                 sqlite_session_path=sqlite_session_path) as result:
                source_meta = dict(getattr(result, "source_result_meta", None) or {})
                with self._path(export_id, True).open("w", encoding="utf-8-sig", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(result.columns)
                    for row in result.rows:
                        if cancelled.is_set():
                            raise _ExportCancelled()
                        read_count += 1
                        writer.writerow(row)
                        rows_written += 1
                        if time.monotonic() - last_progress >= 0.5:
                            self.db.execute("UPDATE result_exports SET rows_written=?,updated_at=? WHERE export_id=? AND status='running'", (rows_written, now_iso(), export_id))
                            last_progress = time.monotonic()
                source_meta.update(getattr(result, "source_result_meta", None) or {})
            record = result_completeness(saved=rows_written, read=read_count, exhausted=True, source_meta=source_meta,
                identity={"run_id": run_id, "frame_id": frame_id, "sql": sql, "source_id": source.id,
                          "user": owner, "knowledge_version": getattr(source.meta, "version", None),
                          "permission_scope": sorted(source.allowed_tables)})
            return rows_written, {**source_meta, "completeness": record, "reused": False, "reexecuted": True,
                                  "row_count_exact": record.get("total_row_count") is not None, "row_count_lower_bound": rows_written}
        except BaseException as exc:
            record = result_completeness(saved=rows_written, read=read_count, exhausted=False, source_meta=source_meta,
                identity=self._identity(run_id, frame_id, source, sql, owner), error="SQL_RESULT_SAVE_FAILED")
            self.db.execute("UPDATE result_exports SET rows_written=?,result_meta_json=? WHERE export_id=?",
                            (rows_written, json.dumps({**source_meta, "completeness": record,
                                                      "reexecuted": reexecuted, "reused": False}), export_id))
            if reexecuted and isinstance(exc, TimeoutError):
                raise _ExportQueryTimedOut() from exc
            raise
        finally:
            if lease is not None:
                lease.release()
            elif source._handle is not None:
                source._handle.dispose()
            source._handle = None

    def get(self, run_id: str, export_id: str) -> dict:
        row = self.db.one("SELECT * FROM result_exports WHERE run_id=? AND export_id=?", (run_id, export_id))
        if row is None:
            raise NotFound("导出不存在")
        result = dict(row)
        result.pop("request_json", None)
        if result["expires_at"] < datetime.now(UTC).isoformat():
            result["status"] = "expired"
        result.update(json.loads(result.pop("result_meta_json") or "{}"))
        if result["status"] in {"queued", "running"}:
            with self._lock:
                recovery_message = self._recovery_messages.get(export_id)
            if recovery_message:
                result["recovery_message"] = recovery_message
        record = result.get("completeness")
        if record:
            result["row_count_exact"] = record.get("total_row_count") is not None
            if result["status"] == "failed" and record.get("reason") == "source_limited":
                result["status"] = "incomplete"
                result["error"] = (f"数据源此次返回了 {result['rows_written']} 行，结果尚未确认完整。"
                                   "请在当前问答中缩小查询范围，或让模型分段读取。")
        elif result.get("possibly_truncated"):
            result["row_count_exact"] = False
            result["row_count_lower_bound"] = result["rows_written"]
        python_output = result.pop("source_id") == "__python__"
        complete = bool((result.get("completeness") or {}).get("complete"))
        result["download_url"] = f"/v1/runs/{run_id}/exports/{export_id}/download" if result["status"] == "success" and complete else None
        result.setdefault("reexecuted", not python_output)
        result.setdefault("reused", python_output)
        return result

    def for_frame(self, run_id: str, frame_id: str) -> dict | None:
        row = self.db.one("SELECT export_id FROM result_exports WHERE run_id=? AND frame_id=? ORDER BY created_at DESC LIMIT 1", (run_id, frame_id))
        return self.get(run_id, row["export_id"]) if row else None

    def download(self, run_id: str, export_id: str) -> Path:
        job = self.get(run_id, export_id)
        if job["status"] == "expired":
            raise Gone("完整导出已过期，请重新提交查询")
        if job["status"] != "success":
            raise Conflict("完整导出尚未成功，不能下载", code="export_not_ready")
        if not (job.get("completeness") or {}).get("complete"):
            raise Gone("完整导出结果不可用，请重新提交导出", code="export_completeness_unknown")
        path = self._path(export_id)
        if not path.is_file():
            self.db.execute("UPDATE result_exports SET status='expired',updated_at=? WHERE export_id=?", (now_iso(), export_id))
            raise Gone("完整导出文件已过期，请重新提交查询")
        return path

    def cancel(self, run_id: str, export_id: str) -> dict:
        self.get(run_id, export_id)
        with self._lock:
            active = self._jobs.get(export_id)
            if active:
                active[1].set()
                source = active[2]
                source.cancel_sql()
            self.db.execute("UPDATE result_exports SET status='cancelled',row_count=NULL,error='导出已取消',updated_at=? WHERE run_id=? AND export_id=? AND status IN ('queued','running')", (now_iso(), run_id, export_id))
        return self.get(run_id, export_id)

    def cancel_run(self, run_id: str) -> None:
        """Explicit answer cancellation also stops its outstanding export IO."""
        for row in self.db.query("SELECT export_id FROM result_exports WHERE run_id=? AND status IN ('queued','running')", (run_id,)):
            self.cancel(run_id, row["export_id"])

    async def cancel_source(self, source_id: str, *, timeout: float = 15.0) -> dict[str, int]:
        """Cancel this source's exports and wait for worker threads to exit."""
        with self._lock:
            ids = [export_id for export_id, (_, _, source) in self._jobs.items() if source.id == source_id]
            threads = [self._jobs[export_id][0] for export_id in ids if export_id in self._jobs]
        rows = self.db.query("SELECT run_id, export_id FROM result_exports WHERE source_id=? AND status IN ('queued','running')", (source_id,))
        for row in rows:
            self.cancel(row["run_id"], row["export_id"])
        deadline = asyncio.get_running_loop().time() + max(0.0, float(timeout))
        for thread in threads:
            remaining = max(0.0, deadline - asyncio.get_running_loop().time())
            if remaining <= 0:
                raise TimeoutError("export cancellation timed out")
            await asyncio.to_thread(thread.join, remaining)
            if thread.is_alive():
                raise TimeoutError("export cancellation timed out")
        return {"cancelled": len(rows)}

    def cleanup(self) -> int:
        if (self.directory / "session-inputs").exists():
            self.session_snapshots.cleanup()
        with self._lock:
            rows = self.db.query("SELECT export_id FROM result_exports WHERE expires_at < ?", (datetime.now(UTC).isoformat(),))
            for row in rows:
                export_id = row["export_id"]
                active = self._jobs.get(export_id)
                if active:
                    active[1].set()
                    active[2].cancel_sql()
                self.db.execute("UPDATE result_exports SET status='expired',row_count=NULL,updated_at=? WHERE export_id=?", (now_iso(), export_id))
                self._discard_files(export_id)
                if active is None:
                    self.db.execute("DELETE FROM result_exports WHERE export_id=?", (export_id,))
            return len(rows)

    def recover_on_start(self, recover=None) -> None:
        """Resolve credentials/scopes afresh through the saved frame's normal guard."""
        for row in self.db.query("SELECT * FROM result_exports WHERE status IN ('queued','running')"):
            with self._lock:
                if row["export_id"] in self._jobs:
                    continue
            try:
                if row["expires_at"] < datetime.now(UTC).isoformat():
                    self.db.execute("UPDATE result_exports SET status='expired',row_count=NULL,updated_at=? WHERE export_id=?", (now_iso(), row["export_id"]))
                    self._discard_files(row["export_id"])
                    continue
                request = self._request_record(row)
                if recover is None:
                    raise ValueError("export recovery resolver unavailable")
                recover({**dict(row), "table_policy": {row["source_id"]: {
                    "mode": "listed", "allow": request["permission_scope"], "deny": []}}})
            except Exception:
                self.db.execute("UPDATE result_exports SET status='failed',row_count=NULL,error='原导出输入或权限不可恢复，请重新发起导出',updated_at=? WHERE export_id=? AND status IN ('queued','running')",
                                (now_iso(), row["export_id"]))
                self._discard_files(row["export_id"])

    async def stop(self) -> None:
        with self._lock:
            self._closing = True
            jobs = list(self._jobs.values())
            for _, cancelled, source in jobs:
                cancelled.set()
                source.cancel_sql()
        for thread, _, _ in jobs:
            await asyncio.to_thread(thread.join)

    def active_source_ids(self) -> set[str]:
        with self._lock:
            active = {source.id for _, _, source in self._jobs.values()}
        active.update(row["source_id"] for row in self.db.query(
            "SELECT DISTINCT source_id FROM result_exports WHERE status IN ('queued','running')"))
        return active
