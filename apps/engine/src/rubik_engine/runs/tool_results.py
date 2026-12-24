"""Bound final model text using the existing knowledge record/field pager.

Snapshots retain both raw fields and the original renderer output. Reading a page
never re-executes a tool. Production snapshots survive clarification restarts;
only IDs exposed in this conversation and the same owner/source scope can load.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from collections.abc import Sequence
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any
from uuid import uuid4

from rubiksql_hb.json_values import exact_json_values

from ..hb.result_paging import MAX_RESPONSE_BYTES, _field_page, _json, _page
from ..hb.tool_timing import timing_stage
from .completeness import completeness_notice, inherit_input_completeness, result_completeness, result_flags

PAGE_PREFIX = "Tool result page: "


class _SQLResult(dict):
    """A bounded UI result carrying a private reference to its complete cursor."""
    pass


class ResultSaveUnavailable(LookupError):
    def __init__(self, message: str, *, pending: bool = False):
        super().__init__(message)
        self.pending = pending


class _SQLRows(Sequence):
    """Random access to one saved SQL row; no full-result in-memory list."""
    def __init__(self, path: Path, count: int):
        self.path, self.count = path, count
        self._connection = None

    def close(self):
        """Release this read's connection on the thread that opened it."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self._connection is None:
            self._connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        row = self._connection.execute("SELECT body FROM result_rows WHERE id=?", (index,)).fetchone()
        if row is None:
            raise LookupError("Saved SQL row is unavailable")
        return exact_json_values(json.loads(row[0]))


class ToolResultPages:
    def __init__(self, scope, owner: str = "", directory: Path | None = None, *, run_id: str = ""):
        self.scope, self.owner = scope, owner
        self.run_id = run_id
        self.directory = Path(directory) if directory is not None else None
        self._snapshots: dict[str, dict] = {}
        self._allowed: set[str] = set()
        self._historical: dict[str, str] = {}
        self._temporary = None
        self._input_lock = threading.Lock()
        self._sql_write_locks: dict[str, Any] = {}
        # Host-selected run identity.  It is populated by RunService after the
        # run row is admitted and remains immutable for all paged results.
        self.run_snapshot: dict[str, Any] | None = None
        self.check_document_snapshot = None

    def _sql_write_lock(self, result_id: str):
        """Serialize only short writes to one saved result, never source pulls."""
        return self._sql_write_locks.setdefault(result_id, threading.RLock())

    def _directory(self) -> Path:
        if self.directory is None:
            if self._temporary is None:
                self._temporary = tempfile.TemporaryDirectory(prefix="rubik-tool-results-")
            return Path(self._temporary.name)
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory

    def capture_sql_rows(self, name: str, columns, rows, *, on_preview=None,
                         sql: str = "", source_id=None, background_slot=None,
                         input_completeness: list[dict] | None = None) -> dict:
        """Save every original row/cell in bounded memory during its only execution.

        The UI keeps its existing caps. The model's existing pager reads full
        rows from the same cursor, including cells shortened in that UI preview.
        A native run may publish its bounded preview while this same worker
        continues the original cursor. The artifact carries explicit progress;
        neither the preview nor a reader claims a final total before EOF.
        """
        from rubiksql_hb.tools.sql import (
            _bounded_external_value, _dedupe_cols, _EXTERNAL_QUERY_MAX_ROWS,
            _EXTERNAL_CELL_MAX_CHARS, _EXTERNAL_RESULT_MAX_BYTES,
        )
        result_id = uuid4().hex
        directory = self._directory()
        path = directory / (result_id + ".rows.sqlite")
        write_lock = self._sql_write_lock(result_id)
        pending_rows = []
        columns = _dedupe_cols(list(columns))
        preview, count, read_count = [], 0, 0
        payload_bytes = len(_json(columns).encode("utf-8")) + 2
        row_limit = payload_limit = False
        truncated_cells = 0
        published = False
        db = sqlite3.connect(path)
        source_meta = dict(getattr(rows, "source_result_meta", {}) or {})
        sources = getattr(self.scope, "sources", ())
        source = next((s for s in sources if s.id == source_id), None)
        if source is None and source_id is None and len(sources) == 1:
            source = sources[0]
        identity = {"sql": sql, "source_id": source.id if source else source_id,
                    "user": self.owner, "knowledge_version": getattr(getattr(source, "meta", None), "version", None),
                    "run_id": self.run_id, "permission_scope": sorted(source.allowed_tables) if source else [],
                    "frame_id": None, "frame_ids": []}
        record = {}
        drain = ExitStack()

        def write_progress(*, complete=False, error="", failure_reason=None):
            nonlocal record
            source_meta.update(getattr(rows, "source_result_meta", {}) or {})
            bound = db.execute("SELECT body FROM result_completeness WHERE id=1").fetchone()
            frame_preview = {}
            if bound:
                binding = json.loads(bound[0])
                identity["frame_id"] = binding.get("frame_id")
                identity["frame_ids"] = binding.get("frame_ids", [])
                frame_preview = {key: binding.get("preview", {})[key]
                                 for key in ("frame_preview_row_count", "frame_payload_limit_reached")
                                 if key in binding.get("preview", {})}
            lost = len(preview) < count or not complete
            record = result_completeness(saved=count, read=read_count, exhausted=complete,
                source_meta=source_meta, identity=identity, error=error, saving=not complete and not error,
                identity_valid=source is not None or source_id is None, failure_reason=failure_reason,
                preview={"preview_row_count": len(preview), "rows_truncated": lost,
                         "truncated": lost or bool(truncated_cells), "truncated_cells": truncated_cells,
                         "row_limit_reached": row_limit, "payload_limit_reached": payload_limit,
                         "max_rows": _EXTERNAL_QUERY_MAX_ROWS, "max_cell_chars": _EXTERNAL_CELL_MAX_CHARS,
                         "max_result_bytes": _EXTERNAL_RESULT_MAX_BYTES, "payload_bytes": payload_bytes,
                         **frame_preview})
            if input_completeness:
                record = inherit_input_completeness(record, input_completeness)
            db.execute("INSERT OR REPLACE INTO result_state VALUES (1,?,?,?,?,?)",
                       (count, int(complete), error, os.getpid(), self.run_id))
            db.execute("INSERT OR REPLACE INTO result_completeness VALUES (1,?)", (_json(record),))
            db.execute("UPDATE source_result_metadata SET body=?", (_json(source_meta),))
            db.commit()

        def progress(*, complete=False, error="", failure_reason=None):
            with timing_stage("save"), write_lock:
                if pending_rows:
                    db.executemany("INSERT INTO result_rows VALUES (?,?)", pending_rows)
                    pending_rows.clear()
                with timing_stage("count_completeness"):
                    write_progress(complete=complete, error=error, failure_reason=failure_reason)

        def result(*, complete):
            source_meta.update(getattr(rows, "source_result_meta", {}) or {})
            value = _SQLResult({"columns": columns, "rows": list(preview), **source_meta, **result_flags(record)})
            value.sql_result_id, value.sql_result_count = result_id, count
            value.sql_result_pending = not complete
            if name == "submit_final_sql":
                # A published preview is still the submitted query. Its cursor
                # can continue saving without losing the final-frame/export link.
                value["final"] = True
            return value

        def publish():
            nonlocal published
            if on_preview is not None and not published:
                progress()
                published = True
                on_preview(result(complete=False))
                if background_slot is not None:
                    drain.enter_context(background_slot())

        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE result_rows(id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
            db.execute("CREATE TABLE result_state(id INTEGER PRIMARY KEY, count INTEGER, complete INTEGER, error TEXT, pid INTEGER, run_id TEXT)")
            db.execute("CREATE TABLE source_result_metadata(body TEXT NOT NULL)")
            db.execute("CREATE TABLE result_completeness(id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
            db.execute("INSERT INTO source_result_metadata VALUES (?)", (_json(source_meta),))
            progress()
            for values in rows:
                read_count += 1
                # Normalize at the same JSON wire boundary as ordinary saved
                # results; do not run the preview's lossy cell normalizer here.
                raw = dict(zip(columns, values))
                # Pull and serialize the next batch outside a SQLite write
                # transaction, so a slow cursor cannot prevent frame binding.
                with timing_stage("save"):
                    pending_rows.append((count, _json(raw)))
                count += 1
                if count % 1000 == 0:
                    progress()
                if len(preview) >= _EXTERNAL_QUERY_MAX_ROWS:
                    row_limit = True
                    publish()
                    continue
                if payload_limit:
                    continue
                with timing_stage("preview"):
                    visible, clipped_count = {}, 0
                    for key, value in raw.items():
                        visible[key], clipped = _bounded_external_value(value)
                        clipped_count += int(clipped)
                    size = len(_json(visible).encode("utf-8")) + int(bool(preview))
                if payload_bytes + size > _EXTERNAL_RESULT_MAX_BYTES:
                    payload_limit = True
                    publish()
                    continue
                preview.append(visible)
                payload_bytes += size
                truncated_cells += clipped_count
            # EOF notices (notably MySQL warning 1260) arrive after the rows.
            source_meta.update(getattr(rows, "source_result_meta", {}) or {})
            progress(complete=True)
        except BaseException as exc:
            # Retain an incomplete record even when the first preview never
            # became visible. Provider details never enter this public record.
            from rubiksql_hb.redaction import public_error_envelope
            try:
                cancelled = getattr(source, "_open_cancelled", None)
                progress(error=public_error_envelope(exc, code="SQL_RESULT_SAVE_FAILED", stage="SOURCE_FETCH"),
                         failure_reason="cancelled" if cancelled is not None and cancelled.is_set()
                                        else getattr(exc, "reason", None))
            finally:
                db.close()
                drain.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            db.close()
        finally:
            drain.close()
        return result(complete=True)

    def bind_sql_frame(self, result: dict, frame_id: str, *, preview: dict | None = None) -> None:
        """Bind the native frame once, preserving a concurrently draining store."""
        result_id = getattr(result, "sql_result_id", None)
        if not result_id:
            return
        with self._sql_write_lock(result_id), closing(sqlite3.connect(self._directory() / (result_id + ".rows.sqlite"))) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT body FROM result_completeness WHERE id=1").fetchone()
            if row is None:
                return
            record = json.loads(row[0])
            record["frame_id"] = record.get("frame_id") or frame_id
            record["frame_ids"] = list(dict.fromkeys([*record.get("frame_ids", []), record["frame_id"], frame_id]))
            if preview is not None:
                record["preview"].update({key: preview[key]
                    for key in ("frame_preview_row_count", "frame_payload_limit_reached") if key in preview})
            db.execute("UPDATE result_completeness SET body=? WHERE id=1", (_json(record),))
            db.commit()
        result.update(result_flags(record))
        result.sql_frame_id = frame_id

    @staticmethod
    def _sql_state(path: Path, fallback: int) -> dict:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            try:
                row = db.execute("SELECT count,complete,error,pid,run_id FROM result_state WHERE id=1").fetchone()
            except sqlite3.OperationalError:
                row = None  # Previously saved synchronous artifacts are complete.
            try:
                meta = json.loads(db.execute("SELECT body FROM source_result_metadata").fetchone()[0])
            except sqlite3.OperationalError:
                meta = {}
            try:
                saved = db.execute("SELECT body FROM result_completeness WHERE id=1").fetchone()
                record = json.loads(saved[0]) if saved else None
            except sqlite3.OperationalError:
                record = None
        state = dict(zip(("count", "complete", "error", "pid", "run_id"), row)) if row else {
            "count": fallback, "complete": True, "error": "", "pid": None, "run_id": ""}
        state["source_meta"] = meta
        state["completeness"] = record
        if record:
            state["source_meta"] = {**meta, **record.get("source_bounds", {})}
        return state

    def refresh_sql_result(self, result: dict, *, complete_only: bool = False) -> dict | None:
        if not getattr(result, "sql_result_id", None):
            return None if complete_only else result
        state = self._sql_state(self._directory() / (result.sql_result_id + ".rows.sqlite"), result.sql_result_count)
        record = state["completeness"]
        if complete_only and not (record and record.get("complete") is True
                                  and record.get("status") == "complete"
                                  and record.get("cursor_exhausted") is True):
            return None
        if complete_only:
            # Open the saved rows too: a readable completion record alone does
            # not make a missing/unreadable row store reusable.
            with closing(sqlite3.connect((self._directory() / (result.sql_result_id + ".rows.sqlite")).resolve().as_uri() + "?mode=ro", uri=True)) as db:
                row = db.execute("SELECT body FROM result_rows ORDER BY id LIMIT 1").fetchone()
                if state["count"] and row is None:
                    return None
                if row is not None:
                    json.loads(row[0])
        result.sql_result_count = state["count"]
        result.sql_result_pending = (state["completeness"]["status"] == "saving" if state["completeness"]
                                     else not (state["complete"] or state["error"]))
        result.update(row_count=state["count"], row_count_lower_bound=state["count"],
                      row_count_exact=bool(state["complete"]) and not state["source_meta"].get("possibly_truncated", False),
                      count_status="error" if state["error"] else "source_limited" if state["source_meta"].get("possibly_truncated") else "complete" if state["complete"] else "saving",
                      **state["source_meta"])
        if state["completeness"]:
            result.update(result_flags(state["completeness"]))
        return result

    @classmethod
    def cleanup_runs(cls, directory: Path, expired_run_ids) -> int:
        """Remove only this store's files owned by explicitly expired native runs."""
        directory = Path(directory)
        expired = set(expired_run_ids)
        if not expired or not directory.is_dir():
            return 0
        removed, retained_rows, selected_rows = 0, set(), set()
        for path in directory.glob("*.json"):
            if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
                continue
            try:
                snapshot = json.loads(path.read_text(encoding="utf-8"))
                store = snapshot.get("row_store") or {}
                row_file = store.get("file")
                selected = snapshot.get("scope", {}).get("run_id") in expired
                if selected and row_file and re.fullmatch(r"[0-9a-f]{32}\.rows\.sqlite", row_file):
                    state = cls._sql_state(directory / row_file, store.get("count", 0))
                    selected = bool(state["complete"] or state["error"])
                if selected:
                    path.unlink()
                    for suffix in (".jsonl", ".json"):
                        (directory / "python-inputs" / (path.stem + suffix)).unlink(missing_ok=True)
                    if row_file and re.fullmatch(r"[0-9a-f]{32}\.rows\.sqlite", row_file):
                        selected_rows.add(row_file)
                    removed += 1
                elif row_file:
                    retained_rows.add(row_file)
            except (OSError, ValueError, sqlite3.Error):
                continue
        for path in directory.glob("*.rows.sqlite"):
            if not re.fullmatch(r"[0-9a-f]{32}\.rows\.sqlite", path.name) or path.name in retained_rows:
                continue
            try:
                state = cls._sql_state(path, 0)
                if (state["run_id"] not in expired and path.name not in selected_rows
                        or not (state["complete"] or state["error"])):
                    continue
                path.unlink()
                for suffix in ("-wal", "-shm"):
                    Path(str(path) + suffix).unlink(missing_ok=True)
                removed += 1
            except (OSError, ValueError, sqlite3.Error):
                continue
        return removed

    @staticmethod
    def sql_result_receipt(result: Any) -> dict | None:
        """Private trusted MCP transport metadata; never a model tool parameter."""
        if not getattr(result, "sql_result_id", None):
            return None
        return {"result_id": result.sql_result_id, "row_count": result.sql_result_count}

    def adopt_sql_result(self, result: dict, receipt: dict) -> dict:
        """Adopt a full cursor written by this host's trusted MCP subprocess.

        The process receives its fixed inbox through the startup environment.
        Its receipt contains no path or scope authority; this pager still binds
        the result to the client's owner, run and permitted source version.
        """
        result_id, count = receipt.get("result_id"), receipt.get("row_count")
        if (not isinstance(result_id, str) or not re.fullmatch(r"[0-9a-f]{32}", result_id)
                or isinstance(count, bool) or not isinstance(count, int) or count < 0):
            raise ValueError("Invalid saved SQL result receipt")
        if not (self._directory() / (result_id + ".rows.sqlite")).is_file():
            raise LookupError("Saved SQL result is unavailable in this host inbox")
        adopted = _SQLResult(result)
        adopted.sql_result_id, adopted.sql_result_count = result_id, count
        return adopted

    def _scope(self) -> dict:
        scope = {"owner": self.owner, "run_id": self.run_id, "sources": [
            {"id": source.id, "version": getattr(getattr(source, "meta", None), "version", None),
             "tables": sorted(source.allowed_tables)}
            for source in sorted(self.scope.sources, key=lambda source: source.id)]}
        if isinstance(self.run_snapshot, dict) and self.run_snapshot:
            scope["run_snapshot"] = self.run_snapshot
        return scope

    def _load(self, result_id: str) -> dict:
        """Load a current result or an explicitly authorized prior-run result."""
        if result_id not in self._allowed or not re.fullmatch(r"[0-9a-f]{32}", result_id):
            raise PermissionError("Tool result is unavailable in this conversation")
        snapshot = self._snapshots.get(result_id)
        if snapshot is None and self.directory is not None:
            try:
                snapshot = json.loads((self.directory / f"{result_id}.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                snapshot = None
        if self.check_document_snapshot:
            self.check_document_snapshot()
        actual = snapshot.get("scope") if snapshot else None
        if isinstance(actual, dict) and not self.run_id and "run_id" not in actual:
            actual = {**actual, "run_id": ""}
        expected = {**self._scope(), "run_id": self._historical.get(result_id, self.run_id)}
        if snapshot is None or actual != expected:
            raise PermissionError("Tool result is unavailable in the current owner/run/source scope")
        return snapshot

    def authorize_history(self, result_id: str, namespace: str) -> dict | None:
        """Service-only grant after native owner/project/conversation/expiry checks.

        The original snapshot stays immutable. Each ID is authorized separately;
        knowing another ID in the same namespace never confers access.
        """
        if not self.owner or not namespace:
            raise PermissionError("Historical results require an owner and native run")
        self._allowed.add(result_id)
        self._historical[result_id] = namespace
        try:
            snapshot = self._load(result_id)
            store = snapshot.get("row_store")
            if not store:
                self._allowed.discard(result_id)
                self._historical.pop(result_id, None)
                return None
            state = self._sql_state(self._directory() / store["file"], store["count"])
            if state["error"] or not state["complete"]:
                raise LookupError("Historical complete result is unavailable")
            return {"result_id": result_id, "row_count": state["count"], "complete": True,
                    "row_count_exact": not state["source_meta"].get("possibly_truncated", False), **state["source_meta"],
                    "columns": snapshot["payload"]["metadata"]["columns"]}
        except BaseException:
            self._allowed.discard(result_id)
            self._historical.pop(result_id, None)
            raise

    def materialize_input(self, result_id: str, directory: Path, *, max_bytes: int | None) -> dict:
        """Stream all saved input rows, including explicitly marked partial results.

        This reads the original cursor store, never a UI/model preview and never
        re-executes SQL. Exact owner/run/source-version/table scope is required.
        """
        snapshot = self._load(result_id)
        store = snapshot.get("row_store")
        if not store or not re.fullmatch(r"[0-9a-f]{32}\.rows\.sqlite", store.get("file", "")):
            raise ValueError("Input is not a complete saved SQL or Python table")
        path = self._directory() / store["file"]
        state = self._sql_state(path, store["count"])
        record = state["completeness"]
        if record and record["status"] == "saving" or not record and not (state["complete"] or state["error"]):
            raise LookupError("The input is unavailable; SQL is still saving")
        columns = list(snapshot["payload"]["metadata"]["columns"])
        # Terminal saved rows are immutable. Keep one engine-private JSONL per
        # result ID; scope/state admission above still applies to every caller.
        # Backends receive read-only descriptors, never write access to this file.
        cache = self._directory() / "python-inputs"
        cache.mkdir(exist_ok=True)
        target = cache / (result_id + ".jsonl")
        metadata = cache / (result_id + ".json")
        with self._input_lock:
            cached = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else None
            if cached and cached["row_count"] == state["count"] and target.is_file():
                size, count = cached["size_bytes"], cached["row_count"]
                if max_bytes is not None and size > max_bytes:
                    raise ValueError(f"Complete input contains {count} rows requiring {size} encoded JSONL bytes; "
                                     f"the input budget is {max_bytes} bytes. No sample was used")
            else:
                size = count = 0
                temporary = cache / (result_id + "." + uuid4().hex + ".part")
                try:
                    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db, temporary.open("wb") as file:
                        for row, in db.execute("SELECT body FROM result_rows ORDER BY id"):
                            values = json.loads(row)
                            line = (_json([values.get(column) for column in columns]) + "\n").encode("utf-8")
                            size += len(line)
                            if max_bytes is not None and size > max_bytes:
                                raise ValueError(f"Complete input contains {state['count']} saved rows requiring at least {size} encoded JSONL bytes; "
                                                 f"the input budget is {max_bytes} bytes. No sample was used")
                            file.write(line)
                            count += 1
                    if count != state["count"]:
                        raise LookupError("Complete input row count is unavailable")
                    temporary.replace(target)
                    temporary.write_text(_json({"row_count": count, "size_bytes": size}), encoding="utf-8")
                    temporary.replace(metadata)
                finally:
                    temporary.unlink(missing_ok=True)
        notice = completeness_notice(record)
        staged = Path(directory) / (result_id + ".jsonl")
        staged.unlink(missing_ok=True)
        try:
            os.link(target, staged)
        except OSError:
            shutil.copyfile(target, staged)
        return {"id": result_id, "columns": columns, "row_count": count, "path": str(staged), "size_bytes": size,
                "completeness": record, "notice": notice}

    def restore(self, transcript: list[dict]) -> None:
        pending = [message.get("content") for message in transcript]
        expanded = set()
        while pending:
            text = pending.pop()
            if not isinstance(text, str):
                continue
            # Python reports expose each complete output as an input ID. Their
            # snapshots still enforce the same exact scope when opened.
            try:
                report = json.loads(text)
            except ValueError:
                report = None
            if isinstance(report, dict) and isinstance(report.get("python_run_id"), str):
                for output in report.get("outputs", []):
                    result_id = output.get("result_id") if isinstance(output, dict) else None
                    if isinstance(result_id, str) and re.fullmatch(r"[0-9a-f]{32}", result_id):
                        self._allowed.add(result_id)
            # Triggered rules use the same pages inside a system context block.
            for line in text.splitlines():
                if line.startswith(PAGE_PREFIX):
                    try:
                        result_id = json.loads(line[len(PAGE_PREFIX):])["result_id"]
                    except (ValueError, KeyError, TypeError):
                        continue
                    if isinstance(result_id, str) and re.fullmatch(r"[0-9a-f]{32}", result_id):
                        self._allowed.add(result_id)
                        if result_id in expanded:
                            continue
                        expanded.add(result_id)
                        snapshot = self._snapshots.get(result_id)
                        if snapshot is None and self.directory is not None:
                            try:
                                snapshot = json.loads((self.directory / f"{result_id}.json").read_text(encoding="utf-8"))
                            except (OSError, ValueError):
                                snapshot = None
                        if snapshot and snapshot.get("tool") == "run_python" and snapshot.get("scope") == self._scope():
                            pending.append(snapshot.get("payload", {}).get("rendered_text", ""))

    def bound(self, name: str, text: str, result: Any = None, *, force: bool = False,
              initial_limit: int | None = None, display_note: str = "") -> str:
        # The loop may apply its final envelope after ToolRunner.call already
        # did so. Keep the exposed snapshot and its original renderer immutable.
        if text.startswith(PAGE_PREFIX) and len(text.encode("utf-8")) <= MAX_RESPONSE_BYTES:
            return text
        if getattr(result, "sql_result_id", None):
            result_id = uuid4().hex
            # Keep the full cursor; only the initially exposed preview is bounded.
            metadata = {key: value for key, value in result.items() if key != "rows"}
            pending = bool(getattr(result, "sql_result_pending", False))
            metadata.update(preview_rows=result["rows"] if initial_limit is None else result["rows"][:initial_limit],
                            saved_result_complete=not pending,
                            saved_result_row_count=None if pending else result.sql_result_count,
                            saved_result_row_count_lower_bound=result.sql_result_count)
            if result.get("completeness"):
                metadata.update(result_flags(result["completeness"]))
            snapshot = json.loads(_json({
                "scope": self._scope(), "tool": name,
                "display_note": display_note,
                "frame_id": getattr(result, "sql_frame_id", None),
                "row_store": {"file": result.sql_result_id + ".rows.sqlite", "count": result.sql_result_count},
                "payload": {"items": [], "metadata": metadata, "item_key": "rows", "rendered_text": text},
            }))
            self._snapshots[result_id] = snapshot
            self._allowed.add(result_id)
            (self._directory() / f"{result_id}.json").write_text(_json(snapshot), encoding="utf-8")
            return self.read(result_id, limit=50 if initial_limit is None else initial_limit)
        if (not force and len(text.encode("utf-8")) <= MAX_RESPONSE_BYTES
                and (text.startswith(PAGE_PREFIX) or result is None
                     or len(_json(result).encode("utf-8")) <= MAX_RESPONSE_BYTES)):
            return text
        result_id = uuid4().hex
        item_key = None
        if isinstance(result, list):
            items, metadata = result, {}
        elif isinstance(result, dict) and (item_key := next(
                (key for key in ("rows", "columns", "tables", "items") if isinstance(result.get(key), list)), None)):
            items = result[item_key]
            metadata = {key: value for key, value in result.items() if key != item_key}
        else:
            items, metadata = [text if result is None else result], {}
        # Normalize exactly once, before storing: default=str is also the model's
        # existing wire representation for non-JSON values.
        snapshot = json.loads(_json({"scope": self._scope(), "tool": name, "display_note": display_note,
                                    "payload": {"items": items, "metadata": metadata, "item_key": item_key,
                                                "rendered_text": text}}))
        self._snapshots[result_id] = snapshot
        self._allowed.add(result_id)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / f"{result_id}.json").write_text(_json(snapshot), encoding="utf-8")
        return self.read(result_id, limit=50 if initial_limit is None else initial_limit)

    def bind_text_file(self, name: str, path: Path) -> str:
        """Retain an authorized immutable UTF-8 file without loading its body."""
        result_id = uuid4().hex
        snapshot = {'scope': self._scope(), 'tool': name, 'payload': {'rendered_text': ''},
                    'text_store': {'file': str(path), 'bytes': path.stat().st_size}}
        self._allowed.add(result_id)
        self._snapshots[result_id] = snapshot
        (self._directory() / f'{result_id}.json').write_text(_json(snapshot), encoding='utf-8')
        return PAGE_PREFIX + _json({'result_id': result_id, 'tool': name}) + '\nInput continuation: ' + _json({
            'read_args': {'result_id': result_id, 'field': '/rendered_text', 'text_offset': 0},
            'continue_tool': 'read_tool_result', 'total_utf8_bytes': snapshot['text_store']['bytes'],
            'note': 'Original UTF-8 attachment file. Read only the required text; text_offset and next_args use UTF-8 byte offsets.'})

    def _read_text_file(self, result_id, snapshot, field, text_offset):
        import codecs
        if field not in ('', '/rendered_text') or text_offset < 0 or text_offset > snapshot['text_store']['bytes']:
            raise ValueError('attachment file read arguments are invalid')
        with Path(snapshot['text_store']['file']).open('rb') as stream:
            stream.seek(text_offset)
            data = stream.read(2048)
        decoder = codecs.getincrementaldecoder('utf-8')()
        fragment = decoder.decode(data, final=text_offset + len(data) == snapshot['text_store']['bytes'])
        end = text_offset + len(data) - len(decoder.getstate()[0])
        more = end < snapshot['text_store']['bytes']
        args = {'result_id': result_id, 'field': '/rendered_text', 'text_offset': end} if more else None
        return PAGE_PREFIX + _json({'result_id': result_id, 'tool': snapshot['tool']}) + '\n' + _json({
            'fragment': fragment, 'field': '/rendered_text', 'encoding': 'text', 'text_offset': text_offset,
            'next_text_offset': end if more else None, 'offset_unit': 'utf8_bytes',
            'total_utf8_bytes': snapshot['text_store']['bytes'], 'has_more': more, 'complete': not more, 'next_args': args})

    def archive_document_exchange(self, sequence: int, messages: list[dict], tools: list[str]) -> str:
        """Keep original exchanges immutable behind one append-only directory.

        Directory offsets stay stable within this question's retained runner;
        each entry points to an ordinary permission-scoped result snapshot.
        """
        from ..documents.context import ARCHIVE_DIRECTORY, ARCHIVE_EXCHANGE

        entries = getattr(self, "_document_archive_entries", None)
        if entries is None:
            self._document_archive_entries = entries = {}
            self._document_archive_id = uuid4().hex
        if sequence not in entries:
            receipt = self.bound(ARCHIVE_EXCHANGE, _json(messages), {"items": messages}, force=True)
            result_id = json.loads(receipt.splitlines()[0][len(PAGE_PREFIX):])["result_id"]
            entries[sequence] = {"sequence": sequence, "tools": tools,
                                 "read_args": {"result_id": result_id, "offset": 0}}
            items = list(entries.values())
            snapshot = {"scope": self._scope(), "tool": ARCHIVE_DIRECTORY,
                        "payload": {"items": items, "metadata": {"archived_exchanges": len(items)},
                                    "item_key": "items", "rendered_text": _json(items)}}
            self._snapshots[self._document_archive_id] = snapshot
            self._allowed.add(self._document_archive_id)
            (self._directory() / (self._document_archive_id + ".json")).write_text(_json(snapshot), encoding="utf-8")
        return self._document_archive_id

    def read(self, result_id: str, offset: int = 0, limit: int = 50,
             field: str = "", text_offset: int = 0) -> str:
        try:
            snapshot = self._load(result_id)
        except PermissionError as exc:
            return _json({"error": str(exc) + "; use the original tool."})
        if snapshot.get('text_store'):
            return self._read_text_file(result_id, snapshot, field, int(text_offset))
        self.restore([{"content": snapshot["payload"]["rendered_text"]}])
        payload = dict(snapshot["payload"])
        sql_state = None
        sql_rows = None
        if store := snapshot.get("row_store"):
            path = self._directory() / store["file"]
            wanted = int(offset)
            if match := re.match(r"^/items/(\d+)(?:/|$)", field):
                wanted = int(match[1])
            started = time.monotonic()
            while True:
                sql_state = self._sql_state(path, store["count"])
                if sql_state["error"]:
                    raise ResultSaveUnavailable("SQL result saving failed; rerun the original query if more rows are needed")
                if sql_state["complete"] or wanted < sql_state["count"]:
                    break
                if sql_state["pid"] != os.getpid():
                    raise ResultSaveUnavailable("SQL result saving was interrupted; rerun the original query if needed")
                if time.monotonic() - started >= 120:
                    raise ResultSaveUnavailable("SQL result is still being saved; continue with the same read_tool_result arguments", pending=True)
                time.sleep(0.02)  # Backend wait runs in Threads, never the model loop.
            payload["items"] = sql_rows = _SQLRows(path, sql_state["count"])
            payload["metadata"] = {**payload["metadata"],
                "row_count": sql_state["count"], "row_count_lower_bound": sql_state["count"],
                "row_count_exact": bool(sql_state["complete"]) and not sql_state["source_meta"].get("possibly_truncated", False),
                "count_status": "source_limited" if sql_state["source_meta"].get("possibly_truncated") else "complete" if sql_state["complete"] else "saving",
                "saved_result_complete": bool(sql_state["complete"]),
                "saved_result_row_count": sql_state["count"] if sql_state["complete"] else None,
                "saved_result_row_count_lower_bound": sql_state["count"], **sql_state["source_meta"]}
            if sql_state["completeness"]:
                payload["metadata"].update(result_flags(sql_state["completeness"]))
            if field == "/items":
                raise ValueError("Read complete saved SQL rows using offset/limit or the returned per-record field readers")
        payload.setdefault("rendered_text_read_args", {"result_id": result_id, "field": "/rendered_text"})
        params = {"result_id": result_id, "offset": offset, "limit": limit}
        if field:
            params.update(field=field, text_offset=text_offset)

        def decorate(page):
            # A long item can be read as JSON characters if even its identity or
            # field-reader directory cannot fit. Keep the next whole-item entry.
            match = re.match(r"^/items/(\d+)(?:/|$)", str(page.get("field", "")))
            if match:
                following = int(match[1]) + 1
                page = {**page, "next_record_args": {"result_id": result_id, "offset": following, "limit": limit}
                        if following < len(payload["items"]) or sql_state and not (sql_state["complete"] or sql_state["error"]) else None,
                        "metadata_read_args": {"result_id": result_id, "field": "/metadata"},
                        "rendered_text_read_args": payload["rendered_text_read_args"]}
            if sql_state and not (sql_state["complete"] or sql_state["error"]) and "fragment" not in page:
                page = {**page, "complete": False, "has_more": True}
                if page.get("status") != "record_too_large" and not page.get("next_args"):
                    page["next_args"] = {"result_id": result_id, "offset": page.get("offset", offset) + page.get("returned", 0), "limit": limit}
            return page

        def render(page):
            page = decorate(page)
            start = page.get("record_index", page.get("offset", offset))
            read_args = page.get("next_args") or page.get("next_record_args")
            readers = page.get("field_readers") or page.get("deferred_fields") or []
            if readers:
                read_args = readers[0]["read_args"]
            if read_args is None and start:
                read_args = {"result_id": result_id, "offset": 0, "limit": limit}
            header = {"result_id": result_id, "tool": snapshot["tool"],
                      "total_items": len(payload["items"]), "total_characters": len(payload["rendered_text"]),
                      "item_range": [start, start + page.get("returned", 0)],
                      "unread_items": max(0, len(payload["items"]) - start - page.get("returned", 0)),
                      "field": page.get("field"),
                      "character_range": [page.get("text_offset"), page.get("next_text_offset") or page.get("total_characters")]
                      if "fragment" in page else None,
                      "unread": "Follow next_args, next_record_args, field_readers and deferred_fields below; original-tool pagination remains in metadata.",
                      "continue_tool": "read_tool_result"}
            if payload.get("item_key") == "rows":
                header["omitted_row_count"] = max(0, len(payload["items"]) - page.get("returned", 0))
            if snapshot.get("display_note"):
                header["display_note"] = snapshot["display_note"]
            header["read_call"] = "read_tool_result(" + _json(read_args) + ")" if read_args else None
            if sql_state:
                header.update(total_items_exact=bool(sql_state["complete"]) and not sql_state["source_meta"].get("possibly_truncated", False),
                              total_items_lower_bound=sql_state["count"],
                              save_status="complete" if sql_state["complete"] else "saving")
                header.update(sql_state["source_meta"])
                if sql_state["completeness"]:
                    record = sql_state["completeness"]
                    header.update(total_items_exact=record.get("total_row_count") is not None, save_status=record["status"])
            return PAGE_PREFIX + _json(header) + "\n" + _json(page)

        def measure(page):
            return len(render(page).encode("utf-8"))

        # SQL rows open their connection lazily, only during paging/rendering.
        # The renderer closures can form a cycle, so GC may later run on another
        # thread; finish the connection here while its creating thread still owns it.
        try:
            if field:
                page = _field_page(payload, params, measure=measure)
            else:
                visible = {key: value for key, value in payload.items() if key != "rendered_text"}
                page = _page(visible, "items", params, measure=measure)
                if measure(page) > MAX_RESPONSE_BYTES:
                    # _page's legacy record_too_large receipt may itself be large.
                    # Reuse its character pager rather than dropping reader entries.
                    pointer = f"/items/{page['record_index']}" if "record_index" in page else "/items"
                    page = _field_page(payload, {**params, "field": pointer, "text_offset": 0}, measure=measure)
            return render(page)
        finally:
            if sql_rows is not None:
                sql_rows.close()
