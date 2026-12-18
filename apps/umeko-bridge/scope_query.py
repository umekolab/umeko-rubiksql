"""Query and history behaviour shared by standalone and host-managed bridges.

The bridge keeps the legacy ``files`` mapping for a single conversation.  In
host-managed mode persistent scopes live under ``state['scopes']`` and a
session chooses which of those rows it can read through ``read_scopes``.  This
module deliberately has no import-time dependency on :mod:`rubik` so it can be
used while the bridge module is being imported.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
import sys


class QueryMixin:
    """Source visibility, ask routing, export isolation and history storage."""

    def _active_session(self):
        state = getattr(self, "state", None)
        return state._active.get() if hasattr(state, "_active") else None

    def _session_id(self):
        session = self._active_session()
        if isinstance(session, dict):
            return session.get("session_id")
        return None

    @staticmethod
    def _scope_tuple(row, default_scope="session", default_scope_id=None):
        scope = row.get("scope") or row.get("scope_kind") or default_scope
        if scope not in ("session", "project", "global"):
            scope = default_scope
        scope_id = row.get("scope_id") or default_scope_id
        if scope == "global":
            scope_id = "global"
        return scope, scope_id

    def _row_view(self, row, *, scope="session", scope_id=None):
        """Return a detached row with normalized scope metadata."""
        out = dict(row)
        scope, scope_id = self._scope_tuple(out, scope, scope_id)
        out["scope"] = scope
        out["scope_id"] = scope_id
        out.setdefault("source_id", out.get("source") or out.get("engine_id"))
        out.setdefault("engine_id", out.get("source_id") or out.get("source"))
        return out

    def _visible_rows(self):
        """Collect visible rows without changing the active SessionState view."""
        state = self.state
        session = self._active_session()
        if session is None:
            # Legacy standalone mode uses the root mapping as its session.
            own = state.get("files", {})
            own_id = None
        else:
            own = session.get("files", {})
            own_id = session.get("session_id")
        rows = []
        for row in own.values() if isinstance(own, dict) else ():
            if not row.get("cancelled"):
                rows.append(self._row_view(row, scope="session", scope_id=own_id))

        # A legacy bridge can have no read_scopes field.  It should continue to
        # expose only its own files.  Registered scopes are looked up by stable
        # scope ID and are copied so a concurrent blue/green swap cannot change
        # the row used by an ask in progress.
        allowed = []
        if isinstance(session, dict):
            allowed = session.get("read_scopes") or []
        scopes = state.get("scopes", {}) or {}
        for item in allowed:
            if isinstance(item, str):
                scope_id, kind = item, None
            elif isinstance(item, dict):
                scope_id, kind = item.get("id") or item.get("scope_id"), item.get("kind")
            else:
                continue
            if not scope_id:
                continue
            scope = scopes.get(scope_id)
            if not isinstance(scope, dict):
                continue
            kind = kind or scope.get("kind") or ("global" if scope_id == "global" else "project")
            if kind not in ("global", "project"):
                continue
            files = scope.get("files", {}) or {}
            if isinstance(files, dict):
                for row in files.values():
                    if not row.get("cancelled"):
                        rows.append(self._row_view(row, scope=kind, scope_id=scope_id))
        return rows

    def _find_visible(self, source=None, *, scope=None):
        rows = self._visible_rows()
        if scope:
            rows = [r for r in rows if r.get("scope") == scope]
        return rows

    @staticmethod
    def _candidate(row):
        return {
            "source_id": row.get("source_id") or row.get("engine_id") or row.get("source"),
            "name": row.get("name"),
            "scope": row.get("scope", "session"),
            "scope_id": row.get("scope_id"),
            "state": QueryMixin._state(row),
        }

    @staticmethod
    def _state(row):
        if row.get("error"):
            return "failed"
        if row.get("paused") or row.get("state") == "paused":
            return "paused"
        if row.get("converting"):
            return "reading" if row.get("reading") else "received"
        if row.get("ready"):
            return "ready"
        return "resuming" if row.get("resumed") else "learning"

    def _resolve_row(self, source=None, *, scope=None, run_id=None):
        """Resolve a source according to the v0.3 visibility rules.

        ``None`` is returned for an absent source.  The second return value is
        a structured ambiguity payload, allowing the caller to preserve the
        legacy human-readable status while exposing ``ambiguous_source``.
        """
        rows = self._find_visible(scope=scope)
        if run_id is not None:
            descriptor = self.state.get("runs", {}).get(run_id)
            if isinstance(descriptor, dict):
                matches = [r for r in rows if r.get("engine_id") == descriptor.get("engine_id")
                           and r.get("scope") == descriptor.get("scope")
                           and r.get("scope_id") == descriptor.get("scope_id")]
            elif isinstance(descriptor, str):
                # Legacy clarifications were always local to this session.
                physical = self.state.get("run_sources", {}).get(run_id)
                matches = [r for r in rows if r["scope"] == "session"
                           and descriptor in (r.get("source"), r.get("engine_id"), r.get("source_id"))
                           and (not physical or physical == r.get("engine_id"))]
            else:
                matches = []
            return (matches[0], None) if len(matches) == 1 and matches[0].get("ready") else (None, None)

        if source is not None:
            exact = [r for r in rows if source in {
                r.get("source_id"), r.get("engine_id"), r.get("source")
            }]
            if len(exact) == 1:
                return exact[0], None
            if len(exact) > 1:
                return None, {"error_code": "ambiguous_source",
                              "candidates": [self._candidate(r) for r in exact]}
            named = [r for r in rows if r.get("name") == source]
            if len(named) == 1:
                return named[0], None
            if len(named) > 1:
                return None, {"error_code": "ambiguous_source",
                              "candidates": [self._candidate(r) for r in named]}
            return None, None

        if scope:
            if len(rows) == 1:
                return rows[0], None
            if scope == "session" and rows:
                return rows[-1], None
            return (None, {"error_code": "ambiguous_source",
                           "candidates": [self._candidate(r) for r in rows]}) if rows else (None, None)

        own = [r for r in rows if r.get("scope") == "session"]
        if own:
            return own[-1], None
        if len(rows) == 1:
            return rows[0], None
        return (None, {"error_code": "ambiguous_source",
                       "candidates": [self._candidate(r) for r in rows]}) if rows else (None, None)

    def listing(self):
        self.started.wait()
        if getattr(self, "failed", None):
            return self.failed
        with self.mutex:
            rows = self._visible_rows()
        result = []
        for row in rows:
            result.append({
                "name": row.get("name"),
                "source": row.get("source") or row.get("engine_id"),
                "line": self.line(row),
                "ready": bool(row.get("ready") and getattr(self, "available", None)
                              and self.available.is_set() and not getattr(self, "failed", None)),
                "suggested_questions": row.get("suggested_questions", row.get("starters", [])),
                "source_id": row.get("source_id") or row.get("engine_id") or row.get("source"),
                "scope": row.get("scope", "session"),
                "scope_id": row.get("scope_id"),
                "state": self._state(row),
                "progress": row.get("progress", row.get("progress_pct")),
                "tables": row.get("tables", []),
                "updated_at": row.get("updated_at"),
            })
        return result

    def ask(self, question, source=None, run_id=None, folder=None, call=None, *, scope=None,
            export_dir=None):
        from rubik import START_ERROR, CLARIFY_ERROR, SOURCE_ERROR, ASK_ERROR
        started = time.perf_counter()
        self.started.wait()
        self.available.wait()
        row = sid = None
        with self.mutex:
            if self.failed or self.closing.is_set():
                output = dict(status=START_ERROR)
            else:
                row, ambiguity = self._resolve_row(source, scope=scope, run_id=run_id)
                if ambiguity:
                    output = dict(status=SOURCE_ERROR, **ambiguity)
                elif row is None:
                    output = dict(status=CLARIFY_ERROR if run_id else SOURCE_ERROR)
                elif not row.get("ready") or not row.get("engine_id"):
                    output = dict(data=row["name"], status=self.line(row))
                else:
                    # The resolver returned a detached snapshot under the swap lock.
                    sid = row["engine_id"]
                    self.pins[sid] = self.pins.get(sid, 0) + 1
        if sid:
            relay = self.relay
            try:
                if relay is not None:
                    proc = relay.query_activity(1)
                    if proc is None or proc.poll() is not None:
                        self.http.get(relay.embed_endpoint() + "/models",
                                      headers={"Authorization": "Bearer " + relay.embed_token},
                                      timeout=15).raise_for_status()
                output = self.run_question(question, row, run_id, export_dir or folder, call)
            except InterruptedError:
                output = dict(status="cancelled")
            except Exception as exc:
                print("run failed", type(exc).__name__, file=sys.stderr)
                output = dict(status=ASK_ERROR)
            finally:
                if relay is not None:
                    relay.query_activity(-1)
                with self.mutex:
                    self.pins[sid] -= 1
                    if not self.pins[sid]:
                        del self.pins[sid]
        output["duration_ms"] = int((time.perf_counter() - started) * 1000)
        output.setdefault("row_count", None)
        if row:
            for key in ("source_id", "scope", "scope_id"):
                output.setdefault(key, row.get(key))
        self._record_history(question, row, output, call=call)
        return output

    def run_question(self, question, row, run_id, export_dir=None, call=None):
        from rubik import CLARIFY_ERROR, export_filename, checked_path
        started = time.perf_counter()
        if call:
            call.update(self)
        sid = row.get("engine_id") or row.get("source_id") or row.get("source")
        active_model = self.active_chat_model_id()
        chat_model_id = active_model
        if not chat_model_id and not self.strict_source_chat_model:
            # Legacy standalone callers persisted the model on the source row.
            chat_model_id = row.get("chat_model_id") or self.chat_model_id
        if self.strict_source_chat_model and not chat_model_id:
            raise RuntimeError("source chat model is not rebound")
        session = self._active_session()
        session_project = (session or {}).get("project_id") if isinstance(session, dict) else None
        if export_dir is None and isinstance(session, dict):
            export_dir = session.get("export_dir")
        project_id = session_project or self.state.get("project")
        cross_scope = row.get("scope", "session") != "session"
        body = (dict(resume_run_id=run_id, answer={"text": question},
                     chat_model_id=chat_model_id) if run_id else
                dict(question=question, source_ids=[sid], project_id=project_id,
                     chat_model_id=chat_model_id,
                     allow_cross_project_sources=bool(cross_scope)))
        try:
            rid = self.api("/runs", body)["run_id"]
        except Exception as exc:
            response = getattr(exc, "response", None)
            if run_id and response is not None and response.status_code in (400, 404, 409, 410):
                return dict(status=CLARIFY_ERROR)
            raise
        descriptor = {"source": row.get("source") or sid, "engine_id": sid,
                      "scope": row.get("scope", "session"), "scope_id": row.get("scope_id")}
        with self.mutex:
            self.state.setdefault("runs", {})[rid] = descriptor
            self.pending[rid] = time.monotonic() + 600
            self.persist()
        root = "/runs/" + rid
        if call:
            call.update(self, run=root)
        try:
            run = self.wait(root, ("done", "suspended", "cancelled"))
        except RuntimeError as exc:
            if "cancel" in str(exc).lower() or bool(getattr(call, "cancelled", False)):
                return dict(data=row.get("name"), source=row.get("source") or sid,
                            run_id=rid, source_id=row.get("source_id") or sid,
                            scope=row.get("scope", "session"), scope_id=row.get("scope_id"),
                            status="cancelled", duration_ms=int((time.perf_counter() - started) * 1000))
            raise
        duration = int((time.perf_counter() - started) * 1000)
        output = dict(data=row.get("name"), source=row.get("source") or sid, run_id=rid,
                      source_id=row.get("source_id") or sid, scope=row.get("scope", "session"),
                      scope_id=row.get("scope_id"), duration_ms=duration)
        if run.get("status") == "cancelled":
            output["status"] = "cancelled"
            return output
        if run.get("status") == "suspended":
            output["clarification"] = run.get("clarification")
            output["status"] = "clarify"
            return output
        result = run.get("result") or {}
        frames = result.get("frames") or run.get("frames") or []
        main = next((f for f in frames if f.get("frame_id") == result.get("main_frame_id")),
                    frames[-1] if frames else None)
        output.update(answer=result.get("answer_markdown"), sql=None, csv=None)
        if main:
            output["sql"] = main.get("sql")
            if call:
                call.update(self)
            task = self.api(root + "/frames/" + main["frame_id"] + "/export", {})
            url = root + "/exports/" + task["export_id"]
            if call:
                call.update(self, export=url)
            export_job = self.wait(url, ("success", "cancelled"))
            if isinstance(export_job, dict) and export_job.get("status") == "cancelled":
                return dict(output, status="cancelled")
            row_count = export_job.get("row_count") if isinstance(export_job, dict) else None
            if row_count is None and isinstance(export_job, dict):
                result_obj = export_job.get("result")
                if isinstance(result_obj, dict):
                    row_count = result_obj.get("row_count")
            if row_count is None:
                row_count = main.get("row_count")
            output["row_count"] = row_count
            fallback = self.root / "exports"
            if self._session_id():
                fallback /= self._session_id()
            if export_dir:
                export_dir = checked_path("RUBIK_EXPORT_DIR", export_dir)
            # An invalid requested folder falls back to the bridge-owned
            # session directory.  ``checked_path`` intentionally returns
            # ``None`` instead of raising for a Windows path-limit violation.
            folders = [export_dir, fallback] if export_dir is not None else [fallback]
            for folder in folders:
                created = False
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    for _ in range(8):
                        path = folder / export_filename(row.get("name", "数据"))
                        try:
                            with path.open("xb") as out:
                                created = True
                                with self.http.stream("GET", self.url + url + "/download",
                                                      headers=self.headers) as response:
                                    response.raise_for_status()
                                    for chunk in response.iter_bytes():
                                        out.write(chunk)
                            output["csv"] = str(path)
                            break
                        except FileExistsError:
                            created = False
                    else:
                        raise FileExistsError("export filename collision")
                    if output.get("csv"):
                        break
                except (OSError, ValueError):
                    if created:
                        path.unlink(missing_ok=True)
                    if folder == fallback:
                        raise
                except Exception:
                    if created:
                        path.unlink(missing_ok=True)
                    raise
        return output

    def _record_history(self, question, row, output, *, call=None, error=None):
        """Append one terminal ask outcome to the bounded session JSONL log."""
        sid = self._session_id()
        if not sid or sid in getattr(self, "deleting_sessions", set()):
            return
        # A disconnected/cancelled Call takes precedence over a generic error.
        cancelled = bool(getattr(call, "cancelled", False))
        status = output.get("status") if isinstance(output, dict) else None
        if cancelled or status == "cancelled":
            status = "cancelled"
        elif "clarification" in output:
            status = "clarify"
        elif error or output.get("error_code") or status not in (None, "ok"):
            status = "error"
        else:
            status = "ok"
        row = row or {}
        answer = output.get("answer") or output.get("clarification")
        err = (output.get("error_code") or output.get("status")) if status == "error" else None
        record = {
            "run_id": output.get("run_id") if isinstance(output, dict) else None,
            "timestamp": time.time(), "question": question,
            "source_id": row.get("source_id") or row.get("engine_id") or row.get("source"),
            "source_name": row.get("name"), "scope": row.get("scope", "session"),
            "scope_id": row.get("scope_id"), "status": status,
            "sql": output.get("sql") if isinstance(output, dict) else None,
            "row_count": output.get("row_count") if isinstance(output, dict) else None,
            "duration_ms": output.get("duration_ms") if isinstance(output, dict) else None,
            "csv_path": output.get("csv") if isinstance(output, dict) else None,
            "answer_preview": str(answer or "")[:300], "error": err,
        }
        root = Path(self.root) / "history"
        path = root / (str(sid) + ".jsonl")
        try:
            root.mkdir(parents=True, exist_ok=True)
            lock = self._session_lock(sid)
            with lock:
                # Session deletion can race a finishing ask.  Check identity
                # under the bridge mutex before writing a new terminal record.
                with self.mutex:
                    active = self.state.get("sessions", {}).get(sid)
                    if active is not self._active_session() or active.get("deleting") or sid in getattr(self, "deleting_sessions", set()):
                        return
                records = []
                if path.exists():
                    try:
                        records = [json.loads(line) for line in path.read_text("utf8").splitlines() if line.strip()]
                    except (OSError, ValueError):
                        records = []
                records.append(record)
                if len(records) > 500:
                    records = records[-500:]
                    tmp = path.with_name("." + path.name + ".tmp")
                    tmp.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), "utf8")
                    os.replace(tmp, path)
                else:
                    with path.open("a", encoding="utf8") as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            # History must never make a successful answer fail.  The next
            # answer retries writing the bounded log.
            return
