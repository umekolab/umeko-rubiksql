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
import hashlib
import hmac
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

    def _knowledge_owners(self):
        session = self._active_session()
        if not session:
            return []
        owners = [("session", session["session_id"], 3)]
        for entry in session.get("read_scopes", []):
            if isinstance(entry, str):
                entry = dict(kind="global" if entry == "global" else "project", id=entry)
            kind = entry.get("kind")
            if kind in ("global", "project"):
                owners.append((kind, entry["id"], 1 if kind == "global" else 2))
        return owners

    def _visible_document_rows(self):
        if not (self.root / "knowledge.sqlite3").is_file():
            return []
        from knowledge_store import list_documents
        return [dict(doc, is_document=True, ready=True, scope=kind, scope_id=owner,
                     name=doc["display_name"], engine_id=None, source_id=None)
                for kind, owner, _ in self._knowledge_owners()
                for doc in list_documents(self.root, kind, owner)]

    def _document_bindings(self, *, row=None, sql_source=None):
        docs = self._visible_document_rows()
        if row and row.get("is_document"):
            docs = [d for d in docs if d.get("container_id") == row.get("container_id") and
                    d.get("collection_id") == row.get("collection_id")]
        elif sql_source is not None:
            docs = [d for d in docs if d.get("logical_source_id") in (None, sql_source)]
        bindings = {}
        for doc in docs:
            cid, col = doc.get("container_id"), doc.get("collection_id")
            if not cid or not col:
                continue
            item = bindings.setdefault(cid, {"container_id": cid, "collection_ids": [], "revision": doc.get("container_revision", 1)})
            if col not in item["collection_ids"]:
                item["collection_ids"].append(col)
            item["revision"] = max(item.get("revision", 1), doc.get("container_revision", 1))
        for item in bindings.values():
            item["collection_ids"].sort()
        return sorted(bindings.values(), key=lambda item: item["container_id"])

    def _authorized_bindings(self, requested, *, row=None, sql_source=None):
        permitted = self._document_bindings(row=row, sql_source=sql_source)
        if not requested:
            return permitted
        allowed = {str(item.get("container_id")): set(item.get("collection_ids") or ())
                   for item in permitted}
        result = []
        for item in requested:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("container_id") or "")
            if cid not in allowed:
                continue
            cols = [c for c in item.get("collection_ids", ()) if c in allowed[cid]]
            if not cols:
                continue
            result.append({"container_id": cid, "collection_ids": cols,
                           "revision": item.get("revision", next((x.get("revision", 1) for x in permitted if str(x.get("container_id")) == cid), 1))})
        return result

    def _validate_run_snapshot(self, descriptor):
        if not isinstance(descriptor, dict):
            return True
        expected_session = descriptor.get("session_key") or descriptor.get("session_id")
        if expected_session and expected_session != self._session_id():
            return False
        if descriptor.get("mode"):
            logical = descriptor.get("source_id")
            bindings = self._document_bindings(sql_source=logical or "__documents__")
            if bindings != descriptor.get("document_bindings", []):
                return False
            current = self._resolved_rules({"source_id": logical})
            revisions = [{"id": rule["id"], "revision": rule["revision"]} for rule in current]
            if revisions != descriptor.get("rule_revisions", []):
                return False
        return True

    def _resolved_rules(self, row):
        """Select rules only from the caller and its registered read scopes."""
        if not (self.root / "knowledge.sqlite3").is_file():
            return []
        from knowledge_store import list_rules
        owners = self._knowledge_owners()
        selected = {row.get("logical_source_id") or row.get("source_id")}
        result = []
        for kind, oid, rank in owners:
            if not oid:
                continue
            values = list_rules(self.root, kind, oid)
            for item in values:
                if not item.get("enabled", 1):
                    continue
                target = item.get("logical_source_id")
                if target is not None and target not in selected:
                    continue
                item = dict(item)
                item.update(scope=kind, scope_id=oid, _owner_rank=rank,
                            _specificity=1 if target else 0)
                result.append(item)
        # A keyed rule has one effective winner.  Target-specific rules have
        # priority over scope-wide rules, then session/project/global.
        winners = {}
        unkeyed = []
        for item in result:
            key = item.get("rule_key")
            if not key:
                unkeyed.append(item)
                continue
            old = winners.get(key)
            if old is None or (item["_specificity"], item["_owner_rank"]) > (old["_specificity"], old["_owner_rank"]):
                winners[key] = item
        final = unkeyed + list(winners.values())
        for item in final:
            item.pop("_owner_rank", None)
            item.pop("_specificity", None)
            item.pop("triggers_json", None)
        return final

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
                if descriptor.get("mode") == "documents":
                    bindings = descriptor.get("document_bindings") or []
                    for item in bindings:
                        if not isinstance(item, dict):
                            continue
                        match = next((r for r in self._visible_document_rows()
                                      if r.get("container_id") == item.get("container_id") and
                                      (not item.get("collection_ids") or r.get("collection_id") in item.get("collection_ids")) and
                                      r.get("ready")), None)
                        if match:
                            match["document_bindings"] = bindings
                            return match, None
                    return None, None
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
            export_dir=None, mode=None, document_bindings=None, run_rules=None,
            session_key=None):
        from rubik import START_ERROR, CLARIFY_ERROR, SOURCE_ERROR, ASK_ERROR
        started = time.perf_counter()
        self.started.wait()
        self.available.wait()
        row = sid = None
        output = {}
        with self.mutex:
            if self.failed or self.closing.is_set():
                output = dict(status=START_ERROR)
            else:
                descriptor = self.state.get("runs", {}).get(run_id) if run_id else None
                invalid_snapshot = bool(run_id and isinstance(descriptor, dict) and not self._validate_run_snapshot(descriptor))
                row, ambiguity = (None, None) if invalid_snapshot else self._resolve_row(source, scope=scope, run_id=run_id)
                if invalid_snapshot:
                    output = dict(status=CLARIFY_ERROR, error_code="snapshot_changed")
                elif (source is None and not run_id
                      and not any(self._state(r) != "failed" for r in self._find_visible(scope=scope))
                      and (general := [d for d in self._visible_document_rows() if not d["logical_source_id"]])):
                    row = general[0]
                    mode = "documents"
                elif ambiguity:
                    output = dict(status=SOURCE_ERROR, **ambiguity)
                elif row is None:
                    output = dict(status=CLARIFY_ERROR if run_id else SOURCE_ERROR)
                if row is not None and not output:
                    if row.get("is_document"):
                        mode = mode or "documents"
                    elif mode is None and self._document_bindings(sql_source=row.get("source_id")):
                        mode = "mixed"
                    if mode == "documents":
                        row = dict(row)
                        # A document-only run can search every visible
                        # scope-wide collection.  The selected document is
                        # only a routing anchor, never an access narrowing.
                        row["document_bindings"] = self._authorized_bindings(document_bindings, sql_source="__documents__")
                    elif mode == "mixed":
                        row = dict(row)
                        row["document_bindings"] = self._authorized_bindings(
                            document_bindings,
                            sql_source=row.get("logical_source_id") or row.get("source_id") or row.get("engine_id"))
                    if row.get("is_document"):
                        row["ready"] = True
                if row is not None and not output and (row.get("is_document") or row.get("ready")):
                    if row.get("is_document"):
                        sid = None
                    elif not row.get("engine_id"):
                        output = dict(status=SOURCE_ERROR)
                    else:
                        sid = row["engine_id"]
                    if output:
                        pass
                    elif sid is not None:
                        self.pins[sid] = self.pins.get(sid, 0) + 1
                elif row is not None and not output:
                    output = dict(data=row["name"], status=self.line(row))
        if sid or (row and row.get("is_document")):
            relay = self.relay
            try:
                if relay is not None:
                    proc = relay.query_activity(1)
                    if mode in ("documents", "mixed") or proc is None or proc.poll() is not None:
                        self.http.get(relay.embed_endpoint() + "/models",
                                      headers={"Authorization": "Bearer " + relay.embed_token},
                                      timeout=15).raise_for_status()
                output = self.run_question(question, row, run_id, export_dir or folder, call,
                                           mode=mode, document_bindings=document_bindings,
                                           run_rules=run_rules, session_key=session_key)
            except InterruptedError:
                output = dict(status="cancelled")
            except Exception as exc:
                print("run failed", type(exc).__name__, file=sys.stderr)
                output = dict(status=ASK_ERROR)
            finally:
                if relay is not None:
                    relay.query_activity(-1)
                with self.mutex:
                    if sid in self.pins:
                        self.pins[sid] -= 1
                        if not self.pins[sid]:
                            del self.pins[sid]
        elif row is not None and not output:
            try:
                output = self.run_question(question, row, run_id, export_dir or folder, call,
                                           mode=mode, document_bindings=document_bindings,
                                           run_rules=run_rules, session_key=session_key)
            except InterruptedError:
                output = dict(status="cancelled")
            except Exception:
                output = dict(status=ASK_ERROR)
        output["duration_ms"] = int((time.perf_counter() - started) * 1000)
        if mode is not None:
            output.setdefault("mode", mode)
        output.setdefault("row_count", None)
        if row:
            for key in ("source_id", "scope", "scope_id"):
                output.setdefault(key, row.get(key))
        self._record_history(question, row, output, call=call)
        return output

    def run_question(self, question, row, run_id, export_dir=None, call=None, *, mode=None,
                     document_bindings=None, run_rules=None, session_key=None):
        from rubik import CLARIFY_ERROR, export_filename, checked_path
        started = time.perf_counter()
        if call:
            call.update(self)
        sid = row.get("engine_id") or row.get("source_id") or row.get("source")
        mode = mode or ("documents" if row.get("is_document") else "tables")
        bindings = document_bindings or row.get("document_bindings") or []
        bindings = self._authorized_bindings(
            bindings, sql_source="__documents__" if mode == "documents" else
            (row.get("logical_source_id") or row.get("source_id") or sid))
        if mode == "documents" and not bindings:
            bindings = self._document_bindings(sql_source="__documents__")
        if run_rules is None:
            run_rules = self._resolved_rules(row)
        active_model = self.active_chat_model_id()
        chat_model_id = active_model
        if not chat_model_id and not self.strict_source_chat_model:
            # Legacy standalone callers persisted the model on the source row.
            chat_model_id = row.get("chat_model_id") or self.chat_model_id
        if self.strict_source_chat_model and not chat_model_id:
            raise RuntimeError("source chat model is not rebound")
        session = self._active_session()
        session_project = (session or {}).get("project_id") if isinstance(session, dict) else None
        if not session_project and self._session_id():
            session_project = self.owner_project("session", self._session_id())
        if export_dir is None and isinstance(session, dict):
            export_dir = session.get("export_dir")
        project_id = session_project or self.state.get("project")
        cross_scope = row.get("scope", "session") != "session"
        owner_secret = str(self.state.get("secret", "")).encode("utf8")
        owner_key = hmac.new(owner_secret, b"umeko-desktop-owner-v1", hashlib.sha256).hexdigest()[:16]
        if run_id:
            body = dict(resume_run_id=run_id, answer={"text": question}, chat_model_id=chat_model_id,
                        session_key=session_key or self._session_id(), document_bindings=bindings,
                        run_rules=run_rules or [])
        else:
            body = dict(question=question, source_ids=[] if mode == "documents" else [sid],
                        project_id=project_id, chat_model_id=chat_model_id,
                        allow_cross_project_sources=bool(cross_scope), mode=mode,
                        document_bindings=bindings, run_rules=run_rules or [],
                        session_key=session_key or self._session_id(), owner_key=owner_key,
                        rule_proposals=True)
        try:
            rid = self.api("/runs", body)["run_id"]
        except Exception as exc:
            response = getattr(exc, "response", None)
            if run_id and response is not None and response.status_code in (400, 404, 409, 410, 422):
                return dict(status=CLARIFY_ERROR, error_code="snapshot_changed")
            raise
        descriptor = {"source": row.get("source") or sid, "engine_id": sid,
                      "scope": row.get("scope", "session"), "scope_id": row.get("scope_id"),
                      "source_id": row.get("source_id"), "session_id": self._session_id(),
                      "source_ids": [row.get("source_id")] if sid else [], "engine_ids": [sid] if sid else [],
                      "mode": mode, "session_key": session_key or self._session_id(),
                      "document_bindings": bindings,
                      "rule_revisions": [{"id": r.get("id"), "revision": r.get("revision")}
                                         for r in (run_rules or []) if isinstance(r, dict)]}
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
                      scope_id=row.get("scope_id"), duration_ms=duration,
                      mode=mode, answer=None, sql=None, csv=None,
                      used_sources=[], citations=[], applied_rules=[])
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
        output.update(answer=result.get("answer_markdown"), sql=None, csv=None,
                      mode=mode, used_sources=result.get("used_sources", []),
                      citations=result.get("citations", []), applied_rules=result.get("applied_rules", []),
                      rule_proposal=result.get("rule_proposal"), description_proposal=result.get("description_proposal"))
        if main and mode != "documents":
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
        if isinstance(output, dict):
            for key in ("mode", "used_sources", "citations", "applied_rules", "rule_proposal", "description_proposal"):
                if key in output:
                    record[key] = output[key]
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
