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

    def _visible_document_rows(self, scope=None):
        if not (self.root / "knowledge.sqlite3").is_file():
            return []
        from knowledge_store import list_documents
        return [dict(doc, is_document=True, ready=True, scope=kind, scope_id=owner,
                     name=doc["display_name"], engine_id=None, source_id=None)
                for kind, owner, _ in self._knowledge_owners() if not scope or kind == scope
                for doc in list_documents(self.root, kind, owner)]

    def _document_bindings(self, *, row=None, sql_source=None, scope=None):
        docs = self._visible_document_rows(scope)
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

    @staticmethod
    def _merge_document_bindings(bindings):
        merged = {}
        for item in bindings:
            key = item["container_id"]
            group = merged.setdefault(key, dict(container_id=key, collection_ids=set(), revision=1))
            group["collection_ids"].update(item.get("collection_ids", ()))
            group["revision"] = max(group["revision"], item.get("revision", 1))
        return [dict(merged[key], collection_ids=sorted(merged[key]["collection_ids"]))
                for key in sorted(merged)]

    def _authorized_bindings(self, requested, *, row=None, sql_source=None, scope=None,
                             permitted=None):
        permitted = permitted if permitted is not None else self._document_bindings(
            row=row, sql_source=sql_source, scope=scope)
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
        return self._merge_document_bindings(result)

    def _validate_run_snapshot(self, descriptor):
        if not isinstance(descriptor, dict):
            return True
        expected_session = descriptor.get("session_key") or descriptor.get("session_id")
        if expected_session and expected_session != self._session_id():
            return False
        if descriptor.get("mode"):
            logical = descriptor.get("source_id")
            source_snaps = [s for s in (descriptor.get("sources") or [])
                            if isinstance(s, dict) and s.get("engine_id")]
            if descriptor["mode"] == "tables":
                bindings = []
            elif len(source_snaps) > 1:
                visible = self._find_visible(scope=descriptor.get("requested_scope"))
                allowed = []
                for snap in source_snaps:
                    allowed.extend(self._document_bindings(
                        sql_source=snap.get("source_id") or snap.get("engine_id"),
                        scope=descriptor.get("requested_scope")))
                if descriptor["mode"] == "mixed":
                    allowed.extend(self._document_bindings(sql_source="__documents__",
                                                           scope=descriptor.get("requested_scope")))
                bindings = self._merge_document_bindings(allowed)
            else:
                bindings = self._document_bindings(sql_source=logical or "__documents__",
                                                   scope=descriptor.get("requested_scope"))
            if bindings != descriptor.get("document_bindings", []):
                return False
            if source_snaps:
                visible = self._find_visible(scope=descriptor.get("requested_scope"))
                for snap in source_snaps:
                    if not any(r.get("source_id") == snap.get("source_id") and
                               r.get("engine_id") == snap.get("engine_id") and
                               r.get("scope") == snap.get("scope") and
                               r.get("scope_id") == snap.get("scope_id") and
                               r.get("ready") for r in visible):
                        return False
                current = self._resolved_rules_for_rows([r for r in visible
                    if any(r.get("source_id") == s.get("source_id") and
                          r.get("engine_id") == s.get("engine_id") for s in source_snaps)])
            else:
                current = self._resolved_rules({"source_id": logical})
            revisions = [{"id": rule["id"], "revision": rule["revision"]} for rule in current]
            if revisions != descriptor.get("rule_revisions", []):
                return False
            current_desc = []
            if source_snaps:
                selected = {s.get("source_id") for s in source_snaps}
                current_desc = self._resolved_descriptions_for_rows(
                    [r for r in visible if r.get("source_id") in selected])
            expected_desc = descriptor.get("description_revisions", {}) or {}
            actual_desc = {str(item.get("id")): item.get("revision") for item in current_desc
                           if item.get("id")}
            overlays = self._overlays([r for r in visible if r.get("source_id") in selected]
                                      if source_snaps else [])
            if any(overlays[k] != descriptor.get(k, {}) for k in ("synonym_revisions", "example_revisions")):
                return False
            if actual_desc != expected_desc:
                return False
        return True

    def _resolved_rules(self, row, *, selected=None):
        """Select rules only from the caller and its registered read scopes."""
        if not (self.root / "knowledge.sqlite3").is_file():
            return []
        from knowledge_store import list_rules
        owners = self._knowledge_owners()
        multi = selected is not None
        if not multi:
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
            if multi:
                key = (item.get("logical_source_id") or "__scope__", key)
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

    def _resolve_many(self, source=None, sources=None, selection=None, *, scope=None,
                      run_id=None):
        """Resolve a v0.4 source selection without dropping an entry.

        The returned rows are detached snapshots.  A logical source may have
        more than one visible representation during a blue/green swap, so
        deduplication is by logical source id first and by engine id later.
        """
        if source is not None and (sources is not None or selection is not None):
            return [], {"error_code": "invalid_selection"}
        if sources is not None and selection is not None:
            return [], {"error_code": "invalid_selection"}
        if sources is not None and not isinstance(sources, list):
            return [], {"error_code": "invalid_selection"}
        if sources == []:
            return [], {"error_code": "invalid_selection"}
        if selection is not None and selection != "all_ready":
            return [], {"error_code": "invalid_selection"}

        # A clarification resumes the exact immutable set captured by the
        # original run.  Validation happens before this helper is called.
        descriptor = self.state.get("runs", {}).get(run_id) if run_id else None
        if isinstance(descriptor, dict) and descriptor.get("sources"):
            # Document-only runs have no engine source to re-resolve.  Keep
            # their legacy binding-based resume path below.
            if not any(isinstance(item, dict) and item.get("engine_id")
                       for item in descriptor.get("sources", [])):
                item, ambiguity = self._resolve_row(source, scope=scope, run_id=run_id)
                return ([] if item is None else [item]), ambiguity
            rows = []
            visible = self._find_visible(scope=scope)
            for snap in descriptor["sources"]:
                if not isinstance(snap, dict):
                    return [], {"error_code": "snapshot_changed"}
                matches = [r for r in visible
                           if r.get("source_id") == snap.get("source_id")
                           and r.get("engine_id") == snap.get("engine_id")
                           and r.get("scope") == snap.get("scope")
                           and r.get("scope_id") == snap.get("scope_id")]
                if len(matches) != 1 or not matches[0].get("ready"):
                    return [], {"error_code": "snapshot_changed"}
                rows.append(matches[0])
            return rows, None

        if sources is not None:
            rows = []
            seen = set()
            for value in sources:
                if not isinstance(value, str) or not value:
                    return [], {"error_code": "invalid_selection"}
                item, ambiguity = self._resolve_row(value, scope=scope)
                if ambiguity:
                    return [], ambiguity
                if item is None:
                    return [], {"error_code": "source_not_found", "source": value}
                logical = item.get("source_id") or item.get("engine_id") or item.get("source")
                if logical in seen:
                    continue
                seen.add(logical)
                rows.append(item)
        elif selection == "all_ready":
            rows = [r for r in self._find_visible(scope=scope)
                    if not r.get("is_document") and r.get("ready") and not r.get("error")]
            # Keep the order in which sources are exposed, while preventing a
            # blue/green duplicate from consuming the source budget twice.
            unique, seen = [], set()
            for item in rows:
                logical = item.get("source_id") or item.get("engine_id")
                if logical not in seen:
                    seen.add(logical)
                    unique.append(item)
            rows = unique
            table_count = sum(len(r.get("tables") or ()) for r in rows)
            if len(rows) > 8 or table_count > 200:
                return [], {"error_code": "too_many_sources", "source_count": len(rows),
                            "table_count": table_count, "max_sources": 8,
                            "max_tables": 200}
        else:
            item, ambiguity = self._resolve_row(source, scope=scope, run_id=run_id)
            if ambiguity:
                return [], ambiguity
            rows = [] if item is None else [item]

        if not rows:
            return [], None
        for item in rows:
            if item.get("is_document"):
                continue
            if (source is not None or sources is not None) and not item.get("ready"):
                return [], {"error_code": "source_not_ready", "source": item.get("source_id")}
        return [dict(item) for item in rows], None

    def _resolved_rules_for_rows(self, rows):
        if len(rows) == 1:
            return self._resolved_rules(rows[0])
        return self._resolved_rules({}, selected={r.get("source_id") for r in rows})

    def _overlays(self, rows):
        from knowledge_store import list_synonyms, list_examples
        physical = {r["source_id"]: r["engine_id"] for r in rows
                    if r.get("engine_id") and r.get("source_id")}
        result = {}
        for key, reader in (("synonym", list_synonyms), ("example", list_examples)):
            items = []
            for kind, owner, _ in self._knowledge_owners() if physical else ():
                for item in reader(self.root, kind, owner, enabled=True):
                    logical = item.get("logical_source_id")
                    if logical and logical not in physical:
                        continue
                    if key == "example" and not item.get("verified_by_user"):
                        continue
                    items.append(dict(item, source_id=physical.get(logical)))
            result["run_" + key + "s"] = items
            result[key + "_revisions"] = {item["id"]: item["revision"] for item in items}
        return result

    def _resolved_descriptions_for_rows(self, rows):
        try:
            from knowledge_store import list_descriptions
        except ImportError:
            return []
        result = []
        owners = self._knowledge_owners()
        selected = {r.get("source_id") or r.get("engine_id") for r in rows}
        physical = {r.get("source_id") or r.get("engine_id"): r.get("engine_id") for r in rows}
        for kind, owner, rank in owners:
            for item in list_descriptions(self.root, kind, owner):
                if not item.get("enabled", 1):
                    continue
                logical = item.get("logical_source_id")
                if logical not in selected:
                    continue
                value = dict(item)
                # Keep both identities.  Bridge ownership uses logical IDs,
                # while the engine workspace is keyed by its physical ID.
                value.setdefault("source_id", physical.get(logical))
                value["_owner_rank"] = rank
                result.append(value)
        # More specific owner wins for the same source/table/column.
        winners = {}
        for item in result:
            key = (item.get("logical_source_id"), item.get("table_name"), item.get("column_name") or "")
            old = winners.get(key)
            if old is None or item.get("_owner_rank", 0) > old.get("_owner_rank", 0):
                winners[key] = item
        for item in winners.values():
            item.pop("_owner_rank", None)
        result = [item for item in winners.values()
                  if not (item.get("projection_state") == "unmatched_column" and
                       (item.get("projection") or {}).get("engine_id") == item["source_id"])]
        # A rebuilt engine can still contain descriptions that were removed
        # from the canonical store.  Emit explicit empty overlays for those
        # baked entries so a delete clears the old E1 metadata on every run.
        present = {(item.get("logical_source_id"), item.get("table_name"),
                    item.get("column_name") or "") for item in result}
        for row in rows:
            logical = row.get("source_id") or row.get("engine_id")
            physical_id = row.get("engine_id")
            baked = row.get("baked_descriptions") or []
            if not isinstance(baked, list):
                continue
            for old in baked:
                if not isinstance(old, dict):
                    continue
                table = old.get("table_name") or old.get("table")
                column = old.get("column_name") or old.get("column") or ""
                key = (logical, table, column)
                if not table or key in present:
                    continue
                result.append({"id": old.get("id") or
                               "baked_description_%s_%s" % (table, column),
                               "revision": old.get("revision", 0),
                               "logical_source_id": logical,
                               "source_id": physical_id,
                               "table_name": table, "column_name": column,
                               "content": "", "enabled": False,
                               "origin": "run_tombstone"})
                present.add(key)
        for item in result:
            item.setdefault("source_id", physical.get(item.get("logical_source_id")))
        return result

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
            session_key=None, sources=None, selection=None, request_id=None, choice=None,
            delivery=None):
        from rubik import START_ERROR, CLARIFY_ERROR, SOURCE_ERROR, ASK_ERROR
        started = time.perf_counter()
        self.started.wait()
        self.available.wait()
        row = sid = None
        rows = []
        pinned = []
        descriptor = None
        resolved_bindings = document_bindings
        resolved_rules = run_rules
        resolved_descriptions = None
        output = {}
        with self.mutex:
            if self.failed or self.closing.is_set():
                output = dict(status=START_ERROR)
            else:
                descriptor = self.state.get("runs", {}).get(run_id) if run_id else None
                if isinstance(descriptor, dict) and scope is None:
                    scope = descriptor.get("requested_scope")
                if isinstance(descriptor, dict):
                    mode = mode or descriptor.get("mode")
                invalid_snapshot = bool(run_id and isinstance(descriptor, dict) and (
                    scope != descriptor.get("requested_scope") or not self._validate_run_snapshot(descriptor)))
                rows, ambiguity = ([], None) if invalid_snapshot else self._resolve_many(
                    source, sources, selection, scope=scope, run_id=run_id)
                if invalid_snapshot:
                    output = dict(status=CLARIFY_ERROR, error_code="snapshot_changed")
                elif (mode != "tables" and source is None and sources is None and selection is None and not run_id
                      and not any(r.get("ready") for r in self._find_visible(scope=scope))
                      and (general := [d for d in self._visible_document_rows(scope) if not d["logical_source_id"]])):
                    rows = [general[0]]
                    mode = "documents"
                elif ambiguity:
                    code = ambiguity.get("error_code")
                    if code == "invalid_selection":
                        output = dict(status=SOURCE_ERROR, **ambiguity)
                    elif code == "snapshot_changed":
                        output = dict(status=CLARIFY_ERROR, **ambiguity)
                    else:
                        output = dict(status=SOURCE_ERROR, **ambiguity)
                elif not rows:
                    output = dict(status=CLARIFY_ERROR if run_id else SOURCE_ERROR)
                if rows and not output:
                    row = rows[0]
                    if row.get("is_document"):
                        mode = mode or "documents"
                    elif mode is None:
                        has_docs = any(self._document_bindings(
                            sql_source=selected.get("source_id") or selected.get("engine_id"),
                            scope=scope) for selected in rows)
                        if has_docs:
                            mode = "mixed"
                    rows = [dict(r, requested_scope=scope) for r in rows]
                    row = rows[0]
                    # Snapshot all knowledge inputs while the same mutex also
                    # protects source visibility and blue-green swaps.
                    if resolved_rules is None:
                        resolved_rules = self._resolved_rules_for_rows(rows)
                    if mode in ("documents", "mixed"):
                        if len(rows) > 1:
                            allowed = []
                            for selected in rows:
                                allowed.extend(self._document_bindings(
                                    sql_source=selected.get("source_id") or selected.get("engine_id"),
                                    scope=scope))
                            if mode == "mixed":
                                allowed.extend(self._document_bindings(sql_source="__documents__", scope=scope))
                            merged = self._merge_document_bindings(allowed)
                            resolved_bindings = self._authorized_bindings(
                                document_bindings or merged,
                                sql_source="__documents__", scope=scope,
                                permitted=merged)
                        else:
                            resolved_bindings = self._authorized_bindings(
                                document_bindings,
                                sql_source="__documents__" if mode == "documents" else
                                (row.get("source_id") or row.get("engine_id")), scope=scope)
                    resolved_descriptions = self._resolved_descriptions_for_rows(rows)
                    overlays = self._overlays(rows)
                if rows and not output and (row.get("is_document") or all(r.get("ready") for r in rows)):
                    for item in rows:
                        eid = item.get("engine_id")
                        if eid and eid not in pinned:
                            pinned.append(eid)
                            self.pins[eid] = self.pins.get(eid, 0) + 1
                    sid = pinned[0] if pinned else None
                elif rows and not output:
                    output = dict(data=row["name"], status=self.line(row))
        if rows and not output:
            relay = self.relay
            try:
                if relay is not None:
                    proc = relay.query_activity(1)
                    if mode in ("documents", "mixed") or proc is None or proc.poll() is not None:
                        self.http.get(relay.embed_endpoint() + "/models",
                                      headers={"Authorization": "Bearer " + relay.embed_token},
                                      timeout=15).raise_for_status()
                question_kwargs = dict(mode=mode, document_bindings=resolved_bindings,
                                       run_rules=resolved_rules, session_key=session_key)
                # Keep the pre-E6 call shape for single-source callers and
                # test doubles.  New fields are needed only for multi-source
                # or non-empty description overlays.
                if len(rows) > 1:
                    question_kwargs["selected_rows"] = rows
                row = dict(row, _overlays=overlays, _request_id=request_id, _choice=choice, _delivery=delivery,
                           _run_snapshot=(resolved_bindings or [], resolved_descriptions))
                output = self.run_question(question, row, run_id, export_dir or folder, call,
                                           **question_kwargs)
            except InterruptedError:
                output = dict(status="cancelled")
            except Exception as exc:
                print("run failed", type(exc).__name__, file=sys.stderr)
                output = dict(status=ASK_ERROR)
            finally:
                if relay is not None:
                    relay.query_activity(-1)
                with self.mutex:
                    for eid in pinned:
                        if eid in self.pins:
                            self.pins[eid] -= 1
                            if not self.pins[eid]:
                                del self.pins[eid]
        output["duration_ms"] = int((time.perf_counter() - started) * 1000)
        if mode is not None:
            output.setdefault("mode", mode)
        output.setdefault("row_count", None)
        if row:
            for key in ("source_id", "scope", "scope_id"):
                output.setdefault(key, row.get(key))
            if len(rows) > 1:
                output.setdefault("source_ids", [r.get("source_id") for r in rows])
        pending_journal = output.pop("_journal", None)
        if run_id and not question and isinstance(descriptor, dict):
            question = descriptor.get("snapshot", {}).get("question") or choice or ""
        self._record_history(question, row, output, call=call)
        if pending_journal:
            pending_journal.follow(row, output)
        return output

    def run_question(self, question, row, run_id, export_dir=None, call=None, *, mode=None,
                     document_bindings=None, run_rules=None, session_key=None,
                     selected_rows=None, run_descriptions=None):
        from rubik import CLARIFY_ERROR
        started = time.perf_counter()
        if call:
            call.update(self)
        selected_rows = selected_rows or [row]
        sid = row.get("engine_id") or row.get("source_id") or row.get("source")
        physical_ids = []
        logical_ids = []
        for selected in selected_rows:
            eid = selected.get("engine_id")
            lid = selected.get("source_id") or eid or selected.get("source")
            if eid and eid not in physical_ids:
                physical_ids.append(eid)
            if lid and lid not in logical_ids:
                logical_ids.append(lid)
        mode = mode or ("documents" if row.get("is_document") else "tables")
        bindings = []
        if "_run_snapshot" in row:
            bindings, run_descriptions = row["_run_snapshot"]
        elif mode in ("documents", "mixed"):
            if len(selected_rows) > 1:
                allowed = []
                for selected in selected_rows:
                    allowed.extend(self._document_bindings(
                        sql_source=selected.get("source_id") or selected.get("engine_id"),
                        scope=row.get("requested_scope")))
                # General documents are valid for a mixed query, then merge
                # duplicate containers in canonical order.
                if mode == "mixed":
                    allowed.extend(self._document_bindings(sql_source="__documents__",
                                                           scope=row.get("requested_scope")))
                merged = self._merge_document_bindings(allowed)
                bindings = self._authorized_bindings(document_bindings or merged,
                                                     sql_source="__documents__",
                                                     scope=row.get("requested_scope"),
                                                     permitted=merged)
            else:
                bindings = self._authorized_bindings(
                    document_bindings or row.get("document_bindings"),
                    sql_source="__documents__" if mode == "documents" else
                    (row.get("logical_source_id") or row.get("source_id") or sid),
                    scope=row.get("requested_scope"))
        if run_rules is None:
            run_rules = self._resolved_rules_for_rows(selected_rows)
        if run_descriptions is None:
            run_descriptions = self._resolved_descriptions_for_rows(selected_rows)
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
            body = dict(resume_run_id=run_id, answer={k: v for k, v in
                        (("choice", row.get("_choice")), ("text", question)) if v}, chat_model_id=chat_model_id,
                        session_key=session_key or self._session_id(), document_bindings=bindings,
                        run_rules=run_rules or [], run_descriptions=run_descriptions or [],
                        description_revisions={str(r.get("id")): r.get("revision")
                                               for r in (run_descriptions or []) if r.get("id")})
        else:
            body = dict(question=question, source_ids=[] if mode == "documents" else physical_ids,
                        project_id=project_id, chat_model_id=chat_model_id,
                        allow_cross_project_sources=bool(cross_scope or len(selected_rows) > 1), mode=mode,
                        document_bindings=bindings, run_rules=run_rules or [],
                        run_descriptions=run_descriptions or [],
                        description_revisions={str(r.get("id")): r.get("revision")
                                               for r in (run_descriptions or []) if r.get("id")},
                        session_key=session_key or self._session_id(), owner_key=owner_key,
                        rule_proposals=True)
        overlays = row.get("_overlays") or self._overlays(selected_rows)
        body.update(overlays if run_id else {k: v for k, v in overlays.items() if v})
        try:
            rid = self.api("/runs", body)["run_id"]
        except Exception as exc:
            response = getattr(exc, "response", None)
            if run_id and response is not None and response.status_code in (400, 404, 409, 410, 422):
                return dict(status=CLARIFY_ERROR, error_code="snapshot_changed")
            raise
        descriptor = {"requested_scope": row.get("requested_scope"), "source": row.get("source") or sid, "engine_id": sid,
                      "scope": row.get("scope", "session"), "scope_id": row.get("scope_id"),
                      "source_id": row.get("source_id"), "session_id": self._session_id(),
                      "source_ids": logical_ids if sid else [], "engine_ids": physical_ids,
                      "sources": [{"source_id": r.get("source_id"), "engine_id": r.get("engine_id"),
                                   "scope": r.get("scope"), "scope_id": r.get("scope_id"),
                                   "name": r.get("name"), "knowledge_version": r.get("knowledge_version")}
                                  for r in selected_rows],
                      "mode": mode, "session_key": session_key or self._session_id(),
                      "document_bindings": bindings,
                      "rule_revisions": [{"id": r.get("id"), "revision": r.get("revision")}
                                         for r in (run_rules or []) if isinstance(r, dict)],
                      "run_descriptions": run_descriptions or [],
                      "description_revisions": {str(r.get("id")): r.get("revision")
                                                for r in (run_descriptions or [])
                                                if isinstance(r, dict) and r.get("id")}}
        from run_public import Journal, observer
        descriptor.update({k: overlays[k] for k in ("synonym_revisions", "example_revisions")})
        descriptor["chat_model_id"] = chat_model_id
        runs = self.state.setdefault("runs", {})
        parent = runs.get(run_id) if run_id else None
        previous = parent.get("snapshot") if isinstance(parent, dict) else None
        question = question or (previous or {}).get("question") or row.get("_choice") or ""
        journal = Journal(self, descriptor, rid, question, row.get("_request_id"),
                          row.get("_delivery") == "progressive", call)
        with self.mutex:
            if previous and previous["status"] == "suspended":
                previous.update(status="resumed", resumed_run_id=rid, clarification=None,
                                revision=previous["revision"] + 1)
            runs[rid] = descriptor
            for old_id in list(runs):
                if len(runs) <= 100:
                    break
                old = runs[old_id]
                snapshot = old.get("snapshot", {}) if isinstance(old, dict) else {}
                if (snapshot.get("status") in ("done", "failed", "cancelled", "resumed")
                        and not snapshot.get("auxiliary_pending")):
                    del runs[old_id]
            self.pending[rid] = time.monotonic() + 600
            self.persist()
        root = "/runs/" + rid
        try:
            if call:
                call.update(self, run=root)
            token = observer.set(journal)
            try:
                run = self.wait(root, ("done", "suspended", "cancelled"))
                journal.observe(run)
            finally:
                observer.reset(token)
        except InterruptedError:
            journal.observe({"status": "cancelled"})
            raise
        except RuntimeError as exc:
            if "cancel" in str(exc).lower() or bool(getattr(call, "cancelled", False)):
                journal.observe({"status": "cancelled"})
                return dict(data=row.get("name"), source=row.get("source") or sid,
                            run_id=rid, source_id=row.get("source_id") or sid,
                            scope=row.get("scope", "session"), scope_id=row.get("scope_id"),
                            status="cancelled", duration_ms=int((time.perf_counter() - started) * 1000))
            journal.observe({"status": "failed", "error": "查询失败"})
            raise
        except Exception:
            journal.observe({"status": "failed", "error": "无法读取查询结果"})
            raise
        duration = int((time.perf_counter() - started) * 1000)
        output = dict(data=row.get("name"), source=row.get("source") or sid, run_id=rid,
                      source_id=row.get("source_id") or sid, scope=row.get("scope", "session"),
                      scope_id=row.get("scope_id"), duration_ms=duration,
                      mode=mode, answer=None, sql=None, csv=None,
                      used_sources=[], citations=[], applied_rules=[], sql_frames=[])
        if len(selected_rows) > 1:
            output.update(data=", ".join(r["name"] for r in selected_rows), source_ids=logical_ids)
        snap = journal.snap
        output.update({k: v for k, v in snap.items() if k not in
                       ("status", "duration_ms", "question", "session_id", "export")})
        if run["status"] == "cancelled":
            return dict(output, status="cancelled")
        if run["status"] == "suspended":
            return dict(output, status="clarify")
        if output["sql_frames"]:
            output["source_ids"] = logical_ids
            physical = {r.get("source_id"): r.get("engine_id") for r in selected_rows}
            output["sql_frames"] = [dict(f, engine_id=physical.get(f["source_id"]))
                                    for f in snap["sql_frames"]]
        if snap["main_frame_id"] and not journal.progressive:
            self.export_frame_file(root, snap["main_frame_id"], row, export_dir, output, call)
            if output.get("csv"):
                from run_public import exported
                exported(self, descriptor, snap["main_frame_id"], output["csv"])
        output.setdefault("status", "ok")
        if snap["auxiliary_pending"]:
            output["_journal"] = journal
        return output

    def export_frame_file(self, root, fid, row, export_dir, output, call=None):
        from rubik import checked_path, export_filename
        main = dict(frame_id=fid, row_count=output.get("row_count"))
        if call:
            call.update(self)
        task = self.api(root + "/frames/" + main["frame_id"] + "/export", {})
        url = root + "/exports/" + task["export_id"]
        if call:
            call.update(self, export=url)
        export_job = self.wait(url, ("success", "cancelled"))
        if isinstance(export_job, dict) and export_job.get("status") == "cancelled":
            output["status"] = "cancelled"
            return output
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

    def _record_history(self, question, row, output, *, call=None, error=None, replace=False):
        """Append one terminal ask outcome to the bounded session JSONL log."""
        sid = self._session_id()
        if not sid or sid in getattr(self, "deleting_sessions", set()):
            return
        # A disconnected/cancelled Call takes precedence over a generic error.
        cancelled = bool(getattr(call, "cancelled", False))
        status = output.get("status") if isinstance(output, dict) else None
        if cancelled or status == "cancelled":
            status = "cancelled"
        elif output.get("clarification"):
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
            for key in ("request_id", "followups", "chart", "number_check", "warnings", "main_frame_id",
                        "revision", "auxiliary_pending", "clarification", "mode", "source_ids", "sql_frames", "used_sources", "citations", "applied_rules", "rule_proposal", "description_proposal"):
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
                if replace:
                    for i in reversed(range(len(records))):
                        if records[i].get("run_id") == record["run_id"]:
                            records[i] = dict(record, timestamp=records[i]["timestamp"])
                            break
                    else:
                        return
                else:
                    records.append(record)
                if replace or len(records) > 500:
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
