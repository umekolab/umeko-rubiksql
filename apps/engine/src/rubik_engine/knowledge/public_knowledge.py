"""Administrator-owned description changes, compiled before one atomic activation.

Public Table/Column descriptions and owner-free rules are writable here. Personal Rule rows are
exported under the owner store's lock and synchronized again before activation.
Failed intents never become inputs to a later ordinary rebuild.
"""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from uuid import UUID

from ..build_version import get_build_version
from ..errors import Conflict, EngineError, NotFound, Unprocessable, ValidationError
from ..ids import new_id
from ..storage.db import dumps, now_iso
from ..hb.chroma_persist import persist_small_collections
from ..hb.workspace import open_workspace
from .checkpoint import fingerprint
from .public_compile import MANIFEST, clone_product, compile_rows, paged_rows, read_manifest, target_key, schema_signatures
from rubiksql_hb.publication_storage import _verify_rows
from .versions import version_dir, workspace_id
from .public_rules import apply_rule, public_rule, rule_key, rule_value
from .safety import check_write, visible_items


class PublicKnowledge:
    def __init__(self, jobs):
        self.jobs = jobs
        self.db, self.catalog, self.workspaces = jobs.db, jobs.catalog, jobs.workspaces

    @staticmethod
    def _receipt_response(operation_id, error=None):
        return {"operation_id": operation_id, "state": "failed" if error else "receiving",
                "job_id": None, "active_version": None, "revision": None, "error": error}

    @staticmethod
    def _unchanged(request, current, revision):
        return {"operation_id": request["operation_id"], "state": "applied", "job_id": None,
                "active_version": current["active_version"], "revision": revision, "error": None}

    def recover_receipts(self):
        """没有发布任务的接收记录在重启后明确失败，不遗失原请求或假装仍在执行。"""
        error = {"code": "interrupted", "status": 503,
                 "message": "服务在保存前检查期间重启，本次修改未应用。输入已保留，请重新保存。"}
        for row in self.db.query("SELECT operation_id FROM public_knowledge_receipts WHERE response_json IS NULL "
                                 "AND operation_id NOT IN (SELECT operation_id FROM public_knowledge_changes)"):
            self.db.execute("UPDATE public_knowledge_receipts SET response_json=? WHERE operation_id=?",
                            (dumps(self._receipt_response(row[0], error)), row[0]))

    def _receive(self, source_id, request, kind, submit):
        """先持久接收，再做可能等待模型的检查；同 ID 重发不排队重复执行检查。"""
        operation_id = request["operation_id"]
        self.catalog.get_source(source_id)
        duplicate, legacy = False, False
        with self.db.tx() as cur:
            old = cur.execute("SELECT source_id,kind,request_json FROM public_knowledge_receipts WHERE operation_id=?",
                              (operation_id,)).fetchone()
            if old:
                if old[0] != source_id or old[1] != kind or not self._same_request(json.loads(old[2]), request):
                    raise Conflict("这个操作ID已用于不同修改", code="operation_conflict")
                duplicate = True
            elif cur.execute("SELECT 1 FROM public_knowledge_changes WHERE operation_id=?", (operation_id,)).fetchone():
                # 升级前已存在的操作仍使用原来的规范化请求比对，不能为不同请求占用旧 ID。
                legacy = True
            else:
                cur.execute("INSERT INTO public_knowledge_receipts(operation_id,source_id,kind,request_json,created_at) VALUES (?,?,?,?,?)",
                            (operation_id, source_id, kind, dumps(request), now_iso()))
        if duplicate:
            return self.operation(source_id, operation_id)
        if legacy:
            return submit()
        try:
            result = submit()
        except Exception as exc:
            error = ({"code": exc.code, "status": exc.status, "message": exc.message, "detail": exc.detail}
                     if isinstance(exc, EngineError) else
                     {"code": "internal_error", "status": 500, "message": "保存前检查失败，本次修改未应用。输入已保留，请稍后重新保存。"})
            self.db.execute("UPDATE public_knowledge_receipts SET response_json=? WHERE operation_id=?",
                            (dumps(self._receipt_response(operation_id, error)), operation_id))
            raise
        self.db.execute("UPDATE public_knowledge_receipts SET response_json=? WHERE operation_id=?", (dumps(result), operation_id))
        return result

    @staticmethod
    def _same_request(saved, request):
        return {key: value for key, value in saved.items() if key not in {"safety", "safety_changes"}} == request

    def _check_safety(self, source_id, request, item, exclude):
        safety = check_write(self.jobs.user_rules, None, [source_id], item, exclude_titles=exclude,
                             resolution=request.get("safety_resolution"), applicability=request.get("applicability"),
                             chat_model_id=request.get("chat_model_id"))
        request["safety"] = safety
        with self.jobs.user_rules.lease_scope():
            _, ws, _ = self.jobs.user_rules._active(source_id)
            by_title = {entry["title"]: entry for entry in visible_items(self.jobs.user_rules, ws, source_id, None)}
        changes = {}
        for entry in safety["replacements"]:
            changes[entry["title"]] = {**entry, "after": None if entry["kind"] == "rule" else ""}
        for entry in safety["applicability_updates"]:
            changes[entry["title"]] = {**by_title[entry["title"]], "after": entry["desc"]}
        request["safety_changes"] = list(changes.values())
        return safety["proposed_desc"]

    def revision(self, source_id):
        row = self.db.one("SELECT applied_public_revision FROM sources WHERE id=?", (source_id,))
        if row is None:
            raise NotFound("数据源不存在")
        return row[0]

    def entries(self, source_id):
        return {row["target"]: row["value"] for row in self.db.query("SELECT target,value FROM public_knowledge_entries WHERE source_id=?", (source_id,))
                if json.loads(row["target"])["kind"] != "rule"}

    def rule_entries(self, source_id):
        return {json.loads(row["target"])["title"]: json.loads(row["value"]) if row["value"] is not None else None
                for row in self.db.query("SELECT target,value FROM public_knowledge_entries WHERE source_id=?", (source_id,))
                if json.loads(row["target"])["kind"] == "rule"}

    def _saved_safety(self, source_id, target):
        row = self.db.one("SELECT request_json FROM public_knowledge_changes WHERE source_id=? AND target=? AND state='applied' ORDER BY revision DESC LIMIT 1",
                          (source_id, target))
        return json.loads(row[0]).get("safety") if row else None

    def rules(self, source_id):
        with self.jobs.user_rules.lock(source_id):
            source = self.catalog.get_source(source_id)
            version = source["active_version"]
            if not version:
                raise Unprocessable("知识库建成后可以维护公共规则", code="source_not_ready")
            ws, _ = self.workspaces.open(source_id, version, expected_dimension=None, lease=True)
            try:
                rows = ws.rows(ws.entities.Rule, {"db_id": {"$eq": source_id}})
                rules = [{key: row.get(key, [] if key == "triggers" else "database" if key == "scope" else "")
                          for key in ("title", "desc", "triggers", "scope", "example")} for row in rows if public_rule(row)]
                for row in rules:
                    row["safety"] = self._saved_safety(source_id, rule_key(row["title"]))
                busy = self.busy(source_id)
                return {"rules": sorted(rules, key=lambda row: row["title"]), "active_version": version,
                        "source_revision": self.revision(source_id), "editable": not busy, "busy_reason": busy}
            finally:
                self.workspaces.release(source_id, version)

    def submit_rule(self, source_id, request):
        request = copy.deepcopy(request)
        try:
            UUID(request["operation_id"])
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValidationError("operation_id 必须是有效 UUID") from exc
        title, action = request.get("title"), request.get("operation")
        if not isinstance(title, str) or not title.strip() or len(title) > 200 or "\x00" in title:
            raise ValidationError("规则名称必须非空且不超过200字")
        if action not in {"create", "update", "delete"}:
            raise ValidationError("公共规则仅支持新增、修改、删除")
        request["title"] = title = title.strip()
        request["value"] = rule_value(request.get("value")) if action != "delete" else None
        if not isinstance(request.get("actor"), str) or not request["actor"].strip() or len(request["actor"]) > 200:
            raise ValidationError("缺少管理操作人")
        if len(str(request.get("reason") or "")) > 2000:
            raise ValidationError("修改原因最多2000字")
        request["target"] = {"kind": "rule", "title": title}
        return self._receive(source_id, request, "rule", lambda: self._submit_rule(source_id, request))

    def _submit_rule(self, source_id, request):
        title, action = request["title"], request["operation"]
        with self.jobs._admission, self.jobs.user_rules.lock(source_id):
            old = self.db.one("SELECT source_id,request_json FROM public_knowledge_changes WHERE operation_id=?", (request["operation_id"],))
            if old:
                if old[0] != source_id or not self._same_request(json.loads(old[1]), request):
                    raise Conflict("这个操作ID已用于不同修改", code="operation_conflict")
                return self.operation(source_id, request["operation_id"])
            current = self.rules(source_id)
            if not current["editable"]:
                raise Conflict(current["busy_reason"], code="source_busy")
            for key in ("active_version", "source_revision"):
                if type(request.get("expected_" + key)) is not int or request["expected_" + key] != current[key]:
                    raise Conflict("公共知识已经更新，请刷新后再保存", code="knowledge_conflict")
            before = next((row for row in current["rules"] if row["title"] == title), None)
            if action == "create" and before:
                raise Conflict("同名公共规则已经存在", code="rule_exists")
            if action != "create" and before is None:
                raise NotFound("公共规则不存在")
            if action == "update" and all(before[key] == value for key, value in request["value"].items()):
                return self._unchanged(request, current, current["source_revision"])
            if self.jobs._queue is None:
                raise Unprocessable("知识维护任务尚未启动")
            ws, _ = self.workspaces.open(source_id, current["active_version"], expected_dimension=None, lease=True)
            try:
                matching = ws.rows(ws.entities.Rule, {"db_id": {"$eq": source_id}, "title": {"$eq": title}})
            finally:
                self.workspaces.release(source_id, current["active_version"])
            if any(not public_rule(row) for row in matching):
                raise ValidationError("此名称属于个人条目，不能作为公共规则修改")
            after = {"title": title, **request["value"], "tags": matching[0].get("tags", []) if matching else []} if request["value"] is not None else None
            if after is not None:
                after["desc"] = self._check_safety(source_id, request, {"kind": "rule", **after}, [title])
                if request["safety"]["status"] == "unchecked":
                    after["tags"] = [*(after.get("tags") or []), "safety:unchecked"]
            key, job_id, at = rule_key(title), new_id(), now_iso()
            with self.db.tx() as cur:
                revision = cur.execute("SELECT COALESCE(MAX(revision),0)+1 FROM public_knowledge_changes WHERE source_id=?", (source_id,)).fetchone()[0]
                cur.execute("INSERT INTO jobs(id,kind,target_id,status,message,created_at,triggered_by,engine_version) VALUES (?,?,?,'queued',?,?,'manual',?)",
                            (job_id, "public_knowledge", source_id, "正在等待更新公共规则", at, get_build_version()))
                cur.execute("INSERT INTO public_knowledge_changes(operation_id,source_id,revision,target,request_json,before_text,after_text,actor,created_at,state,job_id,target_signature) VALUES (?,?,?,?,?,?,?,?,?,'pending',?,?)",
                            (request["operation_id"], source_id, revision, key, dumps(request), dumps(before) if before else "", dumps(after) if after else "", request["actor"], at, job_id, fingerprint(["rule", title])))
            self.jobs.events.append(job_id, "info", {}, phase="queued", message="已提交公共规则修改")
            self.jobs._enqueue_job(job_id)
            return self.operation(source_id, request["operation_id"])

    def signatures(self, source_id):
        return {row[0]: row[1] for row in self.db.query("SELECT target,target_signature FROM public_knowledge_entries WHERE source_id=?", (source_id,))}

    def busy(self, source_id):
        row = self.db.one("SELECT id FROM jobs WHERE status IN ('queued','running','pausing','paused') AND "
                          "(kind='embedding_rebuild' OR (kind IN ('source_build','public_knowledge') AND target_id=?))", (source_id,))
        return "这个数据源正在更新知识库，请完成或取消当前任务后再保存" if row else None

    @staticmethod
    def target(value):
        kind, table, column = value.get("kind"), value.get("table"), value.get("column")
        if kind not in {"table", "column"} or not isinstance(table, str) or not table or len(table) > 2048:
            raise ValidationError("必须指定准确的表或字段目标")
        if kind == "column" and (not isinstance(column, str) or not column or len(column) > 1024):
            raise ValidationError("字段目标缺少准确列名")
        return {"kind": kind, "table": table, "column": column if kind == "column" else None}

    def _field_revision(self, source_id, key):
        row = self.db.one("SELECT revision FROM public_knowledge_entries WHERE source_id=? AND target=?", (source_id, key))
        return row[0] if row else 0

    def _row(self, ws, source_id, target):
        entity = ws.entities.Table if target["kind"] == "table" else ws.entities.Column
        where = {"db_id": {"$eq": source_id}, "name": {"$eq": target["table"] if target["kind"] == "table" else target["column"]}}
        if target["kind"] == "column":
            where["table_name"] = {"$eq": target["table"]}
        rows = ws.rows(entity, where)
        if len(rows) != 1:
            raise Unprocessable("这个表或字段已不在当前知识库中，请重新选择", code="description_target_missing")
        return rows[0]

    def read(self, source_id, target):
        target = self.target(target)
        with self.jobs.user_rules.lock(source_id):
            src = self.catalog.get_source(source_id)
            version = src["active_version"]
            if not version:
                raise Unprocessable("知识库建成后可以维护公共说明", code="source_not_ready")
            ws, _ = self.workspaces.open(source_id, version, expected_dimension=None, lease=True)
            try:
                row = self._row(ws, source_id, target)
                key = target_key(**target)
                manifest = read_manifest(ws.directory)
                base = manifest["base"].get(key, row) if manifest else row
                entry = self.db.one("SELECT value,target_signature FROM public_knowledge_entries WHERE source_id=? AND target=?", (source_id, key))
                signature = schema_signatures(ws.rows(ws.entities.Table), ws.rows(ws.entities.Column))[key]
                target_changed = bool(entry and entry["value"] is not None and entry["target_signature"] != signature)
                archive_count = 0
                if not manifest:
                    archive_count = sum(bool(item.get("profile_desc")) for entity in (ws.entities.Table, ws.entities.Column, ws.entities.Database)
                                        for batch in paged_rows(ws, entity) for item in batch)
                busy = self.busy(source_id)
                blocked = busy or ("人工说明的目标结构已改变，原文已保留；请核对目标后再重新绑定" if target_changed else None)
                return {"target": target, "description": row.get("desc") or "", "base_description": base.get("desc") or "",
                        "safety": self._saved_safety(source_id, key),
                        "source": "admin_manual" if entry and entry["value"] is not None and not target_changed else (row.get("knowledge_metadata") or {}).get("description_source", "database"),
                        "active_version": version, "source_revision": self.revision(source_id),
                        "field_revision": self._field_revision(source_id, key), "has_override": bool(entry and entry["value"] is not None),
                        "editable": not blocked, "busy_reason": blocked, "compatibility": {"archive_count": archive_count}, "target_signature": signature,
                        "archive_operations": [r[0] for r in self.db.query("SELECT operation_id FROM public_knowledge_changes WHERE source_id=? AND state='applied' AND archive_path IS NOT NULL ORDER BY revision DESC LIMIT 20", (source_id,))]}
            finally:
                self.workspaces.release(source_id, version)

    def operation(self, source_id, operation_id):
        row = self.db.one("SELECT * FROM public_knowledge_changes WHERE source_id=? AND operation_id=?", (source_id, operation_id))
        if row is None:
            receipt = self.db.one("SELECT response_json FROM public_knowledge_receipts WHERE source_id=? AND operation_id=?",
                                  (source_id, operation_id))
            if receipt is not None:
                return json.loads(receipt[0]) if receipt[0] else self._receipt_response(operation_id)
            raise NotFound("公共修改不存在")
        state, error = row["state"], json.loads(row["error_json"]) if row["error_json"] else None
        if state not in {"applied", "failed"}:
            job = self.db.one("SELECT status FROM jobs WHERE id=?", (row["job_id"],))
            if job is None or job[0] in {"failed", "cancelled"}:
                state, error = "failed", {"code": "interrupted", "message": "本次修改未应用；当前仍使用原知识"}
        return {"operation_id": operation_id, "state": state, "job_id": row["job_id"], "safety": json.loads(row["request_json"]).get("safety"),
                "active_version": self.catalog.get_source(source_id)["active_version"], "revision": row["revision"], "error": error}

    def history(self, source_id, target, limit=50, offset=0):
        self.catalog.get_source(source_id)
        key = target_key(**self.target(target))
        rows = self.db.query("SELECT * FROM public_knowledge_changes WHERE source_id=? AND target=? ORDER BY revision DESC LIMIT ? OFFSET ?",
                             (source_id, key, max(1, min(limit, 100)), max(0, offset)))
        return [{"revision": row["revision"], "operation_id": row["operation_id"],
                 "operation": json.loads(row["request_json"])["operation"], "before": row["before_text"], "after": row["after_text"],
                 "actor": row["actor"], "created_at": row["created_at"], "reason": json.loads(row["request_json"]).get("reason", ""),
                 "state": row["state"], "archive_available": bool(row["archive_path"])} for row in rows]

    def archive(self, source_id, operation_id):
        row = self.db.one("SELECT archive_path,archive_digest FROM public_knowledge_changes WHERE source_id=? AND operation_id=? AND state='applied'", (source_id, operation_id))
        if row is None or not row[0]:
            raise NotFound("没有归档原文")
        items = json.loads(Path(row[0]).read_text(encoding="utf-8"))
        if fingerprint(items) != row[1]:
            raise Unprocessable("归档原文校验失败")
        return {"status": "superseded", "items": items}

    def submit(self, source_id, request):
        request = copy.deepcopy(request)
        try:
            UUID(request["operation_id"])
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValidationError("operation_id 必须是有效 UUID") from exc
        request["target"] = self.target(request.get("target") or {})
        if request.get("field") != "description" or request.get("operation") not in {"set", "reset", "restore", "disable"}:
            raise ValidationError("本批只支持公共表或字段说明")
        if not isinstance(request.get("actor"), str) or not request["actor"].strip() or len(request["actor"]) > 200:
            raise ValidationError("缺少管理操作人")
        if len(str(request.get("reason") or "")) > 2000:
            raise ValidationError("修改原因最多2000字")
        return self._receive(source_id, request, "description", lambda: self._submit(source_id, request))

    def _submit(self, source_id, request):
        with self.jobs._admission, self.jobs.user_rules.lock(source_id):
            old = self.db.one("SELECT source_id,request_json FROM public_knowledge_changes WHERE operation_id=?", (request["operation_id"],))
            if old:
                if old[0] != source_id or not self._same_request(json.loads(old[1]), request):
                    raise Conflict("这个操作ID已用于不同修改", code="operation_conflict")
                return self.operation(source_id, request["operation_id"])
            current = self.read(source_id, request["target"])
            if self.busy(source_id):
                raise Conflict(self.busy(source_id), code="source_busy")
            if not current["editable"]:
                raise Conflict(current["busy_reason"], code="target_changed")
            for supplied, actual in (("expected_active_version", "active_version"), ("expected_source_revision", "source_revision"), ("expected_field_revision", "field_revision")):
                if type(request.get(supplied)) is not int or request[supplied] != current[actual]:
                    raise Conflict("公共说明已经更新，请比较最新内容后再保存", code="knowledge_conflict", detail=current)
            value = None
            key = target_key(**request["target"])
            if request["operation"] == "set":
                value = request.get("value")
                if not isinstance(value, str) or not value.strip() or len(value) > 2000 or "\x00" in value:
                    raise ValidationError("公共说明必须非空且不超过2000字")
                value = value.strip()
                if value == current["description"].strip():
                    return self._unchanged(request, current, current["field_revision"])
            elif request["operation"] == "restore":
                past = self.db.one("SELECT after_text FROM public_knowledge_changes WHERE source_id=? AND target=? AND revision=? AND state='applied'",
                                   (source_id, key, request.get("restore_revision")))
                if past is None or not past[0].strip():
                    raise Unprocessable("此历史内容无法恢复，请使用基础说明或填写新说明")
                value = past[0]
                if len(value) > 2000 or "\x00" in value:
                    raise ValidationError("历史说明超过当前输入范围，请填写2000字以内的新说明")
            after = "" if request["operation"] == "disable" else current["base_description"] if value is None else value
            if after == current["description"] and (
                request["operation"] == "restore" or (request["operation"] == "reset" and not current["has_override"])
            ):
                return self._unchanged(request, current, current["field_revision"])
            if self.jobs._queue is None:
                raise Unprocessable("知识维护任务尚未启动")
            after = self._check_safety(source_id, request, {**request["target"], "desc": after},
                                       [f"{request['target']['kind']}:{request['target']['table']}:{request['target'].get('column') or ''}"])
            request["safety"]["requires_override"] = request["operation"] != "reset" or after != current["base_description"]
            job_id, at = new_id(), now_iso()
            with self.db.tx() as cur:
                revision = cur.execute("SELECT COALESCE(MAX(revision),0)+1 FROM public_knowledge_changes WHERE source_id=?", (source_id,)).fetchone()[0]
                cur.execute("INSERT INTO jobs(id,kind,target_id,status,phase,progress,message,created_at,triggered_by,engine_version) VALUES (?,?,?,'queued','queued',0,?,?,?,?)",
                            (job_id, "public_knowledge", source_id, "正在等待更新公共说明", at, "manual", get_build_version()))
                cur.execute("INSERT INTO public_knowledge_changes(operation_id,source_id,revision,target,request_json,before_text,after_text,actor,created_at,state,job_id,target_signature) VALUES (?,?,?,?,?,?,?,?,?,'pending',?,?)",
                            (request["operation_id"], source_id, revision, key, dumps(request), current["description"], after, request["actor"], at, job_id, current["target_signature"]))
            self.jobs.events.append(job_id, "info", {}, phase="queued", message="已提交公共说明修改")
            self.jobs._enqueue_job(job_id)
            return self.operation(source_id, request["operation_id"])

    def execute(self, job_id, check=lambda: None, progress=lambda *args: None):
        change = self.db.one("SELECT * FROM public_knowledge_changes WHERE job_id=?", (job_id,))
        source_id, operation_id = change["source_id"], change["operation_id"]
        if change["state"] == "applied":
            return
        request = json.loads(change["request_json"])
        is_rule = request["target"]["kind"] == "rule"
        previous, candidate, old_ws, new_ws = request["expected_active_version"], None, None, None
        self.db.execute("UPDATE public_knowledge_changes SET state='preparing',error_json=NULL WHERE operation_id=?", (operation_id,))
        try:
            src = self.catalog.get_source(source_id)
            if src["active_version"] != previous or self.revision(source_id) != request["expected_source_revision"]:
                raise Conflict("准备修改期间知识库已经改变，请重新保存", code="knowledge_conflict")
            old_ws, old_meta = self.workspaces.open(source_id, previous, expected_dimension=None, lease=True)
            model = self.jobs.models.active_embedding()
            if model is None or model.id != old_meta.embedding_model_id:
                raise Conflict("检索模型已改变，请先完成知识库更新", code="embedding_mismatch")
            candidate = self.catalog.next_version(source_id)
            self.catalog.record_version(source_id, candidate, "building", embedding_model_id=model.id, dimension=old_meta.dimension, triggered_by="public_knowledge")
            self.db.execute("UPDATE public_knowledge_changes SET candidate_version=? WHERE operation_id=?", (candidate, operation_id))
            new_ws = open_workspace(version_dir(self.jobs.settings.knowledge_dir, source_id, candidate), workspace_id(source_id, candidate), old_ws.entities)
            progress("write", 10, "正在复制已有知识与检索向量")
            clone_product(old_ws, new_ws, self.jobs.user_rules.lock(source_id), check)
            old_manifest = read_manifest(old_ws.directory)
            client = self.jobs.models.embedding_client(model.id, isolated=True)
            archive_path = None
            archived, metrics = {}, {}
            if is_rule:
                value = json.loads(change["after_text"]) if change["after_text"] else None
                progress("embedding", 35, "正在更新公共规则与必要的检索向量")
                rows = {"Rule": apply_rule(new_ws, source_id, request["title"], value, client.embed, old_meta.dimension)}
                entries = {change["target"]: change["after_text"] if value is not None else None}
                manifest = old_manifest
            else:
                rows = {}
                entries = self.entries(source_id)
                entries[change["target"]] = None if request["operation"] == "reset" and not request.get("safety", {}).get("requires_override") else change["after_text"]
                manifest = old_manifest
            # Resolve the old public entries in this same detached candidate. The
            # activation below remains atomic for new text and all affected old text.
            extra_entries = {}
            extra_signatures = {}
            description_changes = [entry for entry in request.get("safety_changes", []) if entry["kind"] != "rule"]
            rule_changes = [entry for entry in request.get("safety_changes", []) if entry["kind"] == "rule"]
            for entry in rule_changes:
                old = next((row for row in new_ws.rows(new_ws.entities.Rule, {"db_id": {"$eq": source_id}}) if row["title"] == entry["title"]), None)
                value = {**{key: old.get(key, "") for key in ("desc", "scope", "example")}, "triggers": old.get("triggers") or [], "tags": old.get("tags") or [], "desc": entry["after"]} if entry["after"] is not None else None
                applied = apply_rule(new_ws, source_id, entry["title"], value, client.embed, old_meta.dimension)
                rows.setdefault("Rule", []).extend(applied)
                key = rule_key(entry["title"])
                extra_entries[key] = dumps(value) if value is not None else None
                # Rule identities are names; reuse the current signature if present.
                extra_signatures[key] = self.signatures(source_id).get(key, "rule:" + entry["title"])
            if description_changes or not is_rule:
                description_rows = {name: [row for batch in paged_rows(new_ws, getattr(new_ws.entities, name)) for row in batch]
                                    for name in ("Table", "Column", "Database")}
                description_entries = self.entries(source_id)
                if not is_rule:
                    description_entries[change["target"]] = entries[change["target"]]
                signatures = self.signatures(source_id)
                if not is_rule:
                    signatures[change["target"]] = change["target_signature"]
                actual_signatures = schema_signatures(description_rows["Table"], description_rows["Column"])
                for entry in description_changes:
                    key = target_key(entry["kind"], entry["table"], entry.get("column"))
                    description_entries[key] = entry["after"]
                    extra_entries[key] = entry["after"]
                    signatures[key] = extra_signatures[key] = actual_signatures[key]
                manifest, extra_archived, metrics = compile_rows(description_rows["Table"], description_rows["Column"], description_rows["Database"], description_entries,
                    baseline=old_manifest["base"] if old_manifest else None, embed=client.embed, dimension=old_meta.dimension, dialect=src["kind"], check=check, signatures=signatures)
                archived.update(extra_archived)
                for name, records in description_rows.items():
                    new_ws.upsert_many(getattr(new_ws.entities, name), records)
                rows.update(description_rows)
                if archived:
                    archive_path = self.jobs.settings.data_dir / "public-knowledge-history" / source_id / operation_id / "superseded.json"
                    archive_path.parent.mkdir(parents=True, exist_ok=True)
                    archive_path.write_text(dumps(archived), encoding="utf-8")
            if manifest:
                (new_ws.directory / MANIFEST).write_text(dumps(manifest), encoding="utf-8")
            meta = replace(old_meta, version=candidate, built_at=now_iso(), applied_public_revision=change["revision"], base_version=previous,
                           public_compiler=manifest["compiler"] if manifest else old_meta.public_compiler,
                           source_metadata=old_meta.source_metadata if is_rule else rows["Database"][0].get("knowledge_metadata", {}) if rows["Database"] else {})
            meta.save(new_ws.directory)
            progress("verify", 80, "正在核对公共内容和个人条目")
            with self.jobs.user_rules.lock(source_id):
                check()
                if self.catalog.get_source(source_id)["active_version"] != previous or self.revision(source_id) != request["expected_source_revision"]:
                    raise Conflict("活动知识已改变，本次修改未应用", code="knowledge_conflict")
                active_model = self.jobs.models.active_embedding()
                if active_model is None or active_model.id != model.id:
                    raise Conflict("检索模型已改变，本次修改未应用", code="embedding_mismatch")
                self.jobs.user_rules.carry(source_id, old_ws, new_ws, same_model=True)
                # Carry can change IDs after clone verification loaded a reader.
                # Retire only this unpublished candidate's cached Chroma System
                # before reading its final vectors; the active lease is untouched.
                new_ws.reconnect_after_publish()
                for name, records in rows.items():
                    _verify_rows(new_ws._ws, getattr(new_ws.entities, name), records)
                if is_rule and request["operation"] == "delete" and new_ws.rows(new_ws.entities.Rule, {"db_id": {"$eq": source_id}, "title": {"$eq": request["title"]}}):
                    raise Unprocessable("公共规则删除核对失败，本次修改未发布")
                persist_small_collections(new_ws)
                new_ws.reconnect_after_publish()
                new_ws.column_index()
                new_ws.build_value_sidecar()
                check()
                self.catalog.record_version(source_id, candidate, "ready", built_at=meta.built_at, table_count=len(meta.tables))
                with self.db.tx() as cur:
                    cur.execute("UPDATE sources SET active_version=?,status='ready',applied_public_revision=?,updated_at=? WHERE id=? AND active_version=? AND applied_public_revision=?",
                                (candidate, change["revision"], now_iso(), source_id, previous, request["expected_source_revision"]))
                    if cur.rowcount != 1:
                        raise Conflict("活动知识已经改变", code="knowledge_conflict")
                    cur.execute("INSERT OR REPLACE INTO public_knowledge_entries(source_id,target,value,revision,target_signature) VALUES (?,?,?,?,?)",
                                (source_id, change["target"], entries[change["target"]], change["revision"], change["target_signature"]))
                    for key, value in extra_entries.items():
                        cur.execute("INSERT OR REPLACE INTO public_knowledge_entries(source_id,target,value,revision,target_signature) VALUES (?,?,?,?,?)",
                                    (source_id, key, value, change["revision"], extra_signatures[key]))
                    cur.execute("UPDATE public_knowledge_changes SET state='applied',archive_path=?,archive_digest=? WHERE operation_id=?", (str(archive_path) if archive_path else None, fingerprint(archived) if archive_path else None, operation_id))
                self.workspaces.adopt(source_id, candidate, new_ws, meta)
                new_ws = None
            # The commit above is the truth. Cache/cleanup errors cannot turn it into failure.
            try:
                self.jobs._after_activate_version(source_id, candidate, previous)
            except Exception:
                import logging
                logging.getLogger(__name__).exception("公共说明已应用，后续缓存维护失败")
            progress("publish", 100, "公共规则已应用" if is_rule else f"公共说明已应用（沿用 {metrics['reused_vectors']} 个列向量，生成 {metrics['generated_vectors']} 个）")
        except BaseException as exc:
            committed = self.db.one("SELECT state FROM public_knowledge_changes WHERE operation_id=?", (operation_id,))[0] == "applied"
            if not committed:
                error = {"code": exc.code if isinstance(exc, EngineError) else "public_update_failed",
                         "message": exc.message if isinstance(exc, EngineError) else f"公共说明更新失败（{type(exc).__name__}），当前仍使用原知识"}
                self.db.execute("UPDATE public_knowledge_changes SET state='failed',error_json=? WHERE operation_id=?", (dumps(error), operation_id))
                if candidate:
                    self.catalog.record_version(source_id, candidate, "failed", error=error["message"])
                raise
        finally:
            if new_ws is not None:
                new_ws.release()
            if old_ws is not None:
                self.workspaces.release(source_id, previous)
