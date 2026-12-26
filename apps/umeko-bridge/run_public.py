"""Per-session public run journal. Only the creating ask consumes engine events."""
import asyncio
import contextvars
from datetime import datetime, timezone
import json
import threading
import httpx
import time

from scope_admin import AdminError

observer = contextvars.ContextVar("run_observer", default=None)
MESSAGES = {
    "analyzing": "正在分析问题",
    "inspecting_schema": "正在查看数据表结构",
    "executing_sql": "正在执行 SQL 查询",
    "checking_documents": "正在查阅文档",
    "verifying_numbers": "正在核对答案中的数字",
    "finalizing": "正在整理答案",
    "done": "已完成",
}
EMPTY_EXPORT = dict(status="not_requested", csv_path=None, download_url=None)


def preview(bridge, rid, fid, offset=0, limit=50):
    if offset < 0 or limit < 1:
        raise ValueError("invalid pagination")
    limit = min(limit, 200)
    frame = bridge.api(f"/runs/{rid}/frames/{fid}")
    available = frame.get("rows") or []
    rows = [[None if c is None else str(c) for c in row]
            for row in available[offset:offset + limit]]
    count = frame.get("row_count")
    payload = bool(frame.get("payload_limit_reached") or frame.get("frame_payload_limit_reached"))
    limited = bool(frame.get("row_limit_reached"))
    return dict(frame_id=fid, columns=frame["columns"], rows=rows, offset=offset,
                limit=limit, row_count=count, preview_row_count=len(rows),
                total_available_rows=len(available),
                truncated=bool(frame.get("truncated") or limited or payload or
                               (count is not None and count > len(available))),
                row_limit_reached=limited, payload_limit_reached=payload)


def clarification(bridge, rid, value):
    if not isinstance(value, dict):
        return value
    result = dict(value, allow_custom=True, evidence_preview=None)
    for key in ("question", "confirmed_subject", "why_it_matters", "evidence_frame_id"):
        result.setdefault(key, None)
    result["options"] = [dict(opt if isinstance(opt, dict) else {"title": str(opt)},
                              id=f"opt_{i}") for i, opt in enumerate(value.get("options") or [], 1)]
    fid = value.get("evidence_frame_id")
    if fid:
        try:
            page = preview(bridge, rid, fid, limit=10)
            result["evidence_preview"] = {k: page[k] for k in ("columns", "rows", "row_count", "truncated")}
            if page["total_available_rows"] > len(page["rows"]):
                result["evidence_preview"]["truncated"] = True
        except Exception:
            # A missing optional evidence frame cannot prevent resumption.
            result["evidence_preview"] = None
    return result


def number_summary(report):
    if not report or "status" in report:
        return report or None
    if report.get("outcome") in ("skipped", "already_sent"):
        return None
    status = report.get("outcome", "pending")
    checks = report.get("checks") or []
    mismatches = max(len(report.get("changes") or []),
                     sum(c.get("verdict") == "corrected" for c in checks if isinstance(c, dict)))
    if report.get("partial"):
        status = "partial"
    elif status == "checked" and checks and not mismatches and all(
            isinstance(c, dict) and c.get("verdict") == "correct" for c in checks):
        status = "verified"
    return dict(status=status, checked_count=len(checks), mismatch_count=mismatches)


def fields(result, descriptor):
    sources = {s["engine_id"]: s for s in descriptor["sources"]}
    frames = []
    for f in result.get("frames") or []:
        if f.get("kind", "sql") != "sql" or descriptor["mode"] == "documents":
            continue
        eid = f.get("engine_id") or f.get("source_id") or f.get("db_id")
        if not eid and len(sources) == 1:
            eid = next(iter(sources))
        source = sources.get(eid, {})
        frames.append(dict(frame_id=f.get("frame_id"), source_id=source.get("source_id") or eid,
                           source_name=source.get("name"), sql=f.get("sql"), row_count=f.get("row_count"),
                           preview_row_count=f.get("preview_row_count", len(f.get("rows") or [])),
                           truncated=bool(f.get("truncated"))))
    main = next((f for f in frames if f["frame_id"] == result.get("main_frame_id")),
                frames[-1] if frames else {})
    return dict(answer=result.get("answer_markdown"), main_frame_id=main.get("frame_id"),
                sql=main.get("sql"), row_count=main.get("row_count"), sql_frames=frames,
                number_check=number_summary(result.get("number_check")),
                auxiliary_pending=bool(result.get("auxiliary_pending")),
                **{k: result.get(k) or [] for k in ("used_sources", "citations", "applied_rules", "followups", "warnings")},
                **{k: result.get(k) for k in ("rule_proposal", "description_proposal", "chart")})


def emit(d, kind, payload):
    snap = d["snapshot"]
    snap["last_seq"] += 1
    d["events"].append(dict(seq=snap["last_seq"], run_id=snap["run_id"], type=kind,
                            payload=dict(payload), at=datetime.now(timezone.utc).isoformat()))


class Journal:
    def __init__(self, bridge, descriptor, rid, question, request_id, progressive, call):
        self.b, self.d, self.rid = bridge, descriptor, rid
        self.progressive, self.call = progressive, call
        self.start = time.monotonic()
        self.snap = descriptor["snapshot"] = dict(
            request_id=request_id, run_id=rid, session_id=bridge._session_id(),
            revision=0, last_seq=0, status="running", question=question, stage=None,
            mode=descriptor["mode"], duration_ms=0, diagnosis_summary=None, clarification=None,
            export=EMPTY_EXPORT, **fields({}, descriptor))
        descriptor["events"] = []
        emit(descriptor, "run.started", {"request_id": request_id})
        self.stage("analyzing")
        self.cursor = 0

    def stage(self, name):
        if self.snap["stage"] == name:
            return
        message = MESSAGES[name]
        self.snap.update(stage=name, stage_message=message)
        emit(self.d, "stage.changed", dict(stage=name, message=message))
        if self.call is not None and hasattr(self.call, "stages"):
            self.call.stages.append(message)

    def observe(self, job):
        # Read only public stage inputs from the engine's append-only journal.
        # The bridge already uses this same local DB for export cancellation.
        import sqlite3
        from contextlib import closing
        db = self.b.root / "data" / "engine.db"
        if job.get("last_seq", 0) > self.cursor and db.is_file():
            try:
                with closing(sqlite3.connect(db.as_uri()+"?mode=ro", uri=True, timeout=.1)) as conn:
                    events = conn.execute(
                        "SELECT seq,type,json_extract(payload_json,'$.name'),"
                        "CASE WHEN type IN ('warning','answer.ready') THEN payload_json END FROM run_events "
                        "WHERE run_id=? AND seq>? AND seq<=? ORDER BY seq",
                        (self.rid, self.cursor, job["last_seq"])).fetchall()
            except sqlite3.Error:
                # Leave the cursor untouched so the next poll can replay events.
                events = []
            with self.b.mutex:
                for seq, kind, name, warning in events:
                    self.cursor = seq
                    if kind == "answer.ready" and not self.snap["revision"]:
                        # Engine overwrites its done row on settlement. Replay
                        # the immutable first answer even for very fast calls.
                        self.observe({"status": "done", "result": json.loads(warning)})
                    elif kind == "warning":
                        self.snap["warnings"] = [*self.snap["warnings"], json.loads(warning)]
                    elif kind.startswith("answer.number"):
                        self.stage("verifying_numbers")
                    elif kind == "tool.call":
                        name = name or ""
                        if "sql" in name:
                            self.stage("executing_sql")
                        elif "document" in name or "doc_" in name:
                            self.stage("checking_documents")
                        elif name in ("finish", "submit_result"):
                            self.stage("finalizing")
                        elif any(k in name for k in ("table", "schema", "col", "db_info")):
                            self.stage("inspecting_schema")
        status = job["status"]
        result = job.get("result")
        if status == "done" and result is None:
            return
        if status in ("incomplete", "paused"):
            status = "failed"
        if status not in ("done", "cancelled", "failed", "suspended"):
            return
        if self.snap["status"] != "running" and not self.snap["auxiliary_pending"]:
            return
        if self.snap["auxiliary_pending"] and (result or {}).get("auxiliary_pending"):
            return
        detail = clarification(self.b, self.rid, job.get("clarification")) if status == "suspended" else None
        with self.b.mutex:
            s = self.snap
            s.update(status=status, duration_ms=int(1000*(time.monotonic()-self.start)),
                     clarification=detail, auxiliary_pending=False)
            if status == "done":
                values = fields(dict(result, frames=result.get("frames") or job.get("frames")), self.d)
                if values["main_frame_id"] != s["main_frame_id"]:
                    s["export"] = EMPTY_EXPORT
                values["warnings"] = values["warnings"] or s["warnings"]
                s.update(values)
                self.stage(("verifying_numbers" if result.get("number_check_pending") else "finalizing")
                           if s["auxiliary_pending"] else "done")
                s["revision"] += 1
                emit(self.d, "answer.ready" if s["revision"] == 1 else "answer.updated", s)
            elif status == "suspended":
                emit(self.d, "clarification.required", dict(clarification=detail))
            elif status == "cancelled":
                emit(self.d, "run.cancelled", {})
            else:
                emit(self.d, "run.failed", dict(error=str(job.get("error")), error_code="run_failed"))
            self.b.persist()

    def follow(self, row, output):
        def finish():
            failures = 0
            while not self.b.closing.wait(.25):
                if self.b._session_id() in getattr(self.b, "deleting_sessions", set()):
                    return
                try:
                    job = self.b.api("/runs/" + self.rid)
                    self.observe(job)
                    failures = 0
                except (httpx.HTTPError, InterruptedError):
                    if self.b.closing.is_set():
                        return
                    if self.snap["status"] == "done":
                        failures += 1
                        if failures < 3:
                            continue
                        with self.b.mutex:
                            self.snap["auxiliary_pending"] = False
                            self.snap["revision"] += 1
                            self.stage("done")
                            emit(self.d, "answer.updated", self.snap)
                            self.b.persist()
                    else:
                        self.observe({"status": "failed", "error": "无法读取后续结果"})
                if not self.snap["auxiliary_pending"]:
                    updated = dict(output, **self.snap)
                    updated["status"] = ("ok" if self.snap["status"] == "done"
                                         else self.snap["status"])
                    updated["csv"] = self.snap["export"]["csv_path"]
                    self.b._record_history(self.snap["question"], row, updated, replace=True)
                    return
        threading.Thread(target=contextvars.copy_context().run, args=(finish,), daemon=True).start()


async def stream(bridge, descriptor, after):
    while True:
        with bridge.mutex:
            events = descriptor["events"][after:]
            snap = descriptor["snapshot"]
            complete = snap["status"] != "running" and not snap["auxiliary_pending"]
        for event in events:
            yield f"id: {event['seq']}\nevent: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
            after = event["seq"]
        if complete or bridge.closing.is_set():
            return
        await asyncio.sleep(.1)


def exported(bridge, descriptor, fid, path):
    with bridge.mutex:
        snap = descriptor["snapshot"]
        if snap["main_frame_id"] == fid:
            snap["export"] = dict(status="ready", csv_path=path, download_url=None)
        emit(descriptor, "export.ready", dict(frame_id=fid, csv_path=path, download_url=None))
        bridge.persist()


def route(bridge, sid, rid, operation, fid, export, request, body):
    from starlette.responses import StreamingResponse
    params, method = request.query_params, request.method
    with bridge.session_scope(sid):
        with bridge.mutex:
            runs = bridge.state["runs"]
            if rid == "active" and method == "GET" and not operation:
                recent = [dict(d["snapshot"]) for d in reversed(list(runs.values()))
                          if isinstance(d, dict) and d.get("session_id") == sid and "snapshot" in d
                          and d["snapshot"]["status"] != "resumed"]
                return {"runs": [s for i, s in enumerate(recent) if i < 20 or
                                 s["status"] == "running" or s["auxiliary_pending"]]}, 200
            d = runs.get(rid)
            if not isinstance(d, dict) or d.get("session_id") != sid or "snapshot" not in d:
                raise AdminError(404, {"error": "run_not_found"})
            snap = dict(d["snapshot"])
        root = "/runs/" + rid
        if method == "GET":
            if not operation:
                return snap, 200
            if operation == "number-provenance":
                return bridge.api(root + "/number-provenance"), 200
            if operation == "diagnosis":
                return bridge.api(root + "/diagnosis?summary=true"), 200
            if operation == "events":
                after = max(0, int(params.get("after", 0)), int(request.headers.get("last-event-id") or 0))
                return StreamingResponse(stream(bridge, d, after), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache"}), 200
            if fid and not export:
                return preview(bridge, rid, fid, int(params.get("offset", 0)), int(params.get("limit", 50))), 200
        if method == "POST":
            if operation == "cancel":
                result = bridge.api(root + "/cancel", {})
                if result.get("status") == "cancelled" or result.get("cancelled") is True:
                    with bridge.mutex:
                        current = d["snapshot"]
                        if current["status"] == "suspended":
                            current.update(status="cancelled", clarification=None, revision=current["revision"] + 1)
                            emit(d, "run.cancelled", {})
                            bridge.persist()
                return result, 200
            if operation == "resume":
                if snap["status"] != "suspended":
                    raise AdminError(409, {"error": "not_suspended", "error_code": "not_suspended"})
                if any(body.get(k) is not None and not isinstance(body[k], str)
                       for k in ("choice", "text", "request_id")) or not (body.get("choice") or body.get("text")):
                    raise ValueError("missing choice or text")
                with bridge.chat_model_scope(d.get("chat_model_id")):
                    result = bridge.ask(body.get("text") or "", choice=body.get("choice"), run_id=rid,
                                        request_id=body.get("request_id"), delivery="progressive")
                return result, 409 if result.get("error_code") else 200
            if export:
                frame = next((f for f in snap["sql_frames"] if f["frame_id"] == fid), {})
                out = {}
                try:
                    bridge.export_frame_file(root, fid, {"name": frame.get("source_name") or "数据"},
                                             bridge._active_session().get("export_dir"), out)
                    if not out.get("csv"):
                        raise AdminError(409, {"error": "export_cancelled"})
                except Exception:
                    with bridge.mutex:
                        if d["snapshot"]["main_frame_id"] == fid:
                            d["snapshot"]["export"] = dict(EMPTY_EXPORT, status="failed")
                            bridge.persist()
                    raise
                exported(bridge, d, fid, out["csv"])
                return dict(status="ready", frame_id=fid, csv_path=out["csv"], download_url=None), 200
        raise ValueError("invalid run operation")
