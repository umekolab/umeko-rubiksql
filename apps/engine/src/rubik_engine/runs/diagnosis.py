"""Read recorded run facts without generating explanations or running queries."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime
from statistics import median

from ..errors import NotFound
from ..storage.db import dumps, loads
from ..storage.events import resolve_knowledge_payloads
from ..storage.request_baselines import run_request_history, source_key

CATEGORIES = ("model", "database", "retrieval", "waiting", "other")
_TIMEOUT = re.compile(r"超时|timed\s*out|\b(?:read|connect|write|pool)?timeout(?:error)?\b|execution limit and was cancelled", re.I)
_SQL_TOOLS = {"run_sql", "run_sql_base", "submit_final_sql", "save_sql_as_table"}
_CONNECTION_REFUSED = re.compile(r"\b10061\b|ECONNREFUSED|connection\s+(?:was\s+)?refused|actively refused|拒绝连接|积极拒绝", re.I)
_CONNECTION_DNS = re.compile(r"getaddrinfo|\b11001\b|EAI_(?:NONAME|AGAIN)|name or service not known|nodename nor servname|(?:temporary failure in|failed|failure).*name resolution|unknown (?:mysql server |server |host )?host|无法解析|主机名.*未知", re.I)
_CONNECTION_ERROR = re.compile(r"(?:can['’]?t|cannot|could not|unable to|failed to)\s+(?:establish\s+|open\s+)?connect(?:ion)?|connection\s+(?:failed|reset|aborted|closed|broken)|server (?:has gone away|closed the connection)|lost connection|unable to open database file|连接(?:失败|断开|被重置|已关闭)|无法连接", re.I)


def _sql_error_message(payload):
    """Prefer the recorded driver error over the serialized tool envelope."""
    detail = payload.get("detail")
    if isinstance(detail, str):
        try:
            decoded, _ = json.JSONDecoder().raw_decode(detail)
            if isinstance(decoded, dict) and isinstance(decoded.get("error"), str):
                return decoded["error"]
        except ValueError:
            pass
    for field in ("detail", "error", "message", "summary"):
        value = payload.get(field)
        if isinstance(value, str) and value:
            return value
    return None


def _connection_reason(message):
    if _CONNECTION_REFUSED.search(message):
        return "refused"
    if _CONNECTION_DNS.search(message):
        return "dns"
    # An execution/read timeout alone does not establish a failed connection.
    if _TIMEOUT.search(message) and re.search(r"connect(?:ion)?|连接", message, re.I):
        return "timeout"
    if _CONNECTION_ERROR.search(message):
        return "connection"
    return None


def _database_connection_facts(events, sql, actions):
    """Project recorded SQL failures once per call; never probe a live source."""
    calls, attempts = {}, {}
    step = None
    for event in events:
        payload = event["payload"]
        if event["type"] == "step.start":
            step = payload.get("step")
        elif event["type"] == "tool.call":
            calls[payload.get("call_id")] = {**payload, "step": step, "seq": event["seq"]}

    def add(payload, key):
        message = _sql_error_message(payload)
        reason = _connection_reason(message) if message else None
        if reason:
            call_id = payload.get("call_id")
            call = calls.get(call_id, {})
            attempts[key] = dict(call_id=call_id, step=payload.get("step", call.get("step")),
                                 seq=call.get("seq"), reason=reason, message=message)

    for event in events:
        payload = event["payload"]
        if (event["type"] == "tool.result" and payload.get("ok") is False
                and calls.get(payload.get("call_id"), {}).get("name") in _SQL_TOOLS):
            add(payload, ("call", payload["call_id"]) if payload.get("call_id") else ("event", event["seq"]))
    for index, item in enumerate(sql):
        if item.get("error"):
            add(item, ("call", item["call_id"]) if item.get("call_id") else ("sql", index))
    if not attempts:
        return None
    represented = {item["call_id"] for item in attempts.values() if item["call_id"]}
    # Replace the generic view of these same errors, including connect-timeouts.
    actions[:] = [item for item in actions if not (item.get("call_id") in represented
                  and item.get("kind") in {"tool_error", "timeout", "database_connection_error"})]
    groups = {}
    for item in attempts.values():
        key = item["reason"], item["message"]
        if key not in groups:
            groups[key] = {**item, "kind": "database_connection_error", "count": 0, "call_ids": []}
        group = groups[key]
        group["count"] += 1
        if item["call_id"]:
            group["call_ids"].append(item["call_id"])
    actions.extend(groups.values())
    executed = set(attempts)
    sql_by_call = {item.get("call_id"): item for item in sql if item.get("call_id")}
    for index, item in enumerate(sql):
        if not item.get("rejected"):
            executed.add(("call", item["call_id"]) if item.get("call_id") else ("sql", index))
    for event in events:
        payload = event["payload"]
        call_id = payload.get("call_id")
        if (event["type"] == "tool.result" and calls.get(call_id, {}).get("name") in _SQL_TOOLS
                and not sql_by_call.get(call_id, {}).get("rejected") and payload.get("error") != "rejected"):
            executed.add(("call", call_id) if call_id else ("event", event["seq"]))
    # Historical connection failures remain actions after recovery. The answer
    # hint may claim no SQL data was obtained only when every execution failed
    # to connect; a successful or differently failed execution makes that unknown.
    if executed != set(attempts):
        return None
    last = list(attempts.values())[-1]
    return dict(attempt_count=len(attempts), reason=last["reason"], detail=last["message"])


def _prior_clarification_facts(db, row, missing):
    """Keep parent execution time separate from this run and from user wait."""
    prior_ids, seconds, seen = [], 0.0, {row["id"]}
    parent_id = row["parent_run_id"]
    complete = True
    while parent_id:
        if parent_id in seen:
            complete = False
            break
        seen.add(parent_id)
        prior_ids.append(parent_id)
        parent = db.one("SELECT id,parent_run_id,project_id,elapsed_ms FROM runs WHERE id=?", (parent_id,))
        if parent is None or parent["project_id"] != row["project_id"]:
            complete = False
            break
        if _number(parent["elapsed_ms"]):
            seconds += parent["elapsed_ms"] / 1000
        else:
            complete = False
        parent_id = parent["parent_run_id"]
    if not complete:
        missing.append("prior_clarification_seconds")
    return (seconds if complete else None), prior_ids


def _timeout_message(payload):
    for field in ("detail", "error", "message", "summary"):
        value = payload.get(field)
        if isinstance(value, str) and _TIMEOUT.search(value):
            return value
    return None


def _visible_timeout_actions(events, sql, actions):
    """Recover exact visible error facts; never infer a timeout from duration."""
    candidates, calls = [], {}
    step, call_id = None, None
    for event in events:
        payload = event["payload"]
        if event["type"] == "step.start":
            step, call_id = payload.get("step"), None
        elif event["type"] == "tool.call":
            call_id = payload.get("call_id")
            calls[call_id] = (step, event["seq"], payload.get("name"))
        if event["type"] in {"failed", "warning"}:
            message = _timeout_message(payload)
            if message is not None:
                candidates.append({"kind": "timeout", "step": payload.get("step", step),
                                   "call_id": payload.get("call_id", call_id), "message": message, "seq": event["seq"]})
        elif event["type"] == "tool.result":
            prior_step, _, name = calls.get(payload.get("call_id"), (step, None, None))
            message = _timeout_message(payload)
            if name in {"run_sql", "run_sql_base", "submit_final_sql", "save_sql_as_table"} and payload.get("ok") is False and message is not None:
                candidates.append({"kind": "timeout", "step": prior_step, "call_id": payload.get("call_id"),
                                   "message": message, "seq": event["seq"]})
    for item in sql:
        message = _timeout_message(item)
        if message is not None:
            prior_step, seq, _ = calls.get(item.get("call_id"), (None, None, None))
            candidates.append({"kind": "timeout", "step": item.get("step") or prior_step,
                               "call_id": item.get("call_id"), "message": message, "seq": seq})
    # Prefer the final exact error for the same step/call over a preceding warning.
    for item in reversed(candidates):
        if not any(action.get("kind") == "timeout" and action.get("step") == item["step"]
                   and action.get("call_id") == item["call_id"] for action in actions):
            actions.append(item)


def _epoch(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return None


def _breakdown(spans, start, total):
    if start is None or total is None:
        return dict.fromkeys(CATEGORIES)
    # Exclusive elapsed-time attribution, not summed CPU/resource utilization:
    # recorded waits (including retry sleeps inside a model stream) take precedence,
    # then model, database, retrieval, and other. Concurrent work is counted once.
    boundaries = {start, start + total}
    clipped = []
    for span in spans:
        a, b = max(start, span["started"]), min(start + total, span["ended"])
        if b > a:
            clipped.append((a, b, span["category"]))
            boundaries.update((a, b))
    values = dict.fromkeys(CATEGORIES, 0.0)
    ordered = sorted(boundaries)
    for a, b in zip(ordered, ordered[1:], strict=False):
        active = {category for s, e, category in clipped if s <= a and e >= b}
        category = next((c for c in ("waiting", "model", "database", "retrieval", "other") if c in active), "other")
        values[category] += b - a
    return {key: round(value, 6) for key, value in values.items()}


def _request_records(events):
    records = {}
    for event in events:
        if event["type"] == "fact.model_request":
            payload = event["payload"]
            identity = payload.get("id")
            if identity:
                records[identity] = {**records.get(identity, {}), **payload}
    return list(records.values())


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _tool_timing_records(events):
    """Merge recorded tool stages, including the final event-writing duration.

    The result event cannot contain its own completed write duration. The done
    snapshot supplies that final field; missing measurements remain missing.
    """
    calls = {}
    step = None

    def merge(payload):
        identity = payload.get("call_id")
        if not identity:
            return
        record = calls.setdefault(identity, {"call_id": identity, "step": step})
        for key in ("name", "step", "elapsed_ms"):
            if payload.get(key) is not None:
                record[key] = payload[key]
        timing = payload.get("tool_timing")
        if not isinstance(timing, dict) or timing.get("timing_version") != 1:
            return
        stages = timing.get("stages_ms")
        if not isinstance(stages, dict):
            return
        previous = record.get("tool_timing", {}).get("stages_ms", {})
        stages = {**previous, **{key: value for key, value in stages.items()
                                if isinstance(key, str) and _number(value)}}
        record["tool_timing"] = {"timing_version": 1, "scope": "tool",
                                 "duration_semantics": "wall_clock", "stages_ms": stages}

    for event in events:
        payload = event["payload"]
        if event["type"] == "step.start":
            step = payload.get("step")
        elif event["type"] in {"tool.call", "tool.result"}:
            merge(payload)
        elif event["type"] == "done":
            for payload in payload.get("tool_calls") or []:
                if isinstance(payload, dict):
                    merge(payload)
    return [record for record in calls.values() if "tool_timing" in record]


def _metric_baseline(records, field):
    values = [item[field] for item in records if _number(item.get(field))]
    return (median(values) if len(values) >= 20 else None), len(values)


def _logical_requests(requests):
    """Group only explicit call identities; legacy step numbers are not identities."""
    if not requests or any(not item.get("logical_id") for item in requests):
        return None
    groups = {}
    for item in requests:
        groups.setdefault(item["logical_id"], []).append(item)
    logical = []
    for identity, attempts in groups.items():
        # A successful compatibility probe does not make a later failed call succeed.
        final = attempts[-1]
        successful = [final] if final.get("completed") is True and 200 <= (final.get("http_status") or 0) < 300 else []
        selected = successful[-1] if successful else next((item for item in reversed(attempts) if _number(item.get("input_tokens"))), None)
        logical.append(dict(id=identity, step=attempts[0].get("step"),
                            physical_request_ids=[item["id"] for item in attempts],
                            input_tokens=selected.get("input_tokens") if selected else None,
                            input_request_id=selected["id"] if selected else None,
                            completed=bool(successful), successful_request_id=successful[-1]["id"] if successful else None))
    return logical


def _logical_input_tokens(logical):
    if logical is None or any(not _number(item.get("input_tokens")) for item in logical):
        return None
    return sum(item["input_tokens"] for item in logical)


def _model_request_summary(db, events):
    requests = _request_records(events)
    if not requests:
        return None, None
    windows = {}
    for request in requests:
        before = _epoch(request.get("sent_at"))
        key = request.get("model"), request.get("endpoint"), before
        if key not in windows:
            windows[key] = run_request_history(db, request, before) if before is not None else []
        prior = windows[key]
        v2 = [item for item in prior if item.get("timing_version") == 2]
        ttft, ttft_count = _metric_baseline(prior, "ttft_seconds")
        request["baseline"] = dict(sample_size=len(prior), ttft_seconds=ttft,
                                   ttft_sample_size=ttft_count)
        # v1 TPS excluded reasoning time, so it cannot contribute to v2 metrics.
        request["baseline"]["timing_version"] = 2
        for field in ("ttfr_seconds", "reasoning_seconds", "reasoning_tokens", "output_tokens_per_second", "input_tokens", "elapsed_seconds"):
            value, count = _metric_baseline(v2, field)
            request["baseline"][field] = value
            sample_field = "ttfr_sample_size" if field == "ttfr_seconds" else field + "_sample_size"
            request["baseline"][sample_field] = count
        output_costs = [{"output_seconds_per_token": item["output_duration_seconds"] / item["output_tokens"]}
                        for item in v2 if _number(item.get("output_duration_seconds"))
                        and _number(item.get("output_tokens")) and item["output_tokens"] > 0]
        value, count = _metric_baseline(output_costs, "output_seconds_per_token")
        request["baseline"]["output_seconds_per_token"] = value
        request["baseline"]["output_seconds_per_token_sample_size"] = count
    inputs = [item.get("input_tokens") for item in requests]
    return requests, sum(inputs) if all(_number(value) for value in inputs) else None


def _source_request_baseline(db, run_id, before, source_ids):
    previous = []
    for candidate in db.query("SELECT id,elapsed_ms FROM runs INDEXED BY run_diagnosis_source "
                              "WHERE status='done' AND baseline_sources(scope_json)=? AND id<>? "
                              "AND started_at<? AND finished_at<? ORDER BY finished_at DESC,id DESC LIMIT 30",
                              (source_key({"source_ids": source_ids}), run_id, before, before)):
        recorded = [{"type": event["type"], "payload": loads(event["payload_json"], {})}
                    for event in db.query("SELECT type,payload_json FROM run_events WHERE run_id=? "
                                          "AND type IN ('fact.recording','fact.span','fact.model_request') ORDER BY seq", (candidate["id"],))]
        requests = _request_records(recorded)
        logical = _logical_requests(requests)
        finals = {item["id"]: item for item in requests}
        normal = [finals[item["successful_request_id"]] for item in logical] if logical and all(item["completed"] for item in logical) else []
        elapsed = [item["elapsed_seconds"] for item in normal if item.get("timing_version") == 2 and _number(item.get("elapsed_seconds"))]
        input_costs = [item["ttfr_seconds"] / item["input_tokens"] for item in normal
                       if item.get("timing_version") == 2 and _number(item.get("ttfr_seconds"))
                       and _number(item.get("input_tokens")) and item["input_tokens"] > 0]
        marker = next((event["payload"] for event in recorded if event["type"] == "fact.recording"), {})
        spans = [event["payload"] for event in recorded if event["type"] == "fact.span"]
        total = candidate["elapsed_ms"] / 1000 if candidate["elapsed_ms"] is not None else None
        database = _breakdown(spans, marker.get("started"), total)["database"]
        if any("database" in (span.get("unknown_fields") or []) for span in spans):
            database = None
        # One sample per answer: mean cost of its normal final successful calls.
        # The answer-level medians below never sum failed attempts or retry waits.
        # Every completed answer occupies the window, even when its old or failed
        # observations cannot supply a particular metric's 20 valid samples.
        previous.append(dict(model_requests=len(logical) if normal else None, input_tokens=_logical_input_tokens(logical) if normal else None,
                             logical_model_seconds=sum(elapsed) / len(normal) if normal and len(elapsed) == len(normal) else None,
                             database_seconds=database,
                             input_seconds_per_token=sum(input_costs) / len(normal) if normal and len(input_costs) == len(normal) else None))
        if len(previous) == 30:
            break
    result = dict(sample_size=len(previous))
    for field in ("model_requests", "input_tokens", "logical_model_seconds", "database_seconds", "input_seconds_per_token"):
        result[field], result[field + "_sample_size"] = _metric_baseline(previous, field)
    return result


def _sql_request_baselines(db, run_id, before, source_ids):
    """Compare executions from the same source, never answer-level totals."""
    previous = {source_id: [] for source_id in source_ids if source_id}
    if not previous:
        return {}
    for source_id, samples in previous.items():
        for event in db.query("SELECT e.payload_json FROM run_events e INDEXED BY run_diagnosis_sql "
                              "JOIN runs r ON r.id=e.run_id WHERE e.type='fact.sql' "
                              "AND COALESCE(json_extract(e.payload_json,'$.rejected'),0)=0 "
                              "AND COALESCE(json_extract(e.payload_json,'$.reused'),0)=0 "
                              "AND json_extract(e.payload_json,'$.source_id')=? AND r.status='done' AND r.id<>? "
                              "AND r.started_at<? AND r.finished_at<? AND e.at<? "
                              "ORDER BY e.at DESC,e.run_id DESC,e.seq DESC LIMIT 30", (source_id, run_id, before, before, before)):
            item = loads(event["payload_json"], {})
            # Failed or unmeasured executions occupy the fixed window, but
            # cannot supply a normal execution duration or backfill older ones.
            samples.append({"database_seconds": None if item.get("error") else item.get("database_seconds")})
    result = {}
    for source_id, samples in previous.items():
        seconds, count = _metric_baseline(samples, "database_seconds")
        result[source_id] = dict(sample_size=count, database_seconds=seconds)
    return result


def diagnosis(db, run_id, *, restore_knowledge_text=True):
    row = db.one("SELECT * FROM runs WHERE id=?", (run_id,))
    if row is None:
        raise NotFound("run 不存在")
    scope = loads(row["scope_json"], {})
    # 先取出列表再排序：Cython 3.3 编译 sorted(a or b) 会崩溃（EarlyReplaceBuiltinCalls）
    source_ids = scope.get("source_ids") or []
    source_ids = sorted(source_ids)
    events = [{**dict(item), "payload": loads(item["payload_json"], {})}
              for item in db.query("SELECT seq,at,type,payload_json FROM run_events WHERE run_id=? ORDER BY seq", (run_id,))]
    if restore_knowledge_text:
        resolve_knowledge_payloads(db, run_id, (event["payload"] for event in events if event["type"] == "fact.knowledge"))
    total = row["elapsed_ms"] / 1000 if row["elapsed_ms"] is not None else None
    marker = next((event["payload"] for event in events if event["type"] == "fact.recording"), None)
    spans = [event["payload"] for event in events if event["type"] == "fact.span"]
    sql = [event["payload"] for event in events if event["type"] == "fact.sql"]
    knowledge = [event["payload"] for event in events if event["type"] == "fact.knowledge"
                 and not (event["payload"].get("kind") == "example"
                          and re.fullmatch(r"Examples \(1\)\s+\[\?\]\s+sql_length: 0\s*", event["payload"].get("content") or "")
                          and not any(value for key, value in (event["payload"].get("identity") or {}).items()
                                      if key != "original_source"))]
    actions = [event["payload"] for event in events if event["type"] == "fact.action"]
    model_requests, total_input_tokens = _model_request_summary(db, events)
    logical_requests = _logical_requests(model_requests)
    logical_input_tokens = _logical_input_tokens(logical_requests)
    missing = []
    if model_requests is None:
        missing.append("model_requests")
    if total_input_tokens is None:
        missing.append("total_input_tokens")
    if logical_requests is None:
        missing.append("logical_requests")
    if logical_input_tokens is None:
        missing.append("logical_input_tokens")
    if marker is None:
        missing += ["breakdown", "knowledge.delivered_content", "sql.database_seconds"]
        calls, current_step = {}, None
        for event in events:
            if event["type"] == "step.start":
                current_step = event["payload"].get("step")
            elif event["type"] == "tool.call":
                calls[event["payload"].get("call_id")] = {**event["payload"], "step": current_step}
        frames = {item["frame_id"]: item for item in db.query("SELECT * FROM frames WHERE run_id=?", (run_id,))}
        for event in events:
            if event["type"] != "tool.result":
                continue
            result = event["payload"]
            call = calls.get(result.get("call_id"), {})
            if call.get("name") not in {"run_sql", "run_sql_base", "submit_final_sql", "save_sql_as_table"}:
                continue
            frame = frames.get(result.get("frame_id"))
            rejected = result.get("error") == "rejected"
            error = None
            try:
                detail, _ = json.JSONDecoder().raw_decode(result.get("detail") or "")
                if isinstance(detail, dict) and detail.get("error") is not None:
                    error = str(detail["error"])
            except ValueError:
                pass
            if result.get("ok") is False and error is None:
                missing.append("sql.raw_error")
            sql.append({"call_id": result.get("call_id"), "step": call.get("step"), "source_id": frame["source_id"] if frame else call.get("args", {}).get("db_id"),
                        "text": call.get("args", {}).get("sql"), "database_seconds": None,
                        "rows_returned": frame["row_count"] if frame else None, "error": error,
                        "rejected": rejected, "rejection_reason": error or result.get("detail") if rejected else None})
    for event in events:
        payload = event["payload"]
        if event["type"] == "model.fallback":
            actions.append({**payload, "kind": "fallback", "message": payload.get("message") or str(payload.get("reason") or "")})
        elif event["type"] == "user.question" and not any(item["kind"] == "clarification" for item in actions):
            actions.append({"kind": "clarification", "message": payload.get("question") or ""})
        elif event["type"] == "answer.wording" and not payload.get("pending") and not any(item["kind"] == "wording_kept_original" for item in actions):
            record = payload.get("wording") or payload
            if not record.get("applied"):
                actions.append({"kind": "wording_kept_original", "message": str(record.get("error") or record.get("rejected") or ""), "record": record})
    _visible_timeout_actions(events, sql, actions)
    database_connection_failure = _database_connection_facts(events, sql, actions)
    prior_clarification_seconds, prior_clarification_run_ids = _prior_clarification_facts(db, row, missing)
    starts = [event for event in events if event["type"] == "step.start"]
    steps = []
    terminal = next((event for event in reversed(events) if event["type"] in {"done", "failed", "cancelled", "user.question"}), None)
    for index, event in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else terminal
        seconds = _epoch(end["at"]) - _epoch(event["at"]) if end else None
        steps.append({"step": event["payload"].get("step"), "seq": event["seq"], "seconds": max(0, seconds) if seconds is not None else None,
                      "started_at": event["at"], "ended_at": end["at"] if end else None})
    previous = []
    for candidate in db.query("SELECT elapsed_ms FROM runs INDEXED BY run_diagnosis_typical "
                              "WHERE status='done' AND elapsed_ms IS NOT NULL AND baseline_sources(scope_json)=? "
                              "AND id<>? AND started_at<? ORDER BY started_at DESC,id DESC LIMIT 30",
                              (source_key(scope), run_id, row["started_at"] or row["created_at"])):
        previous.append(candidate["elapsed_ms"] / 1000)
    models = [row["served_model"]] if row["served_model"] else []
    for event in events:
        for key in ("model", "served_model", "from_served_model", "to_served_model"):
            model = event["payload"].get(key)
            if model and model not in models:
                models.append(model)
    done = next((event["payload"] for event in reversed(events) if event["type"] == "done"), {})
    main_frame_id = done.get("main_frame_id")
    main_frame = db.one("SELECT row_count FROM frames WHERE run_id=? AND frame_id=?", (run_id, main_frame_id)) if main_frame_id else None
    if any(item.get("database_seconds") is None and not item.get("rejected") and not item.get("reused") for item in sql):
        missing.append("sql.database_seconds")
    for item in knowledge:
        if item.get("source") is None:
            missing.append("knowledge.source")
        if item.get("added_at") is None:
            missing.append("knowledge.added_at")
    for item in sql:
        if "rejection_stage" not in item:
            item["rejection_stage"] = None
            item["sql_review_rejected"] = None
            missing.append("sql.rejection_stage")
    tool_calls = {event["payload"].get("call_id"): event["payload"] for event in events if event["type"] == "tool.call"}
    tools = _tool_timing_records(events)
    timings = {item["call_id"]: item["tool_timing"] for item in tools}
    for item in sql:
        call = tool_calls.get(item.get("call_id"), {})
        item.setdefault("sql_brief", call.get("sql_brief"))
        item.setdefault("timeout_s", call.get("timeout_s"))
        if item.get("call_id") in timings:
            item["tool_timing"] = timings[item["call_id"]]
    sql_baselines = _sql_request_baselines(db, run_id, row["started_at"] or row["created_at"],
                                           {item.get("source_id") for item in sql})
    for item in sql:
        item["baseline"] = sql_baselines.get(item.get("source_id"), dict(sample_size=0, database_seconds=None))
    source_names = scope.get("source_names") if isinstance(scope.get("source_names"), dict) else {}
    source_names = {source_id: source_names.get(source_id) for source_id in source_ids}
    for source_id in source_ids:
        if source_names[source_id] is None:
            source = db.one("SELECT name FROM sources WHERE id=?", (source_id,))
            source_names[source_id] = source["name"] if source is not None else source_id
    source_baseline = _source_request_baseline(db, run_id, row["started_at"] or row["created_at"], source_ids)
    breakdown = _breakdown(spans, marker.get("started") if marker else None, total)
    for span in spans:
        for field in span.get("unknown_fields") or []:
            if field in breakdown:
                breakdown[field] = None
                missing.append("breakdown." + field)
    return {"run_id": run_id, "status": row["status"], "started_at": row["started_at"], "total_seconds": total,
            "database_connection_failure": database_connection_failure,
            "prior_clarification_seconds": prior_clarification_seconds, "prior_clarification_run_ids": prior_clarification_run_ids,
            "typical_seconds": median(previous) if len(previous) >= 20 else None, "typical_sample_size": len(previous),
            "breakdown": breakdown,
            "steps": steps, "sql": sql, "tools": tools, "knowledge": knowledge, "actions": actions,
            "model_requests": model_requests, "total_input_tokens": total_input_tokens,
            "logical_requests": logical_requests, "logical_request_count": len(logical_requests) if logical_requests is not None else None,
            "logical_input_tokens": logical_input_tokens,
            "source_baseline": source_baseline, "source_names": source_names,
            "knowledge_versions": loads(row["knowledge_json"], None), "models": models,
            "not_recorded": list(dict.fromkeys(missing)), "source_ids": source_ids,
            "final_result_empty": main_frame["row_count"] == 0 if main_frame else None,
            "fallback_succeeded": row["status"] == "done" and any(event["type"] == "model.fallback" for event in events)}


def record_terminal_diagnosis(db, run_id):
    """Compute the hint inputs once, after terminal facts have been persisted.

    No provider or knowledge-store calls. Historical comparison windows are
    indexed and bounded to 30 observations, independently of retained history.
    """
    row = db.one("SELECT status FROM runs WHERE id=?", (run_id,))
    if row is None:
        raise NotFound("run 不存在")
    if row["status"] not in {"done", "failed", "cancelled"}:
        return None
    existing = db.one("SELECT facts_json FROM run_diagnosis_hints WHERE run_id=?", (run_id,))
    if existing is not None:
        return loads(existing["facts_json"])
    facts = diagnosis(db, run_id, restore_knowledge_text=False)
    # Keep every value consumed by diagnosisHint/diagnosisCause. Panel-only
    # payloads (SQL text, delivered content, full actions, steps) stay lazy.
    facts["steps"] = []
    facts["tools"] = []
    facts["knowledge"] = [{"source": item.get("source")} for item in facts["knowledge"]]
    facts["sql"] = [{key: item.get(key) for key in ("step", "database_seconds", "baseline", "reused")}
                    for item in facts["sql"]]
    facts["actions"] = [{"kind": item["kind"]} for item in facts["actions"]]
    facts["knowledge_versions"] = {}
    facts["models"] = []
    facts["not_recorded"] = []
    # A concurrent first reader may race terminal capture. The first completed
    # snapshot wins; later summary reads reuse that persisted value.
    db.execute("INSERT OR IGNORE INTO run_diagnosis_hints(run_id,facts_json) VALUES (?,?)", (run_id, dumps(facts)))
    return facts


def diagnosis_summary(db, run_id, *, allow_capture=True):
    row = db.one("SELECT status,elapsed_ms,scope_json FROM runs WHERE id=?", (run_id,))
    if row is None:
        raise NotFound("run 不存在")
    saved = db.one("SELECT facts_json FROM run_diagnosis_hints WHERE run_id=?", (run_id,))
    if saved is not None:
        return loads(saved["facts_json"])
    # Old retained runs receive one lazy snapshot; never scan every old run.
    terminal = row["status"] in {"done", "failed", "cancelled"}
    if terminal and allow_capture:
        return record_terminal_diagnosis(db, run_id)
    return {"run_id": run_id, "status": row["status"], "total_seconds": row["elapsed_ms"] / 1000 if row["elapsed_ms"] is not None else None,
            "typical_seconds": None, "typical_sample_size": 0, "source_ids": loads(row["scope_json"], {}).get("source_ids", []),
            "breakdown": dict.fromkeys(CATEGORIES), "steps": [], "sql": [], "knowledge": [], "actions": [],
            "knowledge_versions": {}, "models": [], "not_recorded": [], "summary_pending": terminal}
