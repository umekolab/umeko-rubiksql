"""Build diagnosis from retained observations; never starts or repairs a build."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import UTC, datetime
from functools import cache
import json
from statistics import median
import threading
import time
from weakref import WeakKeyDictionary

from ..errors import NotFound
from ..runs.diagnosis import _epoch, _metric_baseline, _number
from ..sources.redact import redact
from ..storage.db import loads, now_iso
from ..storage.request_baselines import request_history

CATEGORIES = ("database", "model", "embedding", "waiting", "other")
STAGE_CATEGORY = {"connect": "database", "introspect": "database", "statistics": "database", "profile": "model",
                  "embedding": "embedding", "convert": "model", "import_rules": "embedding"}
LABELS = {"convert": "转换资料格式", "connect": "准备数据源连接", "introspect": "读取结构与基础统计",
          "import_descriptions": "导入业务说明", "statistics": "采集字段统计", "profile": "整理表和字段说明",
          "embedding": "生成检索向量", "write": "写入知识库", "verify": "回读知识库", "import_rules": "导入规则",
          "publish": "准备并启用知识版本", "rebuild": "重建检索模型", "source_publish": "启用知识版本",
          "post_publish_generation": "发布后生成推荐问题"}


def _events(db, job_id):
    return [{"seq": row["seq"], "at": row["at"], "level": row["level"], "phase": row["phase"],
             "message": row["message"], "payload": loads(row["payload_json"], {})}
            for row in db.query("SELECT * FROM job_events WHERE job_id=? ORDER BY seq", (job_id,))]


def _paused_intervals(events, end):
    result, since = [], None
    for event in events:
        code, at = event["payload"].get("code"), _epoch(event["at"])
        if code == "paused" and since is None:
            since = at
        elif code in ("resumed", "resuming") and since is not None and at is not None:
            result.append((since, max(since, at)))
            since = None
    if since is not None and end is not None:
        result.append((since, max(since, end)))
    return result


def _union_breakdown(spans, pauses):
    """Union real intervals, with exclusive categories. Parallel time counts once."""
    events = []
    for span in spans:
        start, end = _epoch(span.get("started_at")), _epoch(span.get("ended_at"))
        if start is None or end is None or end < start:
            continue
        cat = span.get("category", "other")
        events.append((start, 1, cat))
        events.append((end, -1, cat))
    if not events:
        return None, dict.fromkeys(CATEGORIES)
    for start, end in pauses:
        if end > start:
            events.append((start, 1, "_pause"))
            events.append((end, -1, "_pause"))
    events.sort(key=lambda item: item[0])
    totals = dict.fromkeys(CATEGORIES, 0.0)
    active = dict.fromkeys((*CATEGORIES, "_pause"), 0)
    priority = ("waiting", "embedding", "model", "database", "other")
    idx = 0
    n = len(events)
    prev_t = None
    while idx < n:
        t = events[idx][0]
        if prev_t is not None and t > prev_t and active["_pause"] == 0:
            for category in priority:
                if active[category] > 0:
                    totals[category] += t - prev_t
                    break
        while idx < n and events[idx][0] == t:
            _, delta, cat = events[idx]
            active[cat if cat in active else "other"] += delta
            idx += 1
        prev_t = t
    return round(sum(totals.values()), 6), {key: round(value, 6) for key, value in totals.items()}


def _sample(values):
    values = [value for value in values if _number(value)][:5]
    return {"seconds": median(values) if len(values) >= 3 else (values[0] if values else None),
            "sample_size": len(values), "method": "median" if len(values) >= 3 else "previous" if values else None}


def _normalize_table_names(events, default_source):
    known = {}
    for event in events:
        data = event["payload"]
        name = data.get("table")
        if data.get("code") == "fact.reuse" and isinstance(name, str) and "." in name:
            known.setdefault(data.get("source_id") or default_source, set()).add(name)
    def qualified(name, source):
        if not isinstance(name, str) or not name:
            return None
        if "." in name:
            return name
        matches = [candidate for candidate in known.get(source, ()) if candidate.rsplit(".", 1)[-1] == name]
        return matches[0] if len(matches) == 1 else None
    for event in events:
        data = event["payload"]
        source = data.get("source_id") or default_source
        if data.get("table"):
            original = data["table"]
            data["table"] = qualified(original, source)
            if data["table"] is None:
                data["unattributed_table"] = original
        if isinstance(data.get("tables"), list) and all(isinstance(name, str) for name in data["tables"]):
            data["tables"] = sorted({value for name in data["tables"] if (value := qualified(name, source))})


def _attach_retry_waits(requests, spans, recorded_waits):
    """Attach actual queue intervals only to explicitly or uniquely linked sends."""
    by_id, used, unresolved = {request["id"]: request for request in requests}, set(), 0
    def attach(request, wait):
        identity = wait.get("id")
        if identity in used or not _number(wait.get("seconds")):
            return
        used.add(identity)
        request["retry_wait_seconds"] = (request.get("retry_wait_seconds") or 0) + wait["seconds"]
        request["retry_wait_source"] = "observed_queue"
        request.setdefault("retry_wait_spans", []).append({key: wait.get(key) for key in ("id", "started_at", "ended_at", "seconds")})
    for wait in recorded_waits:
        request = by_id.get(wait.get("request_id"))
        if request is not None:
            attach(request, wait)
    def scope_tables(item):
        # 先取出列表再排序：Cython 3.3 编译 sorted(a or b) 会崩溃（EarlyReplaceBuiltinCalls）
        tables = item.get("tables") or ([item["table"]] if item.get("table") else [])
        return sorted(tables)
    def same_scope(request, wait):
        return all(request.get(field) == wait.get(field) for field in ("source_id", "phase", "target_id")) and (
            scope_tables(request) == scope_tables(wait))
    for wait in spans.values():
        attempt = wait.get("outer_attempt")
        if wait.get("key") not in ("profile_limiter_queue", "embedding_limiter_queue") or not isinstance(attempt, int) or attempt <= 1 or wait.get("id") in used:
            continue
        if not _number(wait.get("seconds")):
            unresolved += 1
            continue
        end = _epoch(wait.get("ended_at"))
        current = [request for request in requests if request.get("outer_attempt") == attempt and same_scope(request, wait)
                   and end is not None and _epoch(request.get("sent_at")) is not None and _epoch(request["sent_at"]) >= end]
        # Multiple parallel logical batches with identical table metadata cannot
        # be disambiguated retrospectively. Keep their wait unassigned.
        if not current or len({request.get("logical_id") or request["id"] for request in current}) != 1:
            unresolved += 1
            continue
        next_request = min(current, key=lambda request: _epoch(request["sent_at"]))
        start = _epoch(wait.get("started_at"))
        previous = [request for request in requests if request.get("outer_attempt") == attempt - 1 and same_scope(request, wait)
                    and request.get("completed") is False and request.get("endpoint") == next_request.get("endpoint")
                    and (request.get("requested_model") or request.get("model")) == (next_request.get("requested_model") or next_request.get("model"))
                    and all(request.get(field) == next_request.get(field) for field in ("batch_size", "expected_dimension", "wire"))
                    and start is not None and _epoch(request.get("ended_at")) is not None and _epoch(request["ended_at"]) <= start]
        if not previous or len({request.get("logical_id") or request["id"] for request in previous}) != 1:
            unresolved += 1
            continue
        failed = max(previous, key=lambda request: _epoch(request["ended_at"]))
        attach(failed, wait)
        for request in current:
            request["outer_retry_of"] = failed["id"]
    return unresolved


def _public_events(events):
    # Existing job payloads may include upload paths or SQL activity. Export only
    # the fields used by this diagnosis, rather than mirroring arbitrary payloads.
    allowed = {"code", "status", "progress", "stage_progress", "table", "source_id", "completed", "restarts", "error",
               "category", "target", "attempt", "delay_s", "detail", "reason", "waiting", "reused", "read", "published",
               "id", "key", "tables", "started_at", "ended_at", "seconds", "applicable", "recorded", "pool", "outer_attempt",
               "logical_id", "outer_retry_of", "request_id", "item_positions", "unattributed_table", "details", "error_details"}
    # The full event export repeats messages/codes/table names many times.
    # Redact each complete original string once within this export only.
    public_text = cache(redact)
    return [{**{key: event[key] for key in ("seq", "at", "level", "phase")},
             "message": public_text(str(event["message"])),
             "payload": {key: public_text(value) if isinstance(value, str) else value
                         for key, value in event["payload"].items() if key in allowed}}
            for event in events]


def _display_indexes(items, limit):
    """Match the management UI: errors first, then earliest; keep source order."""
    selected = set()
    for index, item in enumerate(items):
        if len(selected) >= limit:
            break
        if item.get("error") or item.get("status") in ("failed", "timeout", "timed_out"):
            selected.add(index)
    for index in range(len(items)):
        if len(selected) >= limit:
            break
        selected.add(index)
    return sorted(selected)


def _core(service, row, *, display_limit=None):
    events = _events(service.db, row["id"])
    payload = next((event["payload"] for event in reversed(events) if isinstance(event["payload"].get("stage_timings"), dict)), {})
    run = service._runs.get(row["id"]) if row["status"] in ("running", "pausing") else None
    timings = run.timings() if run else payload.get("stage_timings", {})
    default_source = row["target_id"] if row["kind"] == "source_build" else None
    _normalize_table_names(events, default_source)
    config_by_source = {event["payload"].get("source_id") or default_source: event["payload"] for event in events
                        if event["payload"].get("code") == "fact.build_config"}
    config = [config_by_source[key] for key in sorted(config_by_source, key=str)]
    end_iso = row["finished_at"] or now_iso()
    start, end = _epoch(row["started_at"]), _epoch(end_iso)
    pauses = _paused_intervals(events, end)
    total = max(0, end - start) if start is not None and end is not None else None
    paused = sum(b - a for a, b in pauses) if config or pauses else None
    active = max(0, total - paused) if total is not None and paused is not None else (
        payload["elapsed_ms"] / 1000 if _number(payload.get("elapsed_ms")) else None)
    steps = []
    phases = list(timings)
    failed_phase = phases[-1] if phases and row["status"] in ("failed", "cancelled") else None
    failure_payload = next((event["payload"] for event in reversed(events)
                            if event["phase"] == "failed" and event["payload"].get("error")), {}) if row.get("error") else {}
    error_details = failure_payload.get("details") or failure_payload.get("error_details")
    for index, (phase, timing) in enumerate(timings.items()):
        seconds = timing.get("elapsed_ms") / 1000 if _number(timing.get("elapsed_ms")) else None
        status = "failed" if phase == failed_phase else "done" if timing.get("finished") else "paused" if row["status"] == "paused" else "running"
        next_start = timings[phases[index + 1]].get("started_at") if index + 1 < len(phases) else row["finished_at"]
        steps.append(dict(id=f"stage:{phase}", key=phase, label=LABELS.get(phase, phase), status=status,
                          started_at=timing.get("started_at"), ended_at=next_start if timing.get("finished") else None,
                          seconds=seconds, category=STAGE_CATEGORY.get(phase, "other"), table=None,
                          error=redact(row["error"]) if phase == failed_phase and row.get("error") else None,
                          error_code=failure_payload.get("code") if phase == failed_phase else None,
                          error_category=failure_payload.get("category") if phase == failed_phase else None,
                          error_details=error_details if phase == failed_phase else None,
                          timing_recorded=seconds is not None))
    spans, requests, reuse_records, retry_waits = {}, {}, {}, []
    for event in events:
        data = {**event["payload"], "source_id": event["payload"].get("source_id") or default_source}
        code = data.get("code")
        if code == "fact.span" and data.get("id"):
            spans[data["id"]] = {**spans.get(data["id"], {}), **data, "phase": event["phase"]}
        elif code in ("fact.model_request", "fact.embedding_request") and data.get("id"):
            identity = code, data["id"]
            requests[identity] = {**requests.get(identity, {}), **data,
                                  "kind": "embedding" if code == "fact.embedding_request" else "chat", "phase": event["phase"]}
        elif code == "fact.reuse":
            identity = data.get("source_id"), data.get("reuse_type"), data.get("table"), data.get("target_id")
            reuse_records[identity] = data
        elif code == "fact.retry_wait":
            retry_waits.append(data)
    _attach_retry_waits(list(requests.values()), spans, retry_waits)
    for item in spans.values():
        if item.get("status") == "running" and row["status"] in ("running", "pausing"):
            item["ended_at"] = end_iso
            since = _epoch(item.get("started_at"))
            item["seconds"] = max(0, end - since) if since is not None else None
        if item.get("key") in ("source_publish", "post_publish_generation", "sampling", "connection_pool_wait", "source_load_gate"):
            labels = {"sampling": "采样", "connection_pool_wait": "等待数据库连接池", "source_load_gate": "等待数据库负载限制"}
            steps.append(dict(id=item["id"], key=item["key"], label=LABELS.get(item["key"], labels.get(item["key"], item["key"])), status=item.get("status"),
                              started_at=item.get("started_at"), ended_at=item.get("ended_at"), seconds=item.get("seconds"),
                              category=item.get("category"), table=None, source_id=item.get("source_id"), error=item.get("error"),
                              timing_recorded=_number(item.get("seconds")), included_in_stage=item.get("phase")))
    names = {(item.get("source_id"), item.get("table")) for item in reuse_records.values() if item.get("table")}
    names.update((item.get("source_id"), item.get("table")) for item in spans.values() if item.get("table"))
    for item in spans.values():
        names.update((item.get("source_id"), name) for name in (item.get("tables") or []))
    # Resolve membership once. Re-scanning every observation for every table
    # makes the diagnostic read itself quadratic on large catalogs. Preserve
    # insertion order and add a shared span only once per source/table pair.
    readings_by_table, spans_by_table = {}, {}
    for item in reuse_records.values():
        if item.get("reuse_type") == "database_readings":
            readings_by_table.setdefault((item.get("source_id"), item.get("table")), []).append(item)
    for item in spans.values():
        table_names = set(item.get("tables") or [])
        if item.get("table"):
            table_names.add(item["table"])
        for name in table_names:
            spans_by_table.setdefault((item.get("source_id"), name), []).append(item)
    tables = []
    for source_id, name in sorted(names, key=lambda item: (str(item[0]), item[1])):
        readings = readings_by_table.get((source_id, name), [])
        table_spans = spans_by_table.get((source_id, name), [])
        seconds, breakdown = _union_breakdown(table_spans, pauses)
        failed = next((item for item in reversed(table_spans) if item.get("error")), None)
        error = failed.get("error") if failed else None
        recorded_category = (failed.get("error_category") or failed.get("category")) if failed else None
        error_category = (recorded_category if recorded_category in CATEGORIES else "unknown") if error else None
        tables.append(dict(name=name, source_id=source_id, reused=readings[-1].get("reused") if readings else None,
                           recomputed=readings[-1].get("recomputed") if readings else None, seconds=seconds,
                           breakdown=breakdown, error=error, category=error_category,
                           shared_requests=any(len(item.get("tables") or []) > 1 for item in table_spans),
                           timing_scope="observed_operation_union" if table_spans else None))
    reuse = {"recorded": bool(reuse_records), "types": {}, "tables": {"reused": [], "recomputed": []}}
    for item in reuse_records.values():
        kind = item.get("reuse_type")
        counts = reuse["types"].setdefault(kind, {"reused": 0, "recomputed": 0})
        count = item.get("count", 1)
        for field in ("reused", "recomputed"):
            value = item.get(field)
            counts[field] += count * int(value) if isinstance(value, bool) else value if _number(value) else 0
            if kind == "database_readings" and value and item.get("table"):
                reuse["tables"][field].append(item["table"] if default_source else f"{item.get('source_id')}/{item['table']}")
    for field in reuse["tables"]:
        reuse["tables"][field] = sorted(set(reuse["tables"][field]))
    tables.sort(key=lambda item: (item["seconds"] is None, -(item["seconds"] or 0), item["name"]))
    missing = []
    if not config:
        missing.append("构建当时的工作配置未记录")
    if not timings:
        missing.append("阶段耗时未记录")
    if not requests:
        missing.append("物理模型与 embedding 请求未记录")
    if not reuse_records:
        missing.append("实际复用与重算明细未记录")
    if any(item.get("key") == "database_statement" and not item.get("table") for item in spans.values()):
        missing.append("部分数据库语句未能独立归属到表；逐表耗时仅覆盖已归属操作")
    attached_wait_ids = {
        wait.get("id")
        for request in requests.values()
        for wait in request.get("retry_wait_spans", [])
    }
    if any(item.get("key") in ("profile_limiter_queue", "embedding_limiter_queue") and (item.get("outer_attempt") or 0) > 1
           and item.get("id") not in attached_wait_ids
           for item in spans.values()):
        missing.append("部分重试等待未能唯一关联到物理请求")
    pool = next((event["payload"] for event in reversed(events) if event["payload"].get("code") == "fact.connection_pool"), None)
    if pool is None or pool.get("applicable") is None:
        missing.append("数据库连接池等待未独立记录；连接步骤可能包含 DNS、TLS 和认证")
    elif pool.get("applicable") is False:
        missing.append("当前数据库连接池无独立队列等待；DNS、TLS 和认证未独立记录")
    if paused is None:
        missing.append("完整暂停区间未记录")
    public_events = events if display_limit is None else [events[index] for index in _display_indexes(events, display_limit)]
    result = dict(id=row["id"], kind="build", subject_id=row["id"], source_id=row["target_id"] if row["kind"] == "source_build" else None,
                status=row["status"], started_at=row["started_at"], ended_at=row["finished_at"], total_seconds=total,
                active_seconds=active, paused_seconds=paused, steps=steps, tables=tables, model_requests=list(requests.values()),
                events=_public_events(public_events), reuse=reuse, not_recorded=missing,
                error=redact(row["error"]) if row.get("error") else None,
                error_code=row.get("error_code") or failure_payload.get("code"), error_details=error_details,
                error_category=next((event["payload"].get("category") for event in reversed(events) if event["payload"].get("category")), None) if row.get("error") else None,
                _config=config, _mix=sorted((str(key), item.get("reused"), item.get("recomputed"), item.get("count")) for key, item in reuse_records.items()))
    if display_limit is not None:
        result["display_source"] = {"events_total": len(events), "request_indices": _display_indexes(result["model_requests"], display_limit)}
    return result


def _comparison_config(value, *, table=False):
    if not value:
        return None
    config = deepcopy(value)
    for item in config:
        item.pop("code", None)
        if not isinstance(item.get("config"), dict):
            return None
        if table:
            item.pop("mode", None)
            item.pop("reuse_database_readings", None)
            item["config"].get("options", {}).pop("allowlist", None)
    return config


def _baselines(current, previous):
    exact = [prior for prior in previous if _comparison_config(current["_config"]) is not None
             and _comparison_config(prior["_config"]) == _comparison_config(current["_config"])
             and prior["_mix"] == current["_mix"] and prior["reuse"]["recorded"] and current["reuse"]["recorded"]][:5]
    baseline = {**_sample([prior["active_seconds"] for prior in exact]), "stages": {}, "tables": {},
                "not_comparable_reason": None if exact else "没有工作配置及实际重算/复用组合一致的成功构建"}
    for step in current["steps"]:
        if step.get("included_in_stage"):
            continue
        values = [next((item["seconds"] for item in prior["steps"] if item["key"] == step["key"] and item["status"] == "done"), None)
                  for prior in exact]
        baseline["stages"][step["key"]] = _sample(values)
    for table in current["tables"]:
        peers = []
        if table.get("recomputed") is True:
            for prior in previous:
                if (_comparison_config(current["_config"], table=True) is None or
                    _comparison_config(current["_config"], table=True) != _comparison_config(prior["_config"], table=True)):
                    continue
                peer = next((item for item in prior["tables"] if item["name"] == table["name"] and item.get("recomputed") is True and not item.get("error")), None)
                if peer is not None:
                    peers.append(peer)
                if len(peers) >= 5:
                    break
        result = {**_sample([peer["seconds"] for peer in peers]), "breakdown": {
            category: _sample([peer["breakdown"].get(category) for peer in peers]) for category in CATEGORIES}}
        table["baseline"] = result
        baseline["tables"][table["name"]] = result
    return baseline


def add_request_baselines(db, requests):
    """p262's 20-valid/30-successful window, shared across answer/build/test sinks."""
    if not requests:
        return
    # Adjacent physical sends use overlapping history windows. These records
    # are read only by _metric_baseline; do not share this cache across calls.
    decode_history = cache(json.loads)
    groups = {}
    for request in requests:
        before = _epoch(request.get("sent_at"))
        kind = request.get("kind") or request.get("request_kind") or ("embedding" if request.get("code") == "fact.embedding_request" else "chat")
        request["kind"] = kind
        fields = ["model", "endpoint", "timing_version"]
        if kind == "embedding":
            fields += ["batch_size", "expected_dimension", "actual_dimension", "wire"]
        key = json.dumps([kind, before, *(request.get(field) for field in fields)], sort_keys=True, ensure_ascii=False)
        if key in groups:
            request["baseline"] = deepcopy(groups[key])
            continue
        prior = request_history(db, request, kind, before, decode=decode_history) if (
            request.get("timing_version") == 2 and request.get("model") and request.get("endpoint") and before is not None) else []
        baseline = {"sample_size": len(prior), "timing_version": 2}
        for field in ("ttft_seconds", "ttfr_seconds", "reasoning_seconds", "reasoning_tokens", "output_tokens_per_second", "input_tokens", "elapsed_seconds"):
            value, count = _metric_baseline(prior, field)
            baseline[field] = value
            baseline["ttfr_sample_size" if field == "ttfr_seconds" else "ttft_sample_size" if field == "ttft_seconds" else field + "_sample_size"] = count
        request["baseline"] = baseline
        groups[key] = baseline


_CACHE_LOCK = threading.Lock()
_CORE_CACHE: WeakKeyDictionary[object, OrderedDict[tuple, str]] = WeakKeyDictionary()
_DIAGNOSIS_CACHE: WeakKeyDictionary[object, OrderedDict[tuple, str]] = WeakKeyDictionary()
_INFLIGHT_LOCKS: dict[tuple, threading.Lock] = {}
_MAX_CACHE_ENTRIES = 32
_RUNNING_CACHE_WINDOW_S = 2.0


def _lru_get(store: WeakKeyDictionary, db: object, key: tuple):
    with _CACHE_LOCK:
        bucket = store.get(db)
        if bucket is None or key not in bucket:
            return None
        bucket.move_to_end(key)
        raw = bucket[key]
    return json.loads(raw)


def _lru_put(store: WeakKeyDictionary, db: object, key: tuple, value: dict) -> None:
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    with _CACHE_LOCK:
        bucket = store.get(db)
        if bucket is None:
            bucket = OrderedDict()
            store[db] = bucket
        bucket[key] = raw
        bucket.move_to_end(key)
        while len(bucket) > _MAX_CACHE_ENTRIES:
            bucket.popitem(last=False)


def _inflight_lock(key: tuple) -> threading.Lock:
    with _CACHE_LOCK:
        lock = _INFLIGHT_LOCKS.get(key)
        if lock is None:
            if len(_INFLIGHT_LOCKS) > 128:
                _INFLIGHT_LOCKS.clear()
            lock = threading.Lock()
            _INFLIGHT_LOCKS[key] = lock
        return lock


def _event_watermark(db, job_id: str) -> tuple[int, int]:
    row = db.one("SELECT MAX(seq) AS max_seq, COUNT(*) AS cnt FROM job_events WHERE job_id=?", (job_id,))
    if row is None:
        return (0, 0)
    return (int(row["max_seq"] or 0), int(row["cnt"] or 0))


def _cached_terminal_core(service, row: dict) -> dict:
    """Reuse immutable _core projections for completed prior builds (version-keyed read-through cache)."""
    write_version = getattr(service.db, "_write_version", None)
    if write_version is None or row.get("status") not in ("done", "failed", "cancelled"):
        return _core(service, row)
    max_seq, cnt = _event_watermark(service.db, row["id"])
    key = (row["id"], row["status"], row.get("finished_at"), max_seq, cnt)
    hit = _lru_get(_CORE_CACHE, service.db, key)
    if hit is not None:
        return hit
    computed = _core(service, row)
    _lru_put(_CORE_CACHE, service.db, key, computed)
    return computed


def build_diagnosis(service, job_id, *, view="full"):
    row = service.db.one("SELECT * FROM jobs WHERE id=?", (job_id,))
    if row is None:
        raise NotFound("任务不存在")
    write_version = getattr(service.db, "_write_version", None)
    cache_key = None
    is_running = row["status"] in ("running", "pausing")
    if write_version is not None:
        max_seq, cnt = _event_watermark(service.db, job_id)
        if is_running and cnt >= 500:
            # Coalesce rapid polls of large active builds into 2-second TTL snapshots
            # so heartbeat/fact inserts do not trigger redundant multi-thousand-event decodes.
            running_bucket = int(time.monotonic() // _RUNNING_CACHE_WINDOW_S)
            cache_key = (job_id, view, row["status"], row["phase"], running_bucket)
        else:
            cache_key = (job_id, view, row["status"], row["finished_at"], row["error"], max_seq, cnt, write_version)
        hit = _lru_get(_DIAGNOSIS_CACHE, service.db, cache_key)
        if hit is not None:
            return hit

    lock = _inflight_lock((id(service.db), job_id, view)) if cache_key is not None else None
    if lock is not None:
        lock.acquire()
    try:
        if cache_key is not None:
            hit = _lru_get(_DIAGNOSIS_CACHE, service.db, cache_key)
            if hit is not None:
                return hit
        current = _core(service, dict(row), display_limit=100 if view == "display" else None)
        previous = []
        if row["kind"] == "source_build" and row["started_at"]:
            for prior in service.db.query("SELECT * FROM jobs WHERE kind='source_build' AND target_id=? AND status='done' "
                                          "AND finished_at < ? AND id != ? ORDER BY finished_at DESC, id DESC",
                                          (row["target_id"], row["started_at"], job_id)):
                previous.append(_cached_terminal_core(service, dict(prior)))
        current["baseline"] = _baselines(current, previous)
        if view == "display":
            selected = set(current["display_source"]["request_indices"])
            add_request_baselines(service.db, [request for index, request in enumerate(current["model_requests"]) if index in selected])
            # All physical sends still drive cause/count calculations. Unselected
            # sends need only those cause fields; full/default export stays intact.
            cause_fields = {"id", "phase", "kind", "completed", "http_status", "error", "retry_reason", "expected_dimension",
                            "actual_dimension", "elapsed_seconds", "no_output_wait_seconds", "retry_wait_seconds", "logical_id", "status"}
            current["model_requests"] = [request if index in selected else {key: value for key, value in request.items() if key in cause_fields}
                                         for index, request in enumerate(current["model_requests"])]
        else:
            add_request_baselines(service.db, current["model_requests"])
        current.pop("_config")
        current.pop("_mix")
        if cache_key is not None:
            _lru_put(_DIAGNOSIS_CACHE, service.db, cache_key, current)
        return current
    finally:
        if lock is not None:
            lock.release()
