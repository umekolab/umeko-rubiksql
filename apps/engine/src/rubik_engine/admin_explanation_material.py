"""Bounded, citable admin explanation material; raw snapshots stay with their owner.

Whole facts are selected, never cut mid-string. Repeated observations become measured
groups, and candidate dependencies point at those groups rather than huge ID lists.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import datetime

MAX_MATERIAL_CHARS = 36_000
SLOWEST_LIMIT = 3
STAGE_LIMIT = 12
CORE_STAGES = ("connect", "introspect", "statistics", "sampling", "profile", "embedding",
               "write", "verify", "publish", "post_publish_generation")


def serialize_material(material):
    return json.dumps(material, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _uniform_http_status(items):
    return (items[0].get("http_status") if items and all(
        type(item.get("http_status")) is int and 100 <= item["http_status"] <= 599
        and item["http_status"] == items[0].get("http_status") for item in items) else None)


def _known_error_class(error):
    match = re.search(r"\b(?:ConnectError|ConnectTimeout|ReadTimeout|TimeoutError|HTTPStatusError|RemoteProtocolError|NetworkError|ConnectionError|gaierror)\b", str(error or ""))
    return match.group() if match else None


def _connection_classification(failed):
    """Preserve direct connection evidence and its scoped logical-request rule."""
    direct = [item.get("http_status") is None and (
        _known_error_class(item.get("error")) in {"ConnectError", "ConnectTimeout"}
        or bool(re.search(r"\b(?:all connection attempts failed|connection refused|(?:connect|connection) (?:timeout|timed out))\b",
                          str(item.get("retry_reason") or ""), re.I))) for item in failed]
    if not any(direct):
        return None
    logical_ids = {item["logical_id"] for item, recorded in zip(failed, direct)
                   if recorded and isinstance(item.get("logical_id"), str) and item["logical_id"].strip()}
    inherited = sum(not recorded and item.get("http_status") is None
                    and isinstance(item.get("logical_id"), str) and item["logical_id"] in logical_ids
                    for item, recorded in zip(failed, direct))
    classification = {"basis": "direct_error_or_same_logical_request", "direct_record_count": sum(direct),
                      "inherited_record_count": inherited, "classified_record_count": sum(direct) + inherited,
                      "inherited_semantics": "same_logical_request_not_same_underlying_error"}
    if inherited > 0:
        classification["evidence_scope_note"] = f"只有{sum(direct)}条记录直接说明连接失败；{inherited}条仅因同一逻辑请求归类，不能据此认定每条记录均有连接错误。"
    return classification


def _text(value, limit=160):
    # An omitted whole value is visibly unknown, never a misleading prefix.
    return value if isinstance(value, str) and len(value) <= limit else None


def _record(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _scalar_fields(value, fields):
    result = {}
    for field in fields.split():
        if field not in value:
            continue
        child = value.get(field)
        if child is None and field in {"source_id", "subject_id", "model", "model_id", "requested_model", "model_reported", "endpoint", "request_id", "table", "category", "error", "retry_reason", "phase", "included_in_stage", "method", "not_comparable_reason"}:
            continue
        if child is None or isinstance(child, bool) or _number(child):
            result[field] = child
        elif isinstance(child, str):
            result[field] = _text(child)
            if result[field] is None:
                result.setdefault("omitted_fields", []).append(field)
    return result


def _numbers(value, key=""):
    if _number(value):
        unit = ("张表" if key in {"table_count", "reused_count", "recomputed_count"} else
                "个阶段" if key in {"stage_count", "core_stage_count"} else
                "次" if key.endswith("sample_size") or key.endswith("count") else
                "秒" if "seconds" in key or key == "seconds" else
                "token/秒" if "tokens_per_second" in key else
                "token" if key.endswith("tokens") else
                "条" if key == "batch_size" else
                "维" if "dimension" in key else None)
        return [{"value": value, "unit": unit}] if unit else []
    if isinstance(value, dict):
        return [number for name, child in value.items()
                for number in ([{"value": child, "unit": "秒"}] if key == "breakdown" and _number(child)
                               else _numbers(child, name))]
    if isinstance(value, list):
        return [number for child in value for number in _numbers(child)]
    return []


def _fact(id_, label, kind, data, step=None):
    numbers = []
    seen = set()
    for number in _numbers(data):
        identity = (number["value"], number["unit"])
        if identity not in seen:
            seen.add(identity)
            numbers.append(number)
    return {"id": id_, "label": label, "kind": kind, "step": step,
            "data": data, "numbers": numbers}


def _category(value):
    return value if value in {"model", "embedding", "database", "waiting", "other"} else "other"


def _timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def _intervals(items):
    intervals = []
    for item in items:
        start = _timestamp(item.get("sent_at") or item.get("started_at"))
        end = _timestamp(item.get("ended_at"))
        if start is not None and end is not None and end >= start:
            intervals.append((start, end))
    if not intervals:
        return None, 0
    intervals.sort()
    left, right = intervals[0]
    total = 0.0
    for start, end in intervals[1:]:
        if start > right:
            total += right - left
            left, right = start, end
        else:
            right = max(right, end)
    return total + right - left, len(intervals)


def _sum(items, field):
    measured = [item[field] for item in items if _number(item.get(field))]
    return sum(measured) if measured else None


def _stats(items):
    starts = [(stamp, item.get("sent_at") or item.get("started_at")) for item in items
              if (stamp := _timestamp(item.get("sent_at") or item.get("started_at"))) is not None]
    ends = [(stamp, item.get("ended_at")) for item in items
            if (stamp := _timestamp(item.get("ended_at"))) is not None]
    union, measured_intervals = _intervals(items)
    return {"count": len(items), "first_at": _text(min(starts)[1], 64) if starts else None,
            "last_at": _text(max(ends)[1], 64) if ends else None,
            "interval_union_seconds": union, "wall_union_seconds": union,
            "interval_union_scope": "physical_requests_only",
            "retry_wait_interval_union_seconds": None,
            "interval_measured_count": measured_intervals,
            "summed_seconds": _sum(items, "elapsed_seconds"),
            "summed_retry_wait_seconds": _sum(items, "retry_wait_seconds"),
            "duration_semantics": "summed", "scope": "group",
            "critical_path_extra_seconds": None}


def _failed(item):
    if (_dimension_mismatch(item)
            or re.search(r"tool[_ -]?(?:support|call|format)|no[_ -]?tools", str(item.get("error") or ""), re.I)):
        return False
    return item.get("completed") is False or (_number(item.get("http_status")) and item["http_status"] >= 400)


def _dimension_mismatch(item):
    return (bool(re.search(r"dimension[_ -]?mismatch", str(item.get("error") or ""), re.I))
            or (_number(item.get("expected_dimension")) and _number(item.get("actual_dimension"))
                and item["expected_dimension"] != item["actual_dimension"]))


def _project(kind, item):
    fields = {
        "step": "id key label status started_at ended_at seconds category table error timing_recorded included_in_stage",
        "table": "name source_id reused recomputed seconds error category shared_requests",
        "model": "id logical_id kind phase model model_id requested_model model_reported endpoint request_id http_status sent_at ended_at first_delta_at first_token_at ttft_seconds ttfr_seconds elapsed_seconds reasoning_seconds generation_seconds output_duration_seconds no_output_wait_seconds input_tokens output_tokens retry_reason retry_wait_seconds timing_version completed batch_size expected_dimension actual_dimension error table step",
    }
    data = _scalar_fields(item, fields.get(kind, "id key label status seconds category error"))
    data.update(scope={"step": "stage", "table": "table", "model": "request"}.get(kind, "group"),
                duration_semantics="wall_clock", critical_path_extra_seconds=None)
    if kind == "step" and item.get("timing_recorded") is False:
        data["seconds"] = None
    if kind == "table":
        data["breakdown"] = {key: child for key, child in _record(item.get("breakdown")).items()
                             if key in {"database", "model", "embedding", "waiting", "other"} and (child is None or _number(child))}
    if kind == "model" and isinstance(item.get("baseline"), dict):
        data["baseline"] = _scalar_fields(item["baseline"], "sample_size timing_version ttfr_seconds ttfr_sample_size ttft_seconds ttft_sample_size reasoning_seconds reasoning_seconds_sample_size reasoning_tokens reasoning_tokens_sample_size elapsed_seconds elapsed_seconds_sample_size input_tokens input_tokens_sample_size output_tokens_per_second output_tokens_per_second_sample_size not_comparable_reason")
    return data


def _metric(value):
    if _number(value):
        return {"seconds": value}
    value = _record(value)
    result = _scalar_fields(value, "seconds sample_size method not_comparable_reason")
    breakdown = {key: _scalar_fields(child, "seconds sample_size method not_comparable_reason")
                 for key, child in _record(value.get("breakdown")).items()
                 if key in {"database", "model", "embedding", "waiting", "other"} and isinstance(child, dict)}
    if breakdown:
        result["breakdown"] = breakdown
    return result


def _baseline(value, names):
    value = _record(value)
    if not value:
        return None
    result = _scalar_fields(value, "seconds sample_size method not_comparable_reason")
    for section in ("stages", "tables"):
        source = value.get(section)
        pairs = ((str(item.get("name") or item.get("key") or item.get("id")), item)
                 for item in source if isinstance(item, dict)) if isinstance(source, list) else _record(source).items()
        result[section] = {}
        unavailable = []
        matched_count = 0
        for name, item in pairs:
            if name not in names:
                continue
            matched_count += 1
            if matched_count > STAGE_LIMIT + SLOWEST_LIMIT:
                continue
            if _number(item) or item is None:
                result[section][name] = item
            elif isinstance(item, dict):
                metric = _metric(item)
                if metric.get("seconds") is None and metric.get("sample_size", 0) == 0 and not metric.get("breakdown") and not metric.get("not_comparable_reason"):
                    unavailable.append(name)
                else:
                    result[section][name] = metric
        if unavailable:
            result[f"unavailable_{section}"] = {"keys": unavailable, "count": len(unavailable),
                                               "seconds": None, "sample_size": 0,
                                               "reason": "这些指标没有记录可比测量；不代表其他范围没有基线"}
        if matched_count > STAGE_LIMIT + SLOWEST_LIMIT:
            result[f"omitted_{section}_metric_count"] = matched_count - STAGE_LIMIT - SLOWEST_LIMIT
    return result


def _embedded_baseline(baseline, section, name):
    baseline = _record(baseline)
    source = baseline.get(section)
    if isinstance(source, list):
        metric = next((item for item in source if isinstance(item, dict)
                       and name in (item.get("key"), item.get("id"), item.get("name"))), None)
    else:
        metric = _record(source).get(name)
    if _number(metric):
        return {"seconds": metric}
    if isinstance(metric, dict) and not metric.get("not_comparable_reason"):
        return _metric(metric)
    return None


def _stage_baseline_excess(data):
    baseline = _record(data.get("baseline"))
    if (data.get("scope") == "stage" and data.get("timing_recorded") is not False
            and _number(data.get("seconds")) and _number(baseline.get("seconds"))
            and not baseline.get("not_comparable_reason")):
        data["baseline_excess_seconds"] = data["seconds"] - baseline["seconds"]
        data["baseline_excess_semantics"] = "local_baseline_difference_not_critical_path_or_run_extra"


def _question_matches(lowered, ids=(), names=()):
    return (any(isinstance(token, str) and 0 < len(token) <= 160
                and re.search(r"(?<![a-z0-9_-])" + re.escape(token.casefold()) + r"(?![a-z0-9_-])", lowered) for token in ids)
            or any(isinstance(token, str) and 0 < len(token) <= 160 and token.casefold() in lowered for token in names))


def _explanation_focus(material, facts, baseline, chosen_candidates):
    """Index the already-recorded main explanation; references remain explicit."""
    available = {item["id"]: item for item in material["evidence"]}
    candidates = material["candidates"]
    main = candidates[0] if candidates else {}
    direct = [main.get("id"), *_list(main.get("evidence_ids"))]
    refs = ["summary"]
    category = main.get("category")
    failure_groups = [item["id"] for item in material["evidence"] if item["kind"] == "failure_group"
                      and (category not in {"model", "embedding"} or item["data"].get("category") == category)]
    category_group = f"category-{category}"
    failure_refs = ([category_group] if category_group in available and available[category_group]["data"].get("failed_count", 0) > 0 else []) + failure_groups[:1]
    done = facts.get("status") == "done"
    build = facts.get("kind") == "build"
    baseline = _record(baseline)
    global_comparable = _number(baseline.get("seconds")) and not baseline.get("not_comparable_reason")
    lowered = (material.get("question") or "").casefold()
    targets = []
    for id_, item in available.items():
        data = item["data"]
        names = [data.get("name"), data.get("key"), data.get("label")] if item["kind"] in {"step", "table"} else []
        if _question_matches(lowered, [id_, data.get("id")], names):
            targets += [id_, *_list(data.get("evidence_ids"))]
            if data.get("source_evidence_id"):
                targets.append(data["source_evidence_id"])
    if targets:
        kind, refs = "targeted_facts", ["summary", *targets]
    elif _number(facts.get("paused_seconds")) and facts["paused_seconds"] > 0:
        kind, refs = "pause_excluded", ["summary", "pauses"]
    elif done and build and "recorded_context" in available:
        kind, refs = "recorded_reuse", ["summary", "recorded_context", "baseline"]
    elif facts.get("status") in {"failed", "timeout", "timed_out"}:
        kind = "recorded_failure"
        refs += failure_refs
        for status in ("failed", "skipped"):
            step_id = next((item["id"] for item in material["evidence"] if item["kind"] == "step"
                            and item["data"].get("status") == status), None)
            if step_id is not None:
                refs.append(step_id)
        if not failure_groups:
            refs += direct
            refs += [item["id"] for item in material["evidence"] if item["kind"] in {"model", "step"}
                     and (item["data"].get("error") or item["data"].get("status") in {"failed", "timeout", "timed_out"})]
    elif main.get("basis") == "baseline_comparison":
        kind, refs = "local_baseline_comparison", ["summary", *direct]
    elif done and build and not global_comparable:
        kind, refs = "recorded_stage_wall_clock", ["summary", "stage-wall-overview"]
    elif (done and global_comparable and main.get("basis") == "recorded_observation" and failure_groups
          and chosen_candidates and chosen_candidates[0].get("id") in {"model-failures", "embedding-failures"}):
        kind, refs = "recorded_request_failure", ["summary", *failure_refs]
    else:
        kind, refs = "recorded_observation", ["summary", *direct]
    required_ids = list(dict.fromkeys(id_ for id_ in refs if id_ in available))
    focus = {"kind": kind, "required_evidence_ids": required_ids}
    if kind == "recorded_failure":
        boundaries = []
        for id_ in required_ids:
            item = available[id_]
            classification = _record(item["data"].get("connection_classification"))
            note = classification.get("evidence_scope_note")
            if (item["kind"] == "failure_group" and classification.get("inherited_record_count", 0) > 0
                    and isinstance(note, str)):
                boundaries.append({"evidence_id": id_, "evidence_scope_note": note})
        if boundaries:
            focus["scope_boundary"] = boundaries[:2]
    if kind == "local_baseline_comparison":
        focus["category"] = category
        table = next((available[id_]["data"].get("name") for id_ in required_ids if available[id_]["kind"] == "table"), None)
        if table is not None:
            focus["table"] = table
    return focus


def build_material(body):
    """Select facts under an exact Unicode JSON budget, with mandatory cause groups."""
    facts = _record(body.get("facts"))
    question = _text(body.get("question"), 4000)
    evidence = [_record(item) for item in _list(body.get("evidence") or facts.get("evidence"))]
    by_id = {item.get("id"): item for item in evidence if isinstance(item.get("id"), str)}
    steps = [_record(item) for item in _list(facts.get("steps"))]
    tables = [_record(item) for item in _list(facts.get("tables"))]
    requests = [_record(item) for item in _list(facts.get("model_requests"))]

    def failure(item):
        status = item.get("http_status")
        probe_not_called = (facts.get("tool_support") is False and item.get("kind") != "embedding"
                            and _number(status) and 200 <= status < 300)
        return _failed(item) and not probe_not_called

    def recovery(category, failed):
        successful = [(i, item) for i, item in enumerate(requests)
                      if ("embedding" if item.get("kind") == "embedding" else "model") == category
                      and item.get("completed") is True and not failure(item) and not _dimension_mismatch(item)]
        failure_times = [_timestamp(item.get("ended_at")) for item in failed]
        recorded_successes = [(i, item) for i, item in successful if _timestamp(item.get("ended_at")) is not None]
        if failed and all(stamp is not None for stamp in failure_times):
            last_failure = max(failure_times)
            recovered = next(((i, item) for i, item in recorded_successes if _timestamp(item.get("ended_at")) > last_failure), None)
            if recovered is not None or len(recorded_successes) == len(successful):
                return {"recovered_after_last_failure": recovered is not None,
                        "recovery_request_id": _text(recovered[1].get("id")) if recovered else None,
                        "recovery_evidence_id": f"model-{recovered[0] + 1}" if recovered else None,
                        "recovery_order_basis": "recorded_request_end_times"}
        failed_ids = {item.get("id") for item in failed if isinstance(item.get("id"), str)}
        last_index = max((i for i, item in enumerate(requests) if item.get("id") in failed_ids), default=-1)
        if last_index < 0:
            return {"recovered_after_last_failure": None}
        recovered = next(((i, item) for i, item in successful if i > last_index), None)
        return {"recovered_after_last_failure": recovered is not None,
                "recovery_request_id": _text(recovered[1].get("id")) if recovered else None,
                "recovery_evidence_id": f"model-{recovered[0] + 1}" if recovered else None,
                "recovery_order_basis": "complete_recorded_request_order"}
    material = {"question": question, "cause": None, "candidates": [], "evidence": [], "recorded_context": [],
                "semantics": {"critical_path_extra_seconds": None,
                              "baseline_excess_seconds": "local_baseline_difference_not_critical_path_or_run_extra"},
                "selection": {"source_step_count": len(steps), "source_table_count": len(tables),
                              "source_request_count": len(requests), "omitted_optional_fact_count": 0}}
    admitted = set()
    required = set()

    def add(fact, mandatory=False):
        if mandatory:
            required.add(fact["id"])
        if fact["id"] in admitted:
            return True
        material["evidence"].append(fact)
        if not mandatory and len(serialize_material(material)) > MAX_MATERIAL_CHARS - 2000:
            material["evidence"].pop()
            material["selection"]["omitted_optional_fact_count"] += 1
            return False
        admitted.add(fact["id"])
        return True

    summary_fields = "id kind subject_id source_id model endpoint status started_at ended_at total_seconds active_seconds paused_seconds error error_category tool_support usage_reporting expected_dimension actual_dimension"
    summary = _scalar_fields(facts, summary_fields)
    summary.update(scope="run", duration_semantics="wall_clock", critical_path_extra_seconds=None,
                   recorded_step_count=len(steps), core_stage_count=len({step.get("key") for step in steps if step.get("key") in CORE_STAGES}),
                   table_count=len(tables), physical_request_count=len(requests),
                   http_success_request_count=sum(_number(item.get("http_status")) and 200 <= item["http_status"] < 300 for item in requests),
                   failed_request_count=sum(failure(item) for item in requests),
                   dimension_validation_failure_count=sum(_dimension_mismatch(item) for item in requests),
                   reused_count=sum(item.get("reused") is True for item in tables),
                   recomputed_count=sum(item.get("recomputed") is True for item in tables))
    summary["request_http_status"] = _uniform_http_status(requests)
    missing = _list(facts.get("not_recorded"))
    summary["not_recorded"] = [item for item in missing[:10] if _text(item) is not None]
    summary["not_recorded_omitted_count"] = len(missing) - len(summary["not_recorded"])
    add(_fact("summary", "操作总览", "summary", summary), True)
    if facts.get("kind") == "build" and summary["reused_count"] > 0:
        context = {"scope": "run", "reused_count": summary["reused_count"], "recomputed_count": summary["recomputed_count"],
                   "source_evidence_id": "summary",
                   "text": f"这次构建记录到复用{summary['reused_count']}张表、重算{summary['recomputed_count']}张表。"}
        add(_fact("recorded_context", "本次复用事实", "reuse_summary", context), True)
        material["recorded_context"].append({"evidence_id": "recorded_context", "reused_count": summary["reused_count"],
                                              "recomputed_count": summary["recomputed_count"],
                                              "semantics": "recorded_reuse_counts_no_saved_time_or_speed_claim"})

    # At most five category buckets, independent of request count and error text size.
    grouped = defaultdict(list)
    for request in requests:
        grouped["embedding" if request.get("kind") == "embedding" else "model"].append(request)
    for category, items in grouped.items():
        data = _stats(items)
        data.update(category=category, failed_count=sum(failure(item) for item in items),
                    successful_count=sum(item.get("completed") is True for item in items))
        data.update(recovery(category, [item for item in items if failure(item)]))
        add(_fact(f"category-{category}", f"{category}请求累计", "category_summary", data), True)
        # Failure groups are bounded by category and HTTP class; unknown errors stay unknown.
        failures = defaultdict(list)
        for item in items:
            if failure(item):
                status = item.get("http_status")
                bucket = f"{int(status) // 100}xx" if _number(status) and 100 <= status < 600 else "transport"
                failures[bucket].append(item)
        for bucket, failed in failures.items():
            data = _stats(failed)
            measured = [item.get("elapsed_seconds") if _number(item.get("elapsed_seconds")) else item.get("no_output_wait_seconds") for item in failed]
            values = [value for value in measured if _number(value)]
            cost = sum(values) if values else None
            wait = data["summed_retry_wait_seconds"]
            data.update(category=category, http_class=bucket, summed_failure_seconds=cost,
                        summed_failure_retry_wait_seconds=(cost or 0) + (wait or 0) if cost is not None or wait is not None else None,
                        failure_duration_measured_count=len(values),
                        first_request_id=_text(failed[0].get("id")), last_request_id=_text(failed[-1].get("id")),
                        example_error=_text(failed[0].get("error")), example_retry_reason=_text(failed[0].get("retry_reason")),
                        uniform_http_status=_uniform_http_status(failed))
            error = str(failed[0].get("error") or "")
            error_classes = {_known_error_class(item.get("error")) for item in failed}
            data.update(uniform_error_class=next(iter(error_classes)) if len(error_classes) == 1 else None,
                        example_error_omitted=bool(error) and _text(error) is None)
            connection_classification = _connection_classification(failed)
            if connection_classification is not None:
                data["connection_classification"] = connection_classification
            data.update(recovery(category, failed))
            add(_fact(f"failure-{category}-{bucket}", f"{category}传输或服务失败记录", "failure_group", data), True)

    # All mandatory candidate dependencies are represented, even when their raw IDs
    # alone exceed the entire budget. Never preserve a dangling dependency prefix.
    candidates = [_record(item) for item in _list(body.get("candidates") or facts.get("candidates"))]
    chosen_candidates = candidates[:2]
    cause_names = set()
    for candidate in chosen_candidates:
        for id_ in _list(candidate.get("evidence_ids")):
            source = _record(by_id.get(id_))
            data = _record(source.get("data"))
            for name in (data.get("key"), data.get("id"), data.get("name")):
                if isinstance(name, str) and len(name) <= 160:
                    cause_names.add(name)
    # A cited baseline retains the exact metrics of the cause's stage/table.
    baseline_value = facts.get("baseline") or _record(by_id.get("baseline")).get("data")
    baseline = _baseline(baseline_value, cause_names)
    if baseline is not None:
        add(_fact("baseline", "可比历史记录", "baseline", {**baseline, "scope": "run", "duration_semantics": "wall_clock"}), True)
    cause_support_groups = []
    for index, candidate in enumerate(chosen_candidates):
        groups = defaultdict(list)
        dependencies = candidate.get("evidence_ids") or []
        missing = 0
        refs = []
        for id_ in dependencies:
            if id_ in admitted:
                if id_ not in refs:
                    refs.append(id_)
                continue
            item = by_id.get(id_)
            if item:
                kind = item.get("kind") if item.get("kind") in {"model", "step", "table", "baseline"} else "other"
                groups[kind].append(item)
            else:
                missing += 1
        for kind, sources in groups.items():
            items = [_record(source.get("data")) for source in sources]
            if len(items) == 1 and kind in {"step", "table", "model"}:
                source = sources[0]
                id_ = source["id"]
                data = _project(kind, items[0])
                if kind == "step":
                    data["baseline"] = _embedded_baseline(baseline_value, "stages", items[0].get("key"))
                    _stage_baseline_excess(data)
                add(_fact(id_, _text(source.get("label")) or "原因依据", kind,
                          data, source.get("step") if _number(source.get("step")) else None), True)
                refs.append(id_)
                continue
            id_ = f"cause-support-{index + 1}-{kind}"
            data = _stats(items)
            data.update(source_kind=kind, category=_text(candidate.get("category")),
                        failed_count=sum(failure(item) for item in items),
                        summed_stage_seconds=_sum(items, "seconds"),
                        first_source_id=_text(items[0].get("id") or items[0].get("name") or items[0].get("key")),
                        last_source_id=_text(items[-1].get("id") or items[-1].get("name") or items[-1].get("key")))
            if kind == "model" and candidate.get("category") in {"model", "embedding"}:
                data.update(recovery(candidate["category"], [item for item in items if failure(item)]))
            # A single stage/table remains directly identifiable for scoped citations.
            if len(items) == 1 and kind in {"step", "table"}:
                data.update(_project(kind, items[0]))
            source_ids = [source.get("id") for source in sources]
            prior = next((prior_id for prior_sources, prior_data, prior_id in cause_support_groups
                          if prior_sources == source_ids and prior_data == data), None)
            if prior is None:
                add(_fact(id_, "原因依据汇总", "cause_support", data), True)
                cause_support_groups.append((source_ids, data, id_))
            refs.append(prior or id_)
        text = _text(candidate.get("text"), 700)
        if text is None:
            text = "程序记录了该类原因；原说明过长，须结合所引完整聚合事实解释，不能推断未测量的额外墙钟耗时。"
        compact = _scalar_fields(candidate, "category label excess_seconds")
        compact["id"] = f"cause-{index + 1}"
        compact["basis"] = "baseline_comparison" if candidate.get("factual") is False else "recorded_observation"
        compact.update(text=text, evidence_ids=refs, missing_dependency_count=missing,
                       critical_path_extra_seconds=None)
        material["candidates"].append(compact)
        add(_fact(f"cause-{index + 1}", _text(candidate.get("label")) or "程序原因", "computed_cause",
                  {key: value for key, value in {**compact, "scope": "group", "duration_semantics": None}.items()
                   if key not in {"text", "label"}}), True)
    cause = _text(body.get("cause") or facts.get("cause"), 1200)
    material["cause"] = cause or " ".join(item["text"] for item in material["candidates"]) or None

    # Pause intervals come from observed pause/resume events; an unfinished pause
    # has unknown duration. Retain bounded endpoints and aggregate every interval.
    pause_intervals = []
    open_pause = None
    for event in _list(facts.get("events")):
        event = _record(event)
        nested = _record(event.get("data"))
        name = str(event.get("event") or event.get("type") or event.get("kind") or "").lower()
        at = event.get("at") or event.get("created_at") or nested.get("at")
        if name in {"paused", "pause", "job.paused", "build.paused"} and open_pause is None:
            open_pause = at
        elif name in {"resumed", "resume", "job.resumed", "build.resumed"} and open_pause is not None:
            pause_intervals.append({"started_at": _text(open_pause, 64), "ended_at": _text(at, 64)})
            open_pause = None
    if pause_intervals or open_pause is not None or facts.get("paused_seconds") is not None:
        data = _stats(pause_intervals)
        data.update(scope="run", duration_semantics="wall_clock", paused_seconds=facts.get("paused_seconds"),
                    interval_union_scope="recorded_pause_intervals",
                    intervals=pause_intervals[:3], open_pause_started_at=_text(open_pause),
                    omitted_interval_count=max(0, len(pause_intervals) - 3))
        add(_fact("pauses", "暂停记录", "pause_summary", data), True)

    # Prioritize exact IDs/names mentioned in the question, then measured slowest
    # facts. Sorting never changes the original evidence IDs.
    lowered = (question or "").casefold()
    selected_names = set(cause_names)
    for kind, items, limit in (("step", steps, STAGE_LIMIT), ("table", tables, SLOWEST_LIMIT), ("model", requests, SLOWEST_LIMIT)):
        prefix = {"step": "step", "table": "table", "model": "model"}[kind]
        indexed = list(enumerate(items, 1))

        def targeted(pair):
            ordinal, item = pair
            ids = [f"{prefix}-{ordinal}", item.get("id")]
            names = [item.get("name"), item.get("key"), item.get("label"), item.get("table")]
            return _question_matches(lowered, ids, names)

        indexed.sort(key=lambda pair: (not targeted(pair), -float(pair[1].get("elapsed_seconds" if kind == "model" else "seconds") or 0)
                                      if _number(pair[1].get("elapsed_seconds" if kind == "model" else "seconds")) else 0))
        selected = indexed[:limit if kind != "step" else SLOWEST_LIMIT]
        if kind == "step":
            for key in CORE_STAGES:
                matching = [(ordinal, item) for ordinal, item in enumerate(items, 1) if item.get("key") == key]
                if not matching:
                    continue
                if len(matching) == 1:
                    if matching[0] not in selected:
                        selected.append(matching[0])
                    continue
                # Repeated core-stage records retain their true observed union;
                # no per-request sum is presented as stage wall-clock time.
                stage_items = [item for _, item in matching]
                union, measured_count = _intervals(stage_items)
                data = {"scope": "stage", "key": key, "label": _text(stage_items[0].get("label")),
                        "count": len(stage_items), "seconds": union, "interval_measured_count": measured_count,
                        "duration_semantics": "wall_clock", "critical_path_extra_seconds": None,
                        "included_in_stage": _text(stage_items[0].get("included_in_stage"))}
                if measured_count == len(stage_items):
                    data["baseline"] = _embedded_baseline(baseline_value, "stages", key)
                    _stage_baseline_excess(data)
                add(_fact(f"stage-{key}", _text(stage_items[0].get("label")) or key, "step", data), True)
        for ordinal, item in selected:
            id_ = f"{prefix}-{ordinal}"
            data = _project(kind, item)
            if kind in {"step", "table"}:
                data["baseline"] = _embedded_baseline(baseline_value, "stages" if kind == "step" else "tables",
                                                      item.get("key") if kind == "step" else item.get("name"))
                _stage_baseline_excess(data)
            if kind in {"step", "table"} and id_ in admitted:
                # Cause dependencies can select a stage before the detail pass.
                existing = next(entry for entry in material["evidence"] if entry["id"] == id_)
                existing["data"]["baseline"] = data["baseline"]
                _stage_baseline_excess(existing["data"])
                existing["numbers"] = _fact(existing["id"], existing["label"], existing["kind"], existing["data"])["numbers"]
            label = _text(item.get("label") or item.get("name")) or f"{prefix}记录"
            if add(_fact(id_, label, kind, data, ordinal if kind == "step" else item.get("step") if _number(item.get("step")) else None), kind == "step" and item.get("key") in CORE_STAGES):
                selected_names.update(value for value in (item.get("key"), item.get("id"), item.get("name")) if isinstance(value, str) and len(value) <= 160)

    ranked_stages = []
    nested_stages = []
    for key in CORE_STAGES:
        matching = [(i, step) for i, step in enumerate(steps, 1) if step.get("key") == key]
        if not matching:
            continue
        parents = {step.get("included_in_stage") for _, step in matching if step.get("included_in_stage")}
        if parents:
            nested_stages.append({"key": key, "included_in_stage": sorted(_text(parent) for parent in parents if _text(parent))[:3]})
            continue
        if len(matching) == 1:
            ordinal, step = matching[0]
            seconds = step.get("seconds") if step.get("timing_recorded") is not False and _number(step.get("seconds")) else None
            evidence_id = f"step-{ordinal}"
        else:
            union, measured_count = _intervals([step for _, step in matching])
            seconds = union if measured_count == len(matching) else None
            evidence_id = f"stage-{key}"
        if seconds is not None:
            ranked_stages.append({"key": key, "label": _text(matching[0][1].get("label")),
                                  "seconds": seconds, "evidence_id": evidence_id,
                                  "included_in_stage": None})
    if ranked_stages:
        ranked_stages.sort(key=lambda row: row["seconds"], reverse=True)
        add(_fact("stage-wall-overview", "主要已记录阶段用时", "stage_wall_overview",
                  {"scope": "group", "duration_semantics": "wall_clock", "stage_count": len(ranked_stages),
                   "ranking_basis": "recorded_non_nested_core_stage_wall_clock",
                   "top_stages": ranked_stages[:3], "excluded_nested_stages": nested_stages,
                   "summed_seconds": None, "critical_path_extra_seconds": None}), True)

    # Category buckets include every step; they explicitly do not add nested stage
    # seconds into run wall time. Unknown timing remains unknown.
    stage_groups = defaultdict(list)
    for step in steps:
        stage_groups[_category(step.get("category"))].append(step)
    for category, items in stage_groups.items():
        data = {"scope": "group", "duration_semantics": "summed", "category": category,
                "count": len(items), "measured_count": sum(_number(item.get("seconds")) and item.get("timing_recorded") is not False for item in items),
                "summed_seconds": _sum([item for item in items if item.get("timing_recorded") is not False], "seconds"),
                "includes_nested_stages": any(item.get("included_in_stage") for item in items),
                "critical_path_extra_seconds": None}
        add(_fact(f"stages-{category}", f"{category}阶段累计", "category_summary", data))
    baseline = _baseline(baseline_value, selected_names)
    if baseline is not None:
        entry = _fact("baseline", "可比历史记录", "baseline", {**baseline, "scope": "run", "duration_semantics": "wall_clock"})
        if "baseline" in admitted:
            previous = next(item for item in material["evidence"] if item["id"] == "baseline")
            before = previous.copy()
            previous.update(entry)
            if len(serialize_material(material)) > MAX_MATERIAL_CHARS - 1000:
                previous.clear()
                previous.update(before)
        else:
            add(entry)
    # Insert the explicit decision last; it does not substitute for its facts.
    material["explanation_focus"] = _explanation_focus(material, facts, baseline_value, chosen_candidates)
    required.update(material["explanation_focus"]["required_evidence_ids"])
    # Reserve guaranteed space for truthful omissions, including overlong question.
    material["selection"]["question_omitted"] = question is None and body.get("question") is not None
    # Later mandatory stages may consume reserved space. Remove only complete
    # optional facts, retaining every cause dependency and fixed core stage.
    for entry in list(reversed(material["evidence"])):
        if len(serialize_material(material)) <= MAX_MATERIAL_CHARS - 200:
            break
        if entry["id"] not in required:
            material["evidence"].remove(entry)
            material["selection"]["omitted_optional_fact_count"] += 1
    # Oversized descriptive fields are optional examples, not measurements.
    # Remove each whole field with an explicit receipt, keeping every required
    # fact ID, stage key, numeric measurement and cause dependency intact.
    if len(serialize_material(material)) > MAX_MATERIAL_CHARS - 200:
        for entry in material["evidence"]:
            data = entry["data"]
            for field in ("error", "retry_reason", "example_error", "example_retry_reason", "endpoint", "requested_model", "model_id", "model", "label", "baseline_excess_semantics"):
                if isinstance(data.get(field), str):
                    data.pop(field)
                    data.setdefault("omitted_fields", []).append(field)
            if len(entry["label"]) > 64:
                label = data.get("key") or data.get("name") or entry["id"]
                entry["label"] = label if len(label) <= 64 else entry["id"]
                data.setdefault("omitted_fields", []).append("display_label")
            for field in ("started_at", "ended_at", "sent_at"):
                if isinstance(data.get(field), str) and _timestamp(data[field]) is None:
                    data.pop(field)
                    data.setdefault("omitted_fields", []).append(field)
            if entry["kind"] == "computed_cause":
                data.pop("text", None)  # identical complete text remains in candidates
    material["selection"]["selected_evidence_count"] = len(material["evidence"])
    if len(serialize_material(material)) > MAX_MATERIAL_CHARS:
        raise ValueError("mandatory admin explanation material exceeds character budget")
    return material
