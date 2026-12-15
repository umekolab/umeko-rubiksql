"""The saved-result completeness record shared by paging, Python and CSV."""
from __future__ import annotations


def result_completeness(*, saved: int, read: int, exhausted: bool, source_meta: dict,
                        identity: dict, preview: dict | None = None, error: str = "",
                        saving: bool = False, identity_valid: bool = True,
                        failure_reason: str | None = None) -> dict:
    cells = bool(source_meta.get("cells_truncated", False) or
                 source_meta.get("possibly_truncated") and source_meta.get("truncation_kind") == "cells")
    reason = ("cancelled" if error and failure_reason == "cancelled" else
              "SQL_RESULT_SAVE_FAILED" if error else
              "cells_truncated" if cells else
              "source_limited" if source_meta.get("possibly_truncated") else
              "source_mismatch" if not identity_valid else
              "sql_mismatch" if "sql" in source_meta and source_meta["sql"] != identity.get("sql") else
              "source_mismatch" if "source_id" in source_meta and source_meta["source_id"] != identity.get("source_id") else
              "row_count_mismatch" if saved != read else
              "cursor_not_exhausted" if not exhausted else None)
    complete = not saving and reason is None
    return {**identity, "status": "saving" if saving else "complete" if complete else "incomplete",
            "complete": complete, "reason": None if saving else reason,
            "saved_row_count": saved, "read_row_count": read,
            "total_row_count": read if exhausted and (not source_meta.get("possibly_truncated")
                                                        or source_meta.get("truncation_kind") == "cells") else None,
            "cursor_exhausted": exhausted, "cells_truncated": cells,
            "source_bounds": {key: source_meta[key] for key in ("possibly_truncated", "truncation_kind", "truncation_limit",
                                                                "value_accuracy", "source_result_notice") if key in source_meta},
            "preview": dict(preview or {})}


def inherit_input_completeness(record: dict, inputs: list[dict]) -> dict:
    """Keep output cardinality separate from the source rows used to derive it."""
    lineage = []
    for item in inputs:
        parent = item.get("completeness")
        if parent is None:
            lineage.append({"result_id": item["id"], "complete": False, "reason": "unknown",
                            "saved_row_count": item["row_count"], "source_bounds": {}})
        elif parent.get("input_completeness"):
            lineage.extend(parent["input_completeness"])
        else:
            lineage.append({"result_id": item["id"], **{key: parent.get(key) for key in
                ("complete", "reason", "saved_row_count", "total_row_count", "cells_truncated", "source_bounds")}})
    if not lineage:
        return record
    partial = [item for item in lineage if not item["complete"]]
    bounds = dict(record["source_bounds"])
    # Keep each source's bounds in lineage; expose the limited source's bounds
    # through legacy fields too. Counts in this record remain output counts.
    for item in partial + [item for item in lineage if item["complete"]]:
        for key, value in (item.get("source_bounds") or {}).items():
            bounds.setdefault(key, value)
    return {**record, "input_result_ids": [item["id"] for item in inputs],
            "input_completeness": lineage, "source_bounds": bounds,
            "complete": record["complete"] and not partial,
            "status": "incomplete" if partial and record["status"] == "complete" else record["status"],
            "reason": "input_incomplete" if partial and record["reason"] is None else record["reason"],
            "cells_truncated": record["cells_truncated"] or any(item.get("cells_truncated") for item in lineage)}


def result_flags(record: dict) -> dict:
    """Compatibility fields are views of the authoritative save record."""
    count = record["saved_row_count"]
    terminal = record["status"] != "saving"
    preview = record.get("preview") or {}
    return {**preview, **record.get("source_bounds", {}), "completeness": record, "row_count": count,
            "observed_row_count": record["read_row_count"], "row_count_lower_bound": count,
            "row_count_exact": record.get("total_row_count") is not None,
            "saved_result_complete": bool(record["complete"]),
            "saved_result_row_count": count if terminal else None,
            "saved_result_row_count_lower_bound": count,
            "count_status": "saving" if not terminal else "complete" if record["complete"] else
                            "source_limited" if record.get("source_bounds", {}).get("possibly_truncated") else "incomplete"}


def completeness_notice(record: dict | None) -> str:
    if not record:
        return "结果完整性未知；不能将已保存行数当作完整查询总数。"
    if record["complete"]:
        return ""
    count = record["saved_row_count"]
    if record["status"] == "saving":
        return f"结果仍在保存，已保存 {count} 行，总行数尚未知。"
    partial_inputs = [item for item in record.get("input_completeness", []) if not item["complete"]]
    if partial_inputs:
        notices = []
        for item in partial_inputs:
            bounds = item.get("source_bounds") or {}
            source_count = item["saved_row_count"]
            if bounds.get("possibly_truncated") and bounds.get("truncation_kind") != "cells":
                notices.append(f"只基于前{source_count}行（源库截断）")
            elif item.get("cells_truncated"):
                notices.append(f"基于{source_count}行输入（源单元格截断）")
            else:
                notices.append(f"只基于已保存的{source_count}行输入（{item.get('reason') or '完整性未知'}）")
        return "；".join(dict.fromkeys(notices)) + f"；Python输出{count}行，不代表完整源数据的计算结果。"
    total = record.get("total_row_count")
    extent = f"共 {total} 行中的前 {count} 行" if total is not None else f"前 {count} 行，总行数未知"
    reason = record.get("reason") or "unknown"
    cells = "；已保存的单元格内容存在截断" if record.get("cells_truncated") else ""
    return f"当前仅有部分结果：{extent}；原因：{reason}{cells}。"
