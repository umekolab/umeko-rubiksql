"""Stages of one job: the plan announced at start, with measurements only for stages actually entered."""
from __future__ import annotations

import json

TERMINAL = {"queued", "completed", "failed", "cancelled"}


def queue_started_at(db, job_id: str, created_at: str) -> str:
    """A restarted attempt queues again; prior execution is not queue time."""
    row = db.one("SELECT at FROM job_events WHERE job_id=? "
                 "AND json_extract(payload_json, '$.code') IN ('restarted','resuming','resumed') ORDER BY seq DESC LIMIT 1", (job_id,))
    return row["at"] if row else created_at


def executed_stages(db, job_id: str) -> list[dict]:
    # 被服务重启打断后自动重发的任务从头跑：只看最近一次「已自动重新发起」之后的事件，不然旧阶段会显示成已完成
    since = db.one(
        "SELECT COALESCE(MAX(seq), 0) AS seq FROM job_events WHERE job_id=? AND phase='queued' AND payload_json LIKE '%\"code\":\"restarted\"%'",
        (job_id,),
    )["seq"]
    rows = db.query(
        "SELECT phase, payload_json FROM job_events WHERE job_id=? AND seq IN "
        "(SELECT MAX(seq) FROM job_events WHERE job_id=? AND seq >= ? GROUP BY phase) ORDER BY seq",
        (job_id, job_id, since),
    )
    planned: list[str] = []
    entered: dict[str, int | None] = {}
    timings: dict[str, dict] = {}
    for row in rows:
        payload = json.loads(row["payload_json"] or "{}")
        timings.update(payload.get("stage_timings") or {})
        if row["phase"] == "queued":
            planned = list(payload.get("planned") or [])
        if row["phase"] in TERMINAL:
            continue
        # Old jobs have no per-stage measurement; do not invent one.
        if "stage_progress" in payload or row["phase"] not in entered:
            entered[row["phase"]] = payload.get("stage_progress")
    for phase, timing in timings.items():
        entered[phase] = timing.get("progress", entered.get(phase))
    # The plan already omits optional work this job will not do; old jobs have no plan.
    order = planned + [p for p in entered if p not in planned]
    return [{"phase": p, "progress": entered.get(p), "entered": p in entered,
             **({key: timings[p][key] for key in ("started_at", "elapsed_ms", "finished") if key in timings[p]} if p in timings else {})}
            for p in order]
