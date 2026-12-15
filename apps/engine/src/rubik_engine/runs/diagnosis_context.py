"""Capture already-local p271 metadata at run creation, never reconstruct history."""
from __future__ import annotations

from copy import deepcopy

from ..storage.db import dumps, loads, now_iso


def record_source_context(db, run_id, sources, policies):
    recorded_at = now_iso()
    snapshots = []
    for source in sources:
        policy = (policies or {}).get(source["id"])
        restricted = bool(policy and (policy.mode == "listed" or policy.deny))
        starter = (source.get("assist") or {}).get("starter") or {}
        automatic = starter.get("auto") or {}
        # Same p271 projection as Web toAssistConfig: the auto overview is newer
        # than the administrator's retained starter-question metadata.
        cache = automatic if automatic.get("overview") is not None else starter
        overview_version = cache.get("version")
        source_version = source.get("active_version")
        overview = cache.get("overview")
        reason = None
        if restricted:
            reason = "restricted_table_policy"
        elif overview_version is None:
            reason = "overview_version_not_recorded"
        elif overview_version != source_version:
            reason = "stale_overview_version"
        elif not isinstance(overview, dict):
            reason = "overview_not_recorded"
        policy_fact = {"mode": policy.mode if policy else "all", "restricted": restricted}
        if policy and policy.mode == "listed":
            policy_fact["allow"] = list(policy.allow)
        snapshots.append({"source_id": source["id"], "source_name": source["name"],
                          "source_version": source_version, "recorded_at": recorded_at,
                          "overview_version": overview_version, "overview_generated_at": cache.get("generated_at"),
                          "overview": deepcopy(overview) if reason is None else None,
                          "overview_unavailable_reason": reason, "table_policy": policy_fact})
    db.execute("INSERT INTO diagnosis_context(run_id,context_json) VALUES (?,?)", (run_id, dumps(snapshots)))


def source_context(db, run_id):
    row = db.one("SELECT context_json FROM diagnosis_context WHERE run_id=?", (run_id,))
    return loads(row["context_json"]) if row else None
