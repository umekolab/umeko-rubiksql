"""Shared recovery metadata for job details and source cards."""
from datetime import UTC, datetime


def resume_metadata(db, row, *, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    retained = row["status"] == "failed" and bool(row["retained_until"]) and datetime.fromisoformat(row["retained_until"].replace("Z", "+00:00")) > now
    eligible = row["kind"] in ("source_build", "embedding_rebuild") and (row["status"] == "paused" or retained)
    saved = eligible and db.one("SELECT 1 FROM job_checkpoints WHERE job_id=? LIMIT 1", (row["id"],)) is not None
    return {"resumable": bool(saved), "retained_until": row["retained_until"],
            "retained_bytes": row["retained_bytes"], "resume_reason": row["resume_reason"]}
