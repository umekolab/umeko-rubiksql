"""Private, exact dashboard submissions, saved before execution or validation.

These files are diagnostic artifacts, never model inputs or public events.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def append_submission(directory, run_id, record):
    if directory is None or not run_id:
        return
    folder = Path(directory) / run_id
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "submissions.jsonl").open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "run_id": run_id, **record},
                              ensure_ascii=False) + "\n")
