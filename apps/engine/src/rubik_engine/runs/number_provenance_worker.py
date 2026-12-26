"""On-demand number matching in owned children, with a result-retained cache.

The engine reads completed-run identity and maintains a bounded cell-only cache.
Matching and saved-result scans execute in the read-only child, never in its
event loop or thread pool. Cache identities use ordinary run metadata.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from urllib.parse import quote

from ..errors import Conflict, Gone, NotFound
from ..concurrency.pools import resolve_pool_sizes
from ..concurrency.pools import save_in_pool
from .number_matching import MATCHER_VERSION

CACHE_VERSION = 4  # Compact cells only; legacy full-row caches are not reused.
MAX_CACHE_BYTES = 2 * 1024 * 1024
log = logging.getLogger(__name__)


def worker_command(executable: str | None = None, *, frozen: bool | None = None) -> list[str]:
    """Return the child command usable in source and PyInstaller builds."""
    executable = executable or sys.executable
    frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    if frozen:
        return [executable, "number-provenance"]
    # Use -c instead of -m because the release build may compile this module
    # as an extension where runpy cannot obtain a code object.
    return [executable, "-c", WORKER_LAUNCH]


def completed_identity(db, run_id: str) -> dict:
    row = db.one("SELECT id,status,created_at,finished_at FROM runs WHERE id=?", (run_id,))
    if row is None:
        raise NotFound("run 不存在")
    if row["status"] != "done":
        raise Conflict("数字来源在回答完成后可查询", code="run_not_finished")
    done = db.one("SELECT seq FROM run_events WHERE run_id=? AND type='done' ORDER BY seq DESC LIMIT 1", (run_id,))
    if done is None:
        raise Gone("原始运行结果已过期，无法重建数字来源", code="number_provenance_expired")
    return {"id": row["id"], "created_at": row["created_at"], "finished_at": row["finished_at"],
            "done_seq": done["seq"] if done else None}


class NumberProvenanceWorkers:
    def __init__(self, db, data_dir: Path, settings=None) -> None:
        self.db = db
        self.data_dir = Path(data_dir)
        self._tasks: dict[str, asyncio.Task] = {}
        # Reuse the product's CPU/run/memory admission and administrator override.
        # This queue contains explicit user requests only, never answer-path work.
        self._slots = asyncio.Semaphore(resolve_pool_sizes(settings)["python"])
        self._closing = False

    def _path(self, run_id: str) -> Path:
        return self.data_dir / "number-provenance" / (quote(run_id, safe="") + ".json")

    def _read_cache(self, run_id: str, identity: dict) -> dict | None:
        try:
            if self._path(run_id).stat().st_size > MAX_CACHE_BYTES:
                self._path(run_id).unlink(missing_ok=True)
                return None
            cached = json.loads(self._path(run_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (cached.get("cache_version") == CACHE_VERSION and cached.get("run") == identity
                and cached.get("result", {}).get("matcher_version") == MATCHER_VERSION):
            return cached["result"]
        self._path(run_id).unlink(missing_ok=True)
        return None

    def _request(self, run_id: str) -> asyncio.Task | None:
        """Start only for an explicit GET; duplicate requests share this task."""
        if self._closing:
            return None
        task = self._tasks.get(run_id)
        if task is None:
            task = asyncio.create_task(self._compute(run_id), name=f"number-provenance:{run_id}")
            self._tasks[run_id] = task
            task.add_done_callback(lambda finished: self._finished(run_id, finished))
        return task

    def _finished(self, run_id: str, task: asyncio.Task) -> None:
        if self._tasks.get(run_id) is task:
            self._tasks.pop(run_id, None)
        if not task.cancelled() and task.exception() is not None:
            # Matching errors must not change the already-delivered answer.
            log.warning("Number provenance worker failed for run %s", run_id)

    async def get(self, run_id: str) -> dict:
        task = self._request(run_id)
        if task is None:
            raise Conflict("查询服务正在关闭", code="engine_stopping")
        return await asyncio.shield(task)

    async def _compute(self, run_id: str) -> dict:
        identity = await save_in_pool(completed_identity, self.db, run_id)
        cached = await save_in_pool(self._read_cache, run_id, identity)
        if cached is not None:
            return cached
        async with self._slots:
            env = os.environ.copy()
            env["PYTHON_DOTENV_DISABLED"] = "1"
            source_root = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = source_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            # A frozen PyInstaller executable does not implement Python's
            # ``-c`` switch.  Route it through rubik.py's explicit
            # ``number-provenance`` subcommand, while source mode keeps the
            # import-based launcher so this worker also works from a wheel.
            command = worker_command()
            launching = asyncio.create_task(asyncio.create_subprocess_exec(
                *command,
                "--database", str(self.db.path.resolve()), "--data-dir", str(self.data_dir.resolve()),
                "--run-id=" + run_id, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                stdin=asyncio.subprocess.DEVNULL, env=env, **options))
            process = None
            try:
                process = await asyncio.shield(launching)
                output, _ = await process.communicate()
                if process.returncode != 0:
                    raise Conflict("数字来源计算失败，请重试", code="number_provenance_failed")
                try:
                    result = json.loads(output)
                    if not isinstance(result, dict) or result.get("matcher_version") != MATCHER_VERSION:
                        raise ValueError("invalid provenance output")
                except (ValueError, TypeError) as exc:
                    raise Conflict("数字来源结果不可用，请重试", code="number_provenance_failed") from exc
                await save_in_pool(self._write_cache, run_id, identity, result)
                return result
            finally:
                # Shield spawn so cancellation cannot lose ownership of a child
                # that was created just as engine shutdown began.
                if process is None:
                    process = await launching
                if process.returncode is None:
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
                    # A canceled communicate may have left a full stdout pipe.
                    # Drain it while reaping; wait() alone can block on pipe EOF.
                    await process.communicate()
                self._path(run_id).with_suffix(f".{process.pid}.tmp").unlink(missing_ok=True)

    def _write_cache(self, run_id: str, identity: dict, result: dict) -> None:
        encoded = json.dumps({"cache_version": CACHE_VERSION, "run": identity, "result": result}, ensure_ascii=False).encode("utf-8")
        # Large responses remain available to the caller, without an oversized
        # persistent copy or silently dropping any number/source from the result.
        if len(encoded) > MAX_CACHE_BYTES:
            return
        try:
            if completed_identity(self.db, run_id) != identity:
                return  # Cleanup raced this on-demand request.
        except (Gone, NotFound):
            return
        target = self._path(run_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(f".{os.getpid()}.tmp")
        try:
            temporary.write_bytes(encoded)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    async def stop(self) -> None:
        self._closing = True
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def cleanup_cache(db, data_dir: Path, cutoff: str, expired: list[str]) -> int:
    """Apply the existing run-result cutoff, including legacy/orphan cache files."""
    directory = Path(data_dir) / "number-provenance"
    removed = 0
    expired_ids = set(expired)
    for path in directory.glob("*"):
        if path.suffix not in {".json", ".tmp"} or not path.is_file():
            continue
        from urllib.parse import unquote
        run_id = unquote(path.stem if path.suffix == ".json" else path.name.rsplit(".", 2)[0])
        row = db.one("SELECT created_at,status FROM runs WHERE id=?", (run_id,))
        legacy = False
        if path.suffix == ".json":
            try:
                legacy = path.stat().st_size > MAX_CACHE_BYTES or json.loads(path.read_text(encoding="utf-8")).get("cache_version") != CACHE_VERSION
            except (OSError, ValueError, AttributeError):
                legacy = True
        if legacy or run_id in expired_ids or row is None or (row["created_at"] < cutoff and row["status"] not in {"running", "suspended"}):
            path.unlink(missing_ok=True)
            removed += 1
    return removed


class ReadOnlyDatabase:
    """The matcher needs query/one, not Database's migrations or write methods."""
    def __init__(self, path: Path) -> None:
        self.connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        self.connection.row_factory = sqlite3.Row

    def query(self, sql: str, params=()) -> list[sqlite3.Row]:
        return self.connection.execute(sql, params).fetchall()

    def one(self, sql: str, params=()) -> sqlite3.Row | None:
        return self.connection.execute(sql, params).fetchone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    # Set before importing the matcher or any optional library it may use.
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    from .number_provenance import number_provenance

    db = ReadOnlyDatabase(args.database)
    try:
        completed_identity(db, args.run_id)
        result = number_provenance(db, args.data_dir, args.run_id)
        # IPC is a pipe: no whole response/oversized temporary result is stored.
        sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
    finally:
        db.connection.close()


WORKER_LAUNCH = "from rubik_engine.runs.number_provenance_worker import main; main()"

if __name__ == "__main__":
    main()
