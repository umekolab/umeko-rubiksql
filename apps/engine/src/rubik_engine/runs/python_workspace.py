"""Fresh, OS-isolated Python analyses over complete, scope-checked saved inputs.

Platform backends enforce access and resource limits. This host stages JSONL
only; it neither inspects model code nor imports objects produced by that code.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import threading


DEFAULTS = {
    "enabled": True, "backend": "auto", "runtime_python": "", "cgroup_root": "",
    "jobs_root": None, "service_timeout_seconds": 5.0, "wsl_distro": None,
    "max_processes": 8,
    "memory_bytes": 2 * 1024**3, "cpu_seconds": 60.0, "wall_seconds": 120.0,
    "startup_seconds": 300.0, "startup_cpu_seconds": 60.0,
    "max_input_bytes": 512 * 1024**2, "max_output_bytes": 512 * 1024**2,
}


def commit_headroom() -> int:
    """Available host commit on Windows; available RAM+swap on Linux."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PerformanceInfo(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "commit_total", "commit_limit", "commit_peak", "physical_total", "physical_available",
                    "system_cache", "kernel_total", "kernel_paged", "kernel_nonpaged", "page_size")] + [
                (name, wintypes.DWORD) for name in ("handles", "processes", "threads")]

        state = PerformanceInfo()
        state.size = ctypes.sizeof(state)
        if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(state), state.size):
            raise OSError("Cannot read host commit headroom")
        return (state.commit_limit - state.commit_total) * state.page_size
    if sys.platform.startswith("linux"):
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0]) * 1024
        return values["MemAvailable"] + values.get("SwapFree", 0)
    raise OSError("Unsupported isolation platform")


class PythonWorkspace:
    def __init__(self, config: dict | None = None):
        self.config = {**DEFAULTS, **(config or {})}
        self._cancelled = threading.Event()
        self._directories: set[Path] = set()
        self.backend = None
        if not self.config["enabled"]:
            self.unavailable_reason = "Python workspace disabled"
            return
        try:
            selected = self.config["backend"]
            self.selected_backend = selected
            if selected == "container":
                from . import python_container as backend
            elif selected == "wsl" and sys.platform == "win32":
                from . import python_wsl as backend
            elif selected in {"auto", "windows"} and sys.platform == "win32":
                from . import python_windows as backend
            elif selected in {"auto", "bubblewrap"} and sys.platform.startswith("linux"):
                from . import python_linux as backend
            else:
                self.unavailable_reason = "OS isolation is unavailable on this platform"
                return
            self.backend = backend
            self.unavailable_reason = backend.availability(self.config)
        except (ImportError, OSError, ValueError) as exc:
            self.unavailable_reason = f"OS isolation unavailable: {exc}"

    @property
    def available(self) -> bool:
        return self.backend is not None and self.unavailable_reason is None

    def cancel(self) -> None:
        self._cancelled.set()

    def release(self, result: dict) -> None:
        directory = result.get("_directory")
        if directory in self._directories:
            self._directories.remove(directory)
            shutil.rmtree(directory)

    def run(self, code: str, inputs: list[dict]) -> dict:
        if not self.available:
            raise RuntimeError("Python workspace is unavailable")
        if not isinstance(code, str):
            raise TypeError("code must be a string")
        if self._cancelled.is_set():
            raise RuntimeError("Python workspace was cancelled")
        expected_peak = int(self.config["memory_bytes"])
        # The native backend admits immediately before CreateProcessW, after its
        # runtime copy. Other backends use this common admission, once per start.
        if not (sys.platform == "win32" and self.config["backend"] in {"auto", "windows"}):
            headroom = commit_headroom()
            if headroom < expected_peak + 2 * 1024**3:
                raise RuntimeError(f"Insufficient commit headroom: {headroom} bytes; require {expected_peak + 2 * 1024**3}")
        sizes = [(item, Path(item["path"]).stat().st_size) for item in inputs]
        total = sum(size for _, size in sizes)
        if total > self.config["max_input_bytes"]:
            details = "; ".join(f"{item['id']}: {item['row_count']} rows, {size} bytes" for item, size in sizes)
            raise ValueError(f"Complete input requires {total} bytes, limit {self.config['max_input_bytes']}; {details}. No rows loaded.")
        directory = Path(tempfile.mkdtemp(prefix="rubik-python-"))
        self._directories.add(directory)
        result = {"outputs": [], "stdout": "", "stderr": "", "traceback": "", "inputs": [],
                  "_directory": directory}
        try:
            staged = []
            readonly_inputs = {}
            for number, (item, _) in enumerate(sizes):
                filename = f"input_{number}.jsonl"
                if self.selected_backend == "container" or (
                        sys.platform == "win32" and self.selected_backend in {"auto", "windows"}):
                    readonly_inputs[filename] = str(Path(item["path"]).resolve(strict=True))
                else:
                    # Backends with a writable /work bind must not hardlink the
                    # shared cache; a payload could otherwise edit later inputs.
                    shutil.copyfile(item["path"], directory / filename)
                staged.append({"id": item["id"], "columns": item["columns"],
                               "row_count": item["row_count"], "file": filename})
            handshake = self.selected_backend == "container" or (
                sys.platform == "win32" and self.selected_backend in {"auto", "windows"})
            (directory / "request.json").write_text(json.dumps({"inputs": staged,
                "startup_handshake": handshake}, ensure_ascii=False), encoding="utf-8")
            (directory / "code.py").write_text(code, encoding="utf-8")
            shutil.copyfile(Path(__file__).with_name("python_worker.py"), directory / "runner.py")
            unix_worker = sys.platform.startswith("linux") or self.selected_backend in {"container", "wsl"}
            runtime = self.config["runtime_python"] or ("python" if unix_worker else "")
            command = [str(runtime), "-I", "/work/runner.py" if unix_worker else str(directory / "runner.py")]
            result.update(self.backend.run(directory, command, expected_peak,
                float(self.config["cpu_seconds"]), float(self.config["wall_seconds"]),
                config={**self.config, "cancel_event": self._cancelled,
                        "readonly_inputs": readonly_inputs,
                        "startup_marker": "runtime-ready.json"}))
            budget = int(self.config["max_output_bytes"])
            files = [path for path in directory.iterdir()
                     if path.name in {"stdout.txt", "stderr.txt", "report.json"} or path.name.startswith("output_")]
            for path in files:
                self._safe_file(directory, path, budget)
            if sum(path.lstat().st_size for path in files) > budget:
                result.update(termination_reason="output_limit", traceback=f"Output exceeds {budget} bytes; complete tables unavailable")
                return result
            for stream in ("stdout", "stderr"):
                path = directory / f"{stream}.txt"
                if path.exists():
                    self._safe_file(directory, path, budget)
                    result[stream] = path.read_text(encoding="utf-8", errors="replace")
            report_path = directory / "report.json"
            if report_path.exists():
                self._safe_file(directory, report_path, min(budget, 1024**2))
                report = json.loads(report_path.read_text(encoding="utf-8"))
                result.update(traceback=str(report.get("traceback") or ""), inputs=report.get("inputs", []))
                for table in report.get("outputs", []):
                    filename = table.get("file")
                    if not isinstance(filename, str) or not filename.startswith("output_") or Path(filename).name != filename:
                        raise ValueError("Invalid Python output artifact")
                    path = directory / filename
                    self._safe_file(directory, path, budget)
                    columns, count = table.get("columns"), table.get("row_count")
                    if (not isinstance(columns, list) or not all(isinstance(c, str) for c in columns)
                            or not isinstance(count, int) or isinstance(count, bool) or count < 0):
                        raise ValueError("Invalid Python table metadata")
                    result["outputs"].append({"name": str(table.get("name", "table")),
                        "columns": columns, "row_count": count, "path": path, "shown": table.get("shown") is True})
            if result.get("termination_reason") and not result["traceback"]:
                result["traceback"] = f"Python process stopped: {result['termination_reason']}"
            elif result.get("returncode") and not result["traceback"]:
                result["traceback"] = f"Python process exited with code {result['returncode']}"
            return result
        except BaseException:
            self.release(result)
            raise

    @staticmethod
    def _safe_file(directory: Path, path: Path, budget: int):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or path.resolve().parent != directory.resolve():
            raise ValueError("Python output must be a regular file in this run's directory")
        if info.st_size > budget:
            raise ValueError(f"Python output exceeds {budget} bytes")
