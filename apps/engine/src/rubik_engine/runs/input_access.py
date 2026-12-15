"""Record actual Python input retrievals without changing native answer policy.

Registration and eager loading remain native Python-run facts. Access receipts
only record which registered objects the analysis retrieved through inputs[id].
"""
from __future__ import annotations

import json
from uuid import uuid4

from .python_workspace import PythonWorkspace
from .tools import ToolRunner


def _tracked_code(code: str, marker: str, aliases: dict[str, str]) -> str:
    """Wrap the worker's input mapping, preserving analysis objects and outputs."""
    return f'''import collections.abc as _input_abc
import json as _input_json
_input_reads = []
_input_raw = inputs
for _input_old, _input_new in {aliases!r}.items():
    _input_raw[_input_old] = _input_raw[_input_new]
class _TrackedInputs(_input_abc.Mapping):
    def __getitem__(self, key):
        value = _input_raw[key]
        if key not in _input_reads:
            _input_reads.append(key)
        return value
    def __iter__(self):
        return iter(_input_raw)
    def __len__(self):
        return len(_input_raw)
inputs = _TrackedInputs()
try:
    exec(compile({code!r}, '<python-analysis>', 'exec'), globals())
finally:
    print('\\n' + {marker!r} + _input_json.dumps(_input_reads))
'''


class InputAccessPythonWorkspace(PythonWorkspace):
    """Invocation-local input access receipts over the existing native worker."""

    def __init__(self, config=None):
        super().__init__(config)
        self.aliases: dict[str, str] = {}
        self.read_keys: list[str] = []

    def run(self, code: str, inputs: list[dict]) -> dict:
        marker = "__python_input_reads_" + uuid4().hex + "__"
        self.read_keys = []
        result = super().run(_tracked_code(code, marker, self.aliases), inputs)
        stdout, separator, receipt = result.get("stdout", "").rpartition("\n" + marker)
        if separator:
            value = json.loads(receipt)
            if isinstance(value, list) and all(isinstance(key, str) for key in value):
                self.read_keys = list(dict.fromkeys(value))
            # Remove only our separator and receipt, retaining native newlines.
            result["stdout"] = stdout
        return result


class InputAccessToolRunner(ToolRunner):
    """Add observed input IDs to Python metadata; native tools keep their policy."""

    async def tool_run_python(self, code: str, input_ids: list[str]):
        workspace = self.python_workspace
        if workspace is not None:
            # Validation/materialization can fail before workspace.run resets it.
            workspace.read_keys = []
        aliases = getattr(workspace, "aliases", {})
        resolved = {}
        for key in input_ids if isinstance(input_ids, list) else []:
            if not isinstance(key, str):
                continue
            frame = self.frames.get(key)
            resolved[key] = frame.result_id if frame else key
        outcome = await super().tool_run_python(code, input_ids)
        report = outcome.extra.get("python_run", {})
        reads = [aliases.get(key, key) for key in getattr(workspace, "read_keys", [])]
        report["accessed_input_ids"] = list(dict.fromkeys(resolved.get(key, key) for key in reads))
        report["accessed_input_keys"] = list(getattr(workspace, "read_keys", []))
        report["input_result_ids"] = resolved
        report["input_aliases"] = dict(aliases)
        report["input_access_basis"] = "Python code retrieved the real input DataFrame through inputs[id]"
        return outcome
