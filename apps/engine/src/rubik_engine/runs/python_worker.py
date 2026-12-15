"""Wire worker copied into the OS sandbox; model code runs without inspection.

The host never imports this module. Data crosses the boundary as JSON lines,
never executable pickle objects. Every invocation starts with fresh variables.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
import traceback


def main() -> None:
    import numpy as np
    import pandas as pd
    import scipy

    root = Path(__file__).resolve().parent
    request = json.loads((root / "request.json").read_text(encoding="utf-8"))
    inputs = {}
    loaded = []
    report = {"outputs": [], "inputs": loaded, "traceback": ""}
    original_ids = set()
    published_ids = set()

    def publish_report():
        temporary = root / "report.part"
        temporary.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        temporary.replace(root / "report.json")

    def wire(value):
        if value is None or value is pd.NA or value is pd.NaT:
            return None
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None if math.isnan(value) else str(value)
        if isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [wire(item) for item in value]
        if isinstance(value, dict):
            return {str(key): wire(item) for key, item in value.items()}
        return str(value)

    def save_table(table, name="table", *, shown=False):
        if isinstance(table, pd.Series):
            table = table.to_frame()
        if not isinstance(table, pd.DataFrame):
            raise TypeError("show expects a pandas DataFrame or Series")
        number = len(report["outputs"])
        path = root / f"output_{number}.jsonl"
        columns = [str(column) for column in table.columns]
        # Keep column identities usable even when model-created labels collide.
        seen = set()
        for index, column in enumerate(columns):
            candidate, suffix = column, 2
            while candidate in seen:
                candidate = f"{column}_{suffix}"
                suffix += 1
            columns[index] = candidate
            seen.add(candidate)
        count = 0
        with path.open("w", encoding="utf-8", newline="\n") as target:
            for values in table.itertuples(index=False, name=None):
                target.write(json.dumps([wire(value) for value in values], ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
        report["outputs"].append({"name": str(name), "columns": columns,
                                  "row_count": count, "file": path.name, "shown": shown})
        published_ids.add(id(table))
        publish_report()
        return table

    def show(table, name="table"):
        return save_table(table, name, shown=True)

    namespace = {"__name__": "__main__", "pd": pd, "np": np, "scipy": scipy,
                 "inputs": inputs, "show": show}
    try:
        for item in request["inputs"]:
            if "fd" in item:
                source = os.fdopen(os.dup(item["fd"]), encoding="utf-8")
            elif "handle" in item:
                import msvcrt
                source = os.fdopen(msvcrt.open_osfhandle(item["handle"], os.O_RDONLY), encoding="utf-8")
            else:
                source = (root / item["file"]).open(encoding="utf-8")
            with source:
                rows = [json.loads(line) for line in source]
            if "fd" in item:
                os.close(item["fd"])
            if len(rows) != item["row_count"]:
                raise ValueError(f"Input {item['id']} expected {item['row_count']} complete rows, received {len(rows)}")
            # Object dtype retains original integers, strings, NULL and full cell
            # values instead of coercing nullable integer identifiers to floats.
            table = pd.DataFrame(rows, columns=item["columns"], dtype=object)
            inputs[item["id"]] = table
            original_ids.add(id(table))
            loaded.append({"id": item["id"], "row_count": len(table)})
            del rows
        publish_report()
        # Only trusted initialization runs before this marker. Backends apply a
        # separate bounded startup budget, then start the model-code budget once.
        ready = root / "runtime-ready.part"
        ready.write_text('{"phase":"ready"}', encoding="utf-8")
        ready.replace(root / "runtime-ready.json")
        if request.get("startup_handshake"):
            # The model cannot hide the ready marker before the supervisor has
            # observed it: no model code runs until that one-time acknowledgement.
            acknowledgement = root / "runtime-start.json"
            while not acknowledgement.is_file():
                time.sleep(0.005)
        exec(compile((root / "code.py").read_text(encoding="utf-8"), "code.py", "exec"), namespace)
    except BaseException:
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        # Save intermediate named tables even when a later statement fails.
        # Explicit show() also permits publishing a table before mutating it.
        for name, table in list(namespace.items()):
            if isinstance(table, pd.DataFrame) and id(table) not in original_ids | published_ids:
                try:
                    save_table(table, name)
                except BaseException:
                    report["traceback"] += "\n" + traceback.format_exc()
        publish_report()


if __name__ == "__main__":
    main()
