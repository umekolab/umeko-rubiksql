"""Mark which recorded nodes produced the answer, without composing any text.

The final recorded frame anchors the graph. Earlier queries, knowledge adoption
inferences and arithmetic candidates remain available to administrators.
Selection is deterministic and never asserts that a model intended a choice.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re

from .reasoning_chain_recorded_numbers import recorded_numeric_receipts


def _recorded_result_rows(chain: dict):
    records = [node for node in chain.get("nodes", []) if node.get("kind") == "result"]
    context = chain.get("model_led_context") or []
    records.extend(context if isinstance(context, list) else [context] if context.get("kind") == "result" else context.get("nodes", []))
    for record in records:
        if not isinstance(record, dict) or record.get("kind") != "result":
            continue
        data = record.get("data", {})
        source_id = data.get("source_node_id") or record.get("id")
        for key in ("rows", "sample_rows"):
            rows = data.get(key)
            if not source_id or not isinstance(rows, list):
                continue
            columns = data.get("columns") or []
            values = [([row.get(column) for column in columns] if columns else list(row.values()))
                      if isinstance(row, dict) else list(row) if isinstance(row, (list, tuple)) else [row]
                      for row in rows]
            yield source_id, values


def _cell_key(value):
    text = str(value).strip().strip("*_` ")
    compact = re.sub(r"\s+", "", text.replace(",", "").replace("，", ""))
    try:
        number = Decimal(compact)
        if number.is_finite():
            return ("number", number)
    except InvalidOperation:
        pass
    return ("text", text)


def _markdown_cells(line: str):
    if not line.lstrip().startswith("|"):
        return []
    bars = [match.start() for match in re.finditer(r"(?<!\\)\|", line)]
    if bars and line[bars[-1] + 1:].strip():
        bars.append(len(line.rstrip("\r\n")))
    return [(line[left + 1:right], left + 1, right) for left, right in zip(bars, bars[1:])]


def _recorded_group_columns(query: dict, result: dict) -> list[tuple[int, str]]:
    data = query.get("data", {})
    groups = data.get("group_by") or []
    if not groups:
        return []
    names = {str(value).strip('"`[] ') for value in groups}
    import sqlglot
    from sqlglot import exp

    try:
        tree = sqlglot.parse_one(data.get("sql") or data.get("text") or "")
        group = tree.args.get("group")
        grouped = set()
        for expression in group.expressions if group else []:
            grouped.add(expression.sql(normalize=True))
            if isinstance(expression, exp.Literal) and expression.is_int:
                position = int(expression.this) - 1
                if 0 <= position < len(tree.expressions):
                    names.add(tree.expressions[position].alias_or_name)
        for expression in tree.expressions:
            original = expression.this if isinstance(expression, exp.Alias) else expression
            if original.sql(normalize=True) in grouped:
                names.add(expression.alias_or_name)
    except (ValueError, AttributeError, sqlglot.errors.ParseError):
        pass  # Without a parsed alias, only an explicitly recorded group name qualifies.
    return [(index, column) for index, column in enumerate(result.get("data", {}).get("columns") or [])
            if isinstance(column, str) and column in names and re.search(r"[\u4e00-\u9fff]", column)]


def attach_recorded_label_receipts(chain: dict) -> dict:
    """Retain exact text-label/row-ordinal evidence before context compression.

    Only saved result cells and the original answer participate. Provenance
    classifications and the answer itself remain unchanged.
    """
    answer = chain.get("actual_answer_text")
    if not isinstance(answer, str):
        return chain
    numbers = []
    for node in chain.get("nodes", []):
        data = node.get("data", {})
        start, end = data.get("start"), data.get("end")
        if (node.get("kind") == "number" and data.get("category") == "not_found"
                and isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(answer)
                and answer[start:end] == str(data.get("shown"))):
            numbers.append(node)
    sources = list(_recorded_result_rows(chain))
    receipts, seen = [], set()

    def add(node, source_id, row_index, column_index, value, start, end, basis, **extra):
        key = (node["id"], source_id, row_index, column_index, start, end, basis)
        if key not in seen:
            seen.add(key)
            receipts.append({"number_node_id": node["id"], "source_id": source_id, "row_index": row_index,
                             "column_index": column_index, "value": value,
                             "answer_span": {"start": start, "end": end}, "basis": basis, **extra})

    for source_id, rows in sources:
        for row_index, row in enumerate(rows):
            for column_index, value in enumerate(row):
                if (not isinstance(value, str) or not value or _cell_key(value)[0] == "number"
                        or not re.search(r"[^\d\s\W_]", value, re.UNICODE)):
                    continue
                offset = answer.find(value)
                while offset >= 0:
                    end = offset + len(value)
                    for node in numbers:
                        data = node["data"]
                        if offset <= data["start"] < data["end"] <= end:
                            add(node, source_id, row_index, column_index, value, offset, end,
                                "recorded_text_label_not_numeric_measure")
                    offset = answer.find(value, offset + 1)

    lines = answer.splitlines(keepends=True)
    offsets, offset = [], 0
    for line in lines:
        offsets.append(offset)
        offset += len(line)
    ordinal_headers = {"排名", "序号", "名次", "rank", "no", "no.", "number"}
    for index, line in enumerate(lines):
        cells = _markdown_cells(line)
        header = _cell_key(cells[0][0]) if cells else None
        if not header or header[0] != "text" or header[1].casefold() not in ordinal_headers:
            continue
        body = []
        for row_index in range(index + 1, len(lines)):
            row = _markdown_cells(lines[row_index])
            if not row:
                break
            if all(re.fullmatch(r"\s*:?-+:?\s*", cell[0]) for cell in row):
                continue
            if len(row) != len(cells) or _cell_key(row[0][0]) != ("number", Decimal(len(body) + 1)):
                body = []
                break
            body.append((row_index, row))
        if not body:
            continue
        for source_id, rows in sources:
            if len(rows) < len(body) or any(
                    len(saved) != len(row) - 1 or any(_cell_key(value) != _cell_key(cell[0])
                                                     for value, cell in zip(saved, row[1:]))
                    for saved, (_, row) in zip(rows, body)):
                continue
            for row_index, (line_index, row) in enumerate(body):
                start, end = offsets[line_index] + row[0][1], offsets[line_index] + row[0][2]
                for node in numbers:
                    data = node["data"]
                    if start <= data["start"] < data["end"] <= end:
                        add(node, source_id, row_index, None, str(data["shown"]), data["start"], data["end"],
                            "recorded_result_row_ordinal_not_measure", ordinal=row_index + 1,
                            calculation="row_index + 1", row_match="all_non_ordinal_cells_in_recorded_order")
    by_id = {node["id"]: node for node in chain.get("nodes", [])}
    for edge in chain.get("edges", []):
        if edge.get("kind") != "result" or edge.get("inferred"):
            continue
        query, result = by_id.get(edge["from"], {}), by_id.get(edge["to"], {})
        data = result.get("data", {})
        count = data.get("row_count")
        exact = data.get("row_count_exact") is True or (data.get("metadata") or {}).get("row_count_exact") is True
        if (query.get("kind") != "sql" or result.get("kind") != "result" or not exact
                or not isinstance(count, int) or isinstance(count, bool) or count < 0
                or query.get("data", {}).get("error") or query.get("data", {}).get("rejected")
                or query.get("data", {}).get("success") is False):
            continue
        columns = _recorded_group_columns(query, result)
        for node in numbers:
            number = node["data"]
            if _cell_key(number["shown"]) != ("number", Decimal(count)):
                continue
            pattern = r"(?:共|合计|总计)\s*(?:有\s*)?(?P<number>" + re.escape(str(number["shown"])) + r")\s*(?:个|家|类|种|项|组|条)"
            for match in re.finditer(pattern, answer):
                if match.span("number") != (number["start"], number["end"]):
                    continue
                # A count and a group label must occur within the same recorded
                # sentence/table row; unrelated lines or other sentences cannot qualify.
                left = max([answer.rfind(mark, 0, match.start()) for mark in ("。", "；", ";", "!", "?", "\n", "|")] + [-1]) + 1
                stops = [position for mark in ("。", "；", ";", "!", "?", "\n", "|")
                         if (position := answer.find(mark, match.end())) >= 0]
                right = min(stops) if stops else len(answer)
                nearby = answer[left:right]
                for column_index, column in columns:
                    if column in nearby:
                        add(node, result["id"], None, column_index, str(number["shown"]), number["start"], number["end"],
                            "recorded_group_row_count_not_cell", query_id=query["id"], group_column=column,
                            row_count=count, row_count_exact=True, group_by=query["data"]["group_by"])
    labelled = {receipt["number_node_id"] for receipt in receipts}
    receipts.extend(recorded_numeric_receipts(chain, [node for node in numbers if node["id"] not in labelled]))
    chain["number_label_receipts"] = receipts
    return chain


def prepare_presentation(chain: dict, main_frame_id: str | None = None) -> dict:
    nodes, edges = chain.get("nodes", []), chain.get("edges", [])
    by_id = {node["id"]: node for node in nodes}
    roots = {node["id"] for node in nodes if main_frame_id and
             node.get("kind") == "result" and node.get("data", {}).get("frame_id") == main_frame_id}
    basis = "recorded_main_frame" if roots else "recorded_number_sources"
    if not roots:
        roots = {node["id"] for node in nodes if node.get("kind") == "number" and
                 node.get("data", {}).get("category") in {"direct", "python"}}
    if not roots:
        # With no recorded answer-source link, show executions without calling
        # one of them the final answer's source.
        roots = {node["id"] for node in nodes if node.get("kind") in {"sql", "result", "python", "calculate"}
                 and not node.get("hidden")}
        basis = "executions_without_answer_source_link"
    answer_steps = set(roots)
    primary = set(roots)
    primary.update(node["id"] for node in nodes if node.get("kind") == "number")
    changed = True
    while changed:
        changed = False
        for edge in edges:
            if (edge.get("inferred") or edge.get("kind") in {"candidate", "definition", "calculation"}
                    or edge["to"] not in primary):
                continue
            origin = by_id.get(edge["from"], {})
            if origin.get("kind") not in {"question", "clarification", "sql", "result", "python", "calculate", "number"}:
                continue
            if edge["from"] not in primary:
                primary.add(edge["from"]); changed = True
            if edge["to"] in answer_steps and edge["from"] not in answer_steps:
                answer_steps.add(edge["from"]); changed = True
    # Direct source cells may be downstream of the recorded main frame.
    primary.update(edge["to"] for edge in edges if edge["from"] in primary and
                   not edge.get("inferred") and edge.get("kind") == "cell" and
                   by_id.get(edge["to"], {}).get("kind") == "number")
    primary.update(node["id"] for node in nodes if node.get("kind") == "question")
    primary = {identity for identity in primary if not by_id[identity].get("hidden")}
    first_edges = []
    for index, edge in enumerate(edges):
        visible = (edge["from"] in primary and edge["to"] in primary and not edge.get("inferred")
                   and edge.get("kind") not in {"candidate", "definition", "calculation"})
        edge["first_layer"] = visible
        if visible:
            first_edges.append(index)
    ordered = [node["id"] for node in nodes if node["id"] in primary]
    chain["graph_presentation"] = {
        "basis": basis, "primary_node_ids": ordered,
        "main_answer_node_ids": ([node["id"] for node in nodes if node["id"] in answer_steps]
                                 if basis != "executions_without_answer_source_link" else []),
        "more_node_ids": [node["id"] for node in nodes if node["id"] not in primary],
        "primary_edge_indices": first_edges,
        "more_edge_indices": [index for index in range(len(edges)) if index not in first_edges],
        "more_label": "更多：早期查询、知识和推断关系",
    }
    visible_note_kinds = {"date_storage_observation", "truncated_result", "inexact_row_count",
                          "truncated_python_input", "unseen_source", "ambiguous", "not_found",
                          "unresolved_date_function", "missing_history", "persisted_contradiction"}
    note_ids = {item["id"] for item in chain.get("data_notes", []) if item.get("node_id") in primary
                and item.get("kind") in visible_note_kinds and
                (item.get("kind") != "date_storage_observation" or
                 any(observation.get("recorded_format", {}).get("kind") for observation in
                     item.get("evidence", {}).get("column_observations", [])))}
    chain["data_note_presentation"] = {
        "primary_ids": [item["id"] for item in chain.get("data_notes", []) if item["id"] in note_ids],
        "more_ids": [item["id"] for item in chain.get("data_notes", []) if item["id"] not in note_ids],
        "label": "记录范围说明",
    }
    return chain
