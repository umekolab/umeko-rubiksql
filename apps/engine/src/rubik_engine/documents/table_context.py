"""Evidence-backed table context, geometric continuation and display rendering.

This module does not infer periods from filenames, convert amounts, or manufacture
missing cells. Public contexts contain JSON values; source references address the
normalized document text, while body_*_in_chunk address a rendered Unicode string.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import re
from statistics import median
from typing import Any, Iterable, Sequence


_PERIOD = re.compile(r"(?:\d{4}\s*年(?:\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?)?|本期|上期|本年|上年|当期|同期|期末|期初|年末|年初|报告期|current|prior)", re.I)
_LABEL = re.compile(r"项目|科目|指标|名称|金额|余额|比例|审计数|期末数|期初数|区域|说明|item|amount|value|region|description", re.I)
_NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?%?")
_NUMERIC_CELL = re.compile(r"^[\s(（\-−+]?\d[\d,]*(?:\.\d+)?\s*[%％)）]?$" )
_UNIT = re.compile(r"(?:单位\s*[:：]|币种\s*[:：]|unit\s*[:：]|currency\s*[:：])", re.I)
_NOTE = re.compile(r"^(?:注(?:释|[一二三四五六七八九十\d①②③④⑤]*)?|附注|备注|说明|其中|口径|本表|不含|包含|不包括)\s*[:：、.．)）]?", re.I)
_SCOPE = re.compile(r"合并|母公司|本集团|本公司|范围|口径|不含|不包括|包含|其中")
_CONTINUED = re.compile(r"(?:[（(]?续(?:表)?[）)]?|continued)", re.I)
_CAPTION = re.compile(r"(?:表(?:[（(]续[）)])?|明细|情况|构成|分析|统计)$")


def empty_context(mode: str = "unknown") -> dict[str, Any]:
    return {
        "table_id": "", "title": "", "header_rows": [], "column_labels": [],
        "unit_lines": [], "scope_lines": [], "mode": mode,
        "inherited_fields": [], "unknown_fields": [], "source_refs": [], "note_refs": [],
    }


def is_header_line(text: str) -> bool:
    """Recognize explicit period/column labels without treating amounts as years."""
    if not text.strip() or _UNIT.search(text) or _NOTE.match(text.strip()):
        return False
    periods = list(_PERIOD.finditer(text))
    labels = list(_LABEL.finditer(text))
    remainder = _PERIOD.sub("", text)
    numbers = _NUMBER.findall(remainder)
    bare_years = bool(labels and numbers) and all(re.fullmatch(r"\d{4}", number) for number in numbers)
    if numbers and not bare_years:
        return False
    return bare_years or len(periods) >= 2 or bool(periods and labels) or len(labels) >= 2


def header_count(rows: Sequence[Sequence[str]]) -> int:
    """Count a contiguous explicit header band; an ambiguous first row stays data."""
    count = 0
    for row in rows:
        values = [str(cell).strip() for cell in row if str(cell).strip()]
        joined = " ".join(values)
        numeric = [value for value in values if _NUMERIC_CELL.fullmatch(value)]
        # Bare numeric years require an explicit column-label cell in that row.
        numeric_years = bool(numeric) and all(re.fullmatch(r"\d{4}", value) for value in numeric) and bool(_LABEL.search(joined) or count)
        explicit = bool(_LABEL.search(joined) or _PERIOD.search(joined) or numeric_years)
        if len(values) == 1 and _NUMBER.search(_PERIOD.sub("", joined)) and not is_header_line(joined) and not numeric_years:
            # An aligned source line can contain both label and amounts in one
            # cell; those amounts make it data, even when its label says 本期.
            break
        if not values or not explicit or (numeric and not numeric_years) or _UNIT.search(joined):
            break
        count += 1
    return count


def column_labels(rows: Sequence[Sequence[str]], count: int, geometry: dict | None = None) -> list[str]:
    if not count:
        return []
    width = max(map(len, rows), default=0)
    labels = []
    cells = (geometry or {}).get("row_cells", [])
    edges = (geometry or {}).get("column_edges", [])
    for column in range(width):
        path = []
        for number, row in enumerate(rows[:count]):
            text = row[column] if column < len(row) else ""
            if not text and number < len(cells) and column + 1 < len(edges):
                x = (edges[column] + edges[column + 1]) / 2
                # Only a real merged cell spanning this column can supply text.
                for index, box in enumerate(cells[number]):
                    if box and box[0] <= x < box[2] and index < len(row) and row[index]:
                        text = row[index]
                        break
            if text and (not path or path[-1] != text):
                path.append(text)
        labels.append(" / ".join(path))
    return labels


def context_for_rows(rows: Sequence[Sequence[str]], geometry: dict | None = None, mode: str = "cells") -> dict:
    result = empty_context(mode)
    leading = []
    for index, row in enumerate(rows):
        values = [str(cell).strip() for cell in row if str(cell).strip()]
        joined = " ".join(values)
        if _UNIT.search(joined):
            result["unit_lines"].append(joined)
            leading.append({"row_index": index, "role": "unit"})
        elif len(values) == 1 and _CAPTION.search(joined) and not is_header_line(joined) and not _NUMBER.search(joined):
            result["title"] = joined
            leading.append({"row_index": index, "role": "title"})
            if _SCOPE.search(joined):
                result["scope_lines"].append(joined)
                leading.append({"row_index": index, "role": "scope"})
        else:
            break
    start = max((item["row_index"] + 1 for item in leading), default=0)
    count = header_count(rows[start:])
    result["header_row_indices"] = list(range(start, start + count))
    result["leading_context_rows"] = leading
    result["body_row_start"] = start + count
    result["header_rows"] = [list(row) for row in rows[start:start + count]]
    header_geometry = {**geometry, "row_cells": geometry.get("row_cells", [])[start:]} if geometry else None
    result["column_labels"] = column_labels(rows[start:], count, header_geometry)
    return result


def row_text(row: Iterable[str]) -> str:
    return "| " + " | ".join(row) + " |"


def positioned_line(words: Sequence[dict], *, left: float = 0) -> str:
    """Keep horizontal gaps; do not move values between inferred columns."""
    if not words:
        return ""
    ordered = sorted(words, key=lambda word: word["x0"])
    widths = [(word["x1"] - word["x0"]) / len(word["text"]) for word in ordered if word["text"] and word["x1"] > word["x0"]]
    scale = median(widths) if widths else 1
    out = ""
    for word in ordered:
        position = max(0, round((word["x0"] - left) / scale))
        if out:
            position = max(position, len(out) + 1)
        out += " " * max(0, position - len(out)) + word["text"]
    return out.rstrip()


def group_word_lines(words: Sequence[dict], tolerance: float = 3) -> list[tuple[float, list[dict]]]:
    lines: list[tuple[float, list[dict]]] = []
    for word in sorted(words, key=lambda word: (word["top"], word["x0"])):
        if lines and abs(lines[-1][0] - word["top"]) <= tolerance:
            lines[-1][1].append(word)
        else:
            lines.append((word["top"], [word]))
    return lines


def incomplete_horizontal_coverage(words: Sequence[dict], bbox: Sequence[float], other_boxes: Sequence[Sequence[float]] = (), tolerance: float = 3) -> bool:
    """Reject a middle-column fragment whose own row band has uncovered columns."""
    left, top, right, bottom = bbox
    inside = [word for word in words if left <= (word["x0"] + word["x1"]) / 2 <= right and top <= (word["top"] + word["bottom"]) / 2 <= bottom]
    for word in words:
        x = (word["x0"] + word["x1"]) / 2
        y = (word["top"] + word["bottom"]) / 2
        if not top <= y <= bottom or left <= x <= right:
            continue
        if any(a <= x <= c and b <= y <= d for a, b, c, d in other_boxes):
            continue
        if any(abs(word["top"] - candidate["top"]) <= tolerance for candidate in inside):
            return True
    return False


def _normalized(text: str) -> str:
    return re.sub(r"\s+", "", _CONTINUED.sub("", text)).strip()


def _lines(block: Any) -> list[tuple[str, int, int]]:
    lines = []
    cursor = block.char_start
    for line in block.text.splitlines(keepends=True):
        value = line.rstrip("\r\n")
        if value.strip():
            lines.append((value, cursor, cursor + len(value)))
        cursor += len(line)
    return lines


def _reference(role: str, page: Any, start: int, end: int) -> dict:
    return {"role": role, "page_number": page.page_number, "char_start": start, "char_end": end}


def _running_lines(pages: Sequence[Any]) -> set[str]:
    boundaries = []
    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        boundaries.append({lines[0], lines[-1]} if lines else set())
    return set().union(*(left & right for left, right in zip(boundaries, boundaries[1:]))) if len(boundaries) > 1 else set()


def _geometry_matches(left: dict | None, right: dict | None) -> bool:
    if not left or not right:
        return False
    if left.get("page_width") != right.get("page_width"):
        return False
    tolerance = min(left.get("snap_x_tolerance", 3), right.get("snap_x_tolerance", 3))
    a, b = left.get("column_edges", []), right.get("column_edges", [])
    if not a and not b:
        # Rejected cell grids never become proof. Independently observed, stable
        # numeric right edges may prove a raw-aligned continuation instead.
        a, b = left.get("numeric_right_edges", []), right.get("numeric_right_edges", [])
        if not left.get("numeric_rows_consistent") or not right.get("numeric_rows_consistent"):
            return False
        if not left.get("header_band") and not left.get("has_source_header"):
            return False
    if len(a) < 2 or len(a) != len(b):
        return False
    return all(abs(x - y) <= tolerance for x, y in zip(a, b))


def raw_geometry_evidence(words: Sequence[dict], word_lines: Sequence[tuple[float, list[dict]]],
                          top: float, prior_bottom: float, tolerance: float = 3,
                          line_tolerance: float = 3) -> dict:
    """Retain only numeric column anchors and the necessary source header band.

    Full page/row word dictionaries remain caller-owned scratch data. No such
    dictionaries enter a Block/Chunk context. Layout tolerance is pdfplumber's
    existing snap tolerance; no wider continuation threshold is introduced.
    """
    rows = [[word["x1"] for word in line if _NUMERIC_CELL.fullmatch(word["text"].strip())]
            for _, line in word_lines]
    rows = [row for row in rows if row]
    anchors = sorted(max(rows, key=len)) if rows else []
    consistent = len(anchors) >= 2 and all(
        all(any(abs(value - anchor) <= tolerance for anchor in anchors) for value in row)
        for row in rows)
    result = {"numeric_right_edges": anchors if consistent else [],
              "numeric_rows_consistent": bool(consistent), "header_band": []}
    if not consistent:
        return result
    preceding = group_word_lines([word for word in words
                                  if prior_bottom < (word["top"] + word["bottom"]) / 2 < top], line_tolerance)
    units = [index for index, (_, line) in enumerate(preceding)
             if _UNIT.search(" ".join(word["text"] for word in line))]
    if not units:
        return result
    candidates = preceding[units[-1] + 1:]
    if not candidates:
        return result
    header_band = []
    for _, line in candidates:
        value = " ".join(word["text"] for word in sorted(line, key=lambda word: word["x0"]))
        if _UNIT.search(value) or _NOTE.match(value) or (_NUMBER.search(value) and not is_header_line(value)):
            return result
        header_band.append({"text": value,
                            "spans": [(word["x0"], word["x1"]) for word in line]})
    # Every observed numeric column must have actual text in its header region.
    # Amount anchors are observed right ends, not cell centres. A header word
    # belongs to the ordered region ending at that right edge; midpoint cuts
    # wrongly shift short, centred headers into their neighbouring column.
    regions = (-float("inf"), *anchors)
    if not all(any(regions[index] < (left + right) / 2 <= regions[index + 1]
                   for header in header_band for left, right in header["spans"])
               for index in range(len(anchors))):
        return result
    result["header_band"] = header_band
    return result


def _grid_header_band(block: Any, geometry: dict | None) -> tuple[list[list[str]], list[str]] | None:
    """Lift an actual nonnumeric header band supported by the real cell grid."""
    if not geometry or not geometry.get("column_edges") or not geometry.get("row_cells"):
        return None
    context = block.table_context or {}
    leading = context.get("leading_context_rows", [])
    start = max((row["row_index"] + 1 for row in leading), default=0)
    stop = start
    for index, row in enumerate(block.rows[start:], start):
        numeric = [cell for cell in row if _NUMERIC_CELL.fullmatch(cell.strip())]
        explicit_years = bool(numeric) and all(re.fullmatch(r"\d{4}", cell.strip()) for cell in numeric) and is_header_line(" ".join(row))
        if numeric and not explicit_years:
            stop = index
            break
    else:
        return None
    band = block.rows[start:stop]
    if not band or not any(is_header_line(" ".join(row)) for row in band):
        return None
    cells = geometry["row_cells"]
    if any(index >= len(cells) or any(text and (column >= len(cells[index]) or not cells[index][column])
                                    for column, text in enumerate(row))
           for index, row in enumerate(block.rows[start:stop], start)):
        return None
    if len(band) <= len(context.get("header_rows", [])):
        return None
    header_geometry = {**geometry, "row_cells": cells[start:]}
    return [list(row) for row in band], column_labels(block.rows[start:], len(band), header_geometry)


def _same_header(left: list, right: list) -> bool:
    return [[_normalized(cell) for cell in row] for row in left] == [[_normalized(cell) for cell in row] for row in right]


def enrich_tables(pages: Sequence[Any], geometries: dict[tuple[int, int], dict] | None = None) -> list[Any]:
    """Attach local evidence first, then inherit only adjacent compatible PDF tables."""
    geometries = geometries or {}
    running = _running_lines(pages)
    output = []
    ordinal = 0
    previous = None
    for page in pages:
        table_indices = [index for index, block in enumerate(page.blocks) if block.kind == "table"]
        blocks = list(page.blocks)
        note_contexts: dict[int, dict] = {}
        current_last = None
        for number, index in enumerate(table_indices):
            block = blocks[index]
            context = deepcopy(block.table_context or context_for_rows(block.rows))
            geometry = geometries.get((page.page_number, block.char_start))
            band = _grid_header_band(block, geometry)
            if band:
                context["header_rows"], context["column_labels"] = band
            context.pop("body_start_in_chunk", None)
            context.pop("body_end_in_chunk", None)
            source_refs = []
            own_lines = _lines(block)
            for own in context.get("leading_context_rows", []):
                row_index = own["row_index"]
                if row_index < len(own_lines):
                    _, start, end = own_lines[row_index]
                    source_refs.append(_reference(own["role"], page, start, end))
            header_rows = deepcopy(context.get("header_rows", []))
            cursor = block.char_start
            for row in header_rows:
                needle = row_text(row) if context["mode"] == "cells" else row[0]
                found = block.text.find(needle, cursor - block.char_start)
                if found >= 0:
                    source_refs.append(_reference("header", page, block.char_start + found, block.char_start + found + len(needle)))
                    cursor = block.char_start + found + len(needle)

            lower = table_indices[number - 1] + 1 if number else 0
            preceding = [(candidate, line, start, end) for candidate in blocks[lower:index] for line, start, end in _lines(candidate)]
            raw_header_refs = {}
            raw_band = (geometry or {}).get("header_band", [])
            if raw_band:
                units = [end for _, line, _, end in preceding if _UNIT.search(line)]
                cursor = max(units, default=block.char_start)
                for header in raw_band:
                    found = next(((line, start, end) for _, line, start, end in preceding
                                  if start >= cursor and line.strip() == header["text"]), None)
                    if found is None:
                        raw_header_refs.clear()
                        break
                    line, start, end = found
                    raw_header_refs[(start, end)] = line
                    cursor = end
            caption_candidates = []
            scope_lines = list(context.get("scope_lines", []))
            unit_lines = list(context.get("unit_lines", []))
            outside_headers = []
            heading_present = False
            for candidate, line, start, end in preceding:
                value = line.strip()
                if value in running or re.fullmatch(r"[-—\s]*\d+[-—\s]*", value):
                    continue
                if _UNIT.search(value):
                    unit_lines.append(value)
                    source_refs.append(_reference("unit", page, start, end))
                elif (start, end) in raw_header_refs:
                    outside_headers.append([line])
                    source_refs.append(_reference("header", page, start, end))
                elif not is_header_line(value) and not _NOTE.match(value) and not _NUMERIC_CELL.fullmatch(value):
                    # Prose outside a real cell grid is not a column header.
                    # Keep Markdown heading markers only in source text/offsets.
                    title = re.sub(r"^#{1,6}\s+", "", value) if candidate.kind == "heading" else value
                    caption_candidates.append((title, start, end, candidate.kind == "heading"))
                    heading_present = heading_present or candidate.kind == "heading"
                    if _SCOPE.search(value):
                        scope_lines.append(value)
                        source_refs.append(_reference("scope", page, start, end))
            if outside_headers:
                context["header_rows"] = outside_headers + header_rows
                # Unpartitioned outside header lines cannot justify invented cell paths.
                if not header_rows:
                    context["column_labels"] = []
            if caption_candidates and not context["title"]:
                headings = [entry for entry in caption_candidates if entry[3]] if context.get("first_row_header") else []
                title, start, end, _ = (headings or caption_candidates)[-1]
                context["title"] = title
                source_refs.append(_reference("title", page, start, end))
            context["unit_lines"] = list(dict.fromkeys(unit_lines))
            context["scope_lines"] = list(dict.fromkeys(scope_lines))
            context["source_refs"] = source_refs
            context["note_refs"] = []
            context["inherited_fields"] = []

            can_follow = bool(previous and number == 0 and page.page_number == previous["page"] + 1 and not heading_present and _geometry_matches(previous["geometry"], geometry))
            if can_follow:
                old = previous["context"]
                conflicts = (
                    (context["title"] and old["title"] and _normalized(context["title"]) != _normalized(old["title"]))
                    or (context["header_rows"] and old["header_rows"] and not _same_header(context["header_rows"], old["header_rows"]))
                    or (context["unit_lines"] and old["unit_lines"] and context["unit_lines"] != old["unit_lines"])
                    or (context["scope_lines"] and old["scope_lines"] and context["scope_lines"] != old["scope_lines"])
                )
                if conflicts:
                    can_follow = False
            if can_follow:
                old = previous["context"]
                context["table_id"] = old["table_id"]
                roles = {"title": "title", "header_rows": "header", "unit_lines": "unit", "scope_lines": "scope"}
                for field, role in roles.items():
                    if not context[field] and old[field]:
                        context[field] = deepcopy(old[field])
                        context["inherited_fields"].append(field)
                        context["source_refs"].extend({**reference, "inherited": True} for reference in old["source_refs"] if reference["role"] == role)
                if not context["column_labels"]:
                    context["column_labels"] = deepcopy(old["column_labels"])
            else:
                ordinal += 1
                context["table_id"] = f"{page.document_id}:table:{ordinal}"

            upper = table_indices[number + 1] if number + 1 < len(table_indices) else len(blocks)
            for following in range(index + 1, upper):
                candidate = blocks[following]
                if candidate.kind == "heading":
                    break
                if _NOTE.match(candidate.text.strip()):
                    context["note_refs"].append({"page_number": page.page_number, "char_start": candidate.char_start, "char_end": candidate.char_end, "relation": "explicit_note_marker"})
                    note_contexts[following] = context
                elif candidate.text.strip() and candidate.text.strip() not in running:
                    break
            context["unknown_fields"] = [field for field in ("title", "header_rows", "unit_lines", "scope_lines") if not context[field]]
            blocks[index] = replace(block, table_context=context)
            continuation_geometry = ({**geometry, "has_source_header": bool(context["header_rows"])}
                                     if geometry else None)
            current_last = {"page": page.page_number, "context": context, "geometry": continuation_geometry, "index": index}
        for index, context in note_contexts.items():
            blocks[index] = replace(blocks[index], table_context=deepcopy(context))
        # Only a last table followed by its notes/running footer can continue.
        if current_last:
            following = blocks[current_last["index"] + 1:]
            boundary = any(candidate.kind == "heading" or (candidate.text.strip() not in running and not candidate.table_context and not re.fullmatch(r"[-—\s]*\d+[-—\s]*", candidate.text.strip())) for candidate in following)
            previous = None if boundary else current_last
        else:
            previous = None
        output.append(replace(page, blocks=tuple(blocks)))
    return output


def render_context(context: dict, body: str) -> tuple[str, dict]:
    """Repeat context in actual chunk text and label its distinct display offsets."""
    metadata = deepcopy(context)
    lines = ["表名：" + (metadata.get("title") or "未知（原文未明确）")]
    lines.append("范围：" + ("；".join(metadata.get("scope_lines", [])) or "未知（原文未明确）"))
    lines.append("单位：" + ("；".join(metadata.get("unit_lines", [])) or "未知（原文未明确）"))
    headers = metadata.get("header_rows", [])
    lines.append("多行列头：" if headers else "多行列头：未知（未把数据行当作表头）")
    for row in headers:
        lines.append(row[0] if metadata.get("mode") == "raw_aligned" and len(row) == 1 else row_text(row))
    labels = metadata.get("column_labels", [])
    if labels and any(labels):
        lines.append("列路径：" + row_text(labels))
    refs = metadata.get("note_refs", [])
    if refs:
        lines.append("说明注可继续读取：" + "；".join(f"第{ref['page_number']}页，原文字符{ref['char_start']}–{ref['char_end']}" for ref in refs))
    if metadata.get("inherited_fields"):
        lines.append("续页继承：" + "、".join(metadata["inherited_fields"]))
    prefix = "\n".join(lines) + "\n数据/说明正文：\n"
    raw = metadata.get("mode") == "raw_aligned"
    if raw:
        prefix += "```text\n"
    metadata["body_start_in_chunk"] = len(prefix)
    metadata["body_end_in_chunk"] = len(prefix) + len(body)
    return prefix + body + ("\n```" if raw else ""), metadata
