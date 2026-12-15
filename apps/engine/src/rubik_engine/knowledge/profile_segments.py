"""Group unchanged per-object evidence into table-local, adaptively sized requests."""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass

from ..hb.aux_model_pages import complete_value, retain_inline
from ..llm.validation_feedback import format_issues, format_validation_error
from .profile import Batch, DescriptionSelectionError, _FENCE, _answer, _parse_selection, selection_messages
from rubiksql_hb.setup import _unique_object

INITIAL_COLUMNS = 50


@dataclass
class Segment:
    indices: list[int]
    table: str | None = None


class SegmentQueue:
    """All table segments are ready; split only a failed segment recursively."""

    def __init__(self, batches: list[Batch], *, per_table: bool):
        self.batches = batches
        self.ready = deque()
        tables: dict[str, list[int]] = {}
        for index, batch in enumerate(batches):
            target = batch.targets[0]
            if not per_table or target.kind == "source":
                self.ready.append(Segment([index]))
            else:
                tables.setdefault(target.table, []).append(index)
        for table, lane in tables.items():
            # Resume/cache filtering can leave any subset and ordering of objects.
            lane.sort(key=lambda i: batches[i].targets[0].kind == "column")
            indices, columns = [], 0
            for index in lane:
                is_column = batches[index].targets[0].kind == "column"
                if is_column and columns == INITIAL_COLUMNS:
                    self.ready.append(Segment(indices, table))
                    indices, columns = [], 0
                indices.append(index)
                columns += is_column
            if indices:
                self.ready.append(Segment(indices, table))

    def __bool__(self):
        return bool(self.ready)

    def take(self) -> Segment:
        return self.ready.popleft()

    def split(self, segment: Segment) -> list[Segment]:
        if segment.table is None or len(segment.indices) <= 1:
            return []
        middle = len(segment.indices) // 2
        children = [Segment(segment.indices[:middle], segment.table),
                    Segment(segment.indices[middle:], segment.table)]
        self.ready.extend(children)
        return children

    def appendleft(self, index: int):
        self.ready.appendleft(Segment([index]))

    def extend(self, indices):
        self.ready.extend(Segment([index]) for index in indices)

    def clear(self):
        self.ready.clear()


def combine(batches: list[Batch]) -> Batch:
    evidence, full = {}, {}
    for batch in batches:
        evidence.update(batch.evidence)
        full.update(complete_value(batch.evidence))
    return Batch(retain_inline(evidence, full), [t for b in batches for t in b.targets], batches[0].source_id)


async def select_segment(batch: Batch, client) -> set[str]:
    """One model request; retain valid identities and hand omissions to p335.

    Use exactly the existing prompt policy and per-object content validation.
    A malformed/truncated JSON response has no usable selections. Partial JSON
    objects retain valid members; missing/invalid members retry individually.
    """
    text = await _answer(client, selection_messages(batch))
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1)
    try:
        result = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, TypeError) as exc:
        raise DescriptionSelectionError(f"表级说明响应不是完整且有效的 JSON\n{format_validation_error(exc, submitted=text)}") from exc
    if not isinstance(result, dict):
        reason = format_issues([{"loc": ("$",), "type": "dict_type", "input": result}])
        raise DescriptionSelectionError(f"表级说明响应必须是 JSON 对象\n{reason}")
    extra = set(result) - {target.id for target in batch.targets}
    if extra:
        reason = format_issues([{"loc": (key,), "type": "extra_forbidden", "input": result[key]} for key in sorted(extra)])
        raise DescriptionSelectionError(f"表级说明响应包含请求之外的对象标识\n{reason}")
    valid = set()
    for target in batch.targets:
        if target.id not in result:
            target.selection_feedback = format_issues([{"loc": (target.id,), "type": "missing"}])
            continue
        try:
            selection = _parse_selection(json.dumps({target.id: result[target.id]}),
                                         Batch(batch.evidence, [target], batch.source_id))
        except DescriptionSelectionError as exc:
            target.selection_feedback = str(exc)
            continue
        target.selected = selection[target.id]
        target.selection_feedback = ""
        valid.add(target.id)
    return valid
