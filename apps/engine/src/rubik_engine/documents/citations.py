"""Locate a verbatim citation using explicitly mapped physical PDF page spans.

An optional chunk.table_context.page_spans list maps normalized document offsets
to actual Chunk.text offsets. Each span has physical 1-based page_number,
char_start/char_end (document source), and start_in_chunk/end_in_chunk (display).
This supports legacy chunks spanning pages or containing a repeated prefix.
Missing, ambiguous or invalid evidence never causes an inferred page adjustment.
"""

from __future__ import annotations

from collections.abc import Mapping
from .text_matching import source_match


def mapped_page_spans(chunk: Mapping) -> list[dict]:
    """Return only source-to-display mappings with valid physical page numbers."""
    text = chunk.get("text", "")
    context = chunk.get("table_context")
    if not isinstance(text, str) or not isinstance(context, Mapping):
        return []
    spans = context.get("page_spans")
    if not isinstance(spans, list):
        return []
    valid = []
    for span in spans:
        if not isinstance(span, Mapping):
            continue
        fields = [span.get(key) for key in ("page_number", "start_in_chunk", "end_in_chunk", "char_start", "char_end")]
        if any(type(value) is not int for value in fields):
            continue
        page, start, end, source_start, source_end = fields
        if page < 1 or not 0 <= start < end <= len(text) or source_start < 0 or source_end - source_start != end - start:
            continue
        valid.append(dict(span))
    return valid


def chunk_page_range(chunk: Mapping) -> dict:
    """Expose exact bounds or a retained legacy start, without inventing an end.

    page/page_number are compatibility fields: for start-only legacy evidence
    they identify the start, not a guarantee that the whole chunk is one page.
    """
    start, end = chunk.get("page_start"), chunk.get("page_end")
    if type(start) is int and type(end) is int and 1 <= start <= end:
        return {"page_start": start, "page_end": end,
                "page": start if start == end else None,
                "page_number": start if start == end else None,
                "page_range_reason": None}
    spans = mapped_page_spans(chunk)
    if spans:
        ordered = sorted(spans, key=lambda span: span['start_in_chunk'])
        context = chunk.get('table_context') or {}
        complete = len(spans) == len(context.get('page_spans', []))
        if type(chunk.get('char_start')) is int and type(chunk.get('char_end')) is int:
            first, last = ordered[0], ordered[-1]
            source_prefix = first['char_start'] - chunk['char_start']
            source_suffix = chunk['char_end'] - last['char_end']
            # Page spans exclude the parser's page-join whitespace. A source
            # gap may extend into that separator, but never unmapped content.
            # Any repeated display header precedes this mapped source prefix;
            # it is not itself treated as whitespace or assigned a page.
            complete = complete and 0 <= source_prefix <= first['start_in_chunk']
            if 0 <= source_prefix <= first['start_in_chunk']:
                complete = complete and not chunk['text'][first['start_in_chunk'] - source_prefix:first['start_in_chunk']].strip()
            suffix = chunk['text'][last['end_in_chunk']:]
            complete = complete and source_suffix == len(suffix) and not suffix.strip()
        for previous, current in zip(ordered, ordered[1:]):
            complete = complete and previous['end_in_chunk'] <= current['start_in_chunk']
            complete = complete and (current['char_start'] - previous['char_end'] ==
                                     current['start_in_chunk'] - previous['end_in_chunk'])
            complete = complete and not chunk['text'][previous['end_in_chunk']:current['start_in_chunk']].strip()
        if complete:
            pages = [span["page_number"] for span in spans]
            return chunk_page_range({"page_start": min(pages), "page_end": max(pages)})
    if type(start) is not int or start < 1:
        start = chunk.get('page_number', chunk.get('page'))
    if type(start) is int and start > 0:
        return {"page_start": start, "page_end": None, "page": start, "page_number": start,
                "page_range_reason": "legacy_start_page_only"}
    return {"page_start": None, "page_end": None, "page": None, "page_number": None,
            "page_range_reason": chunk.get("page_range_reason") or
                ("incomplete_page_span_evidence" if spans else "physical_page_range_unavailable")}


def quote_page_range(chunk: Mapping, quote: str) -> dict:
    """Use exact mapped quote positions, otherwise retain the chunk's range."""
    location = quote_page_location(chunk, quote)
    if location:
        return chunk_page_range({"page_start": location["page_number"], "page_end": location["page_number"]})
    return chunk_page_range(chunk)


def quote_page_location(chunk: Mapping, quote: str) -> dict[str, int] | None:
    """Return a unique sourced physical page for a complete quote, else None."""
    if not quote:
        return None
    text = chunk.get("text", "")
    valid = [(span["page_number"], span["start_in_chunk"], span["end_in_chunk"])
             for span in mapped_page_spans(chunk)]
    pages = set()
    cursor = 0
    while (match := source_match(text[cursor:], quote)) is not None:
        position, finish = cursor + match[0], cursor + match[1]
        pages.update(page for page, start, end in valid if start <= position and finish <= end)
        cursor = position + 1
    if len(pages) != 1:
        return None
    page = pages.pop()
    return {"page": page, "page_number": page}
