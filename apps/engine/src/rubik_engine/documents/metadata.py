"""Conservative, evidence-bearing document titles and reporting-period hints.

Only caller-supplied import metadata and extracted text are examined. The first
two distinct logical pages are a fixed, unvalidated front-matter heuristic;
original pages/chunks are neither modified nor removed. Dates mentioned in a
document are not automatically its reporting period. No fiscal/calendar dates,
quarter-to-half relationships, historical names or missing periods are guessed.

Evidence offsets address NFKC/casefold-normalized source text, never file bytes.
Chunk-backed evidence retains its chunk ID and chunk-relative offset basis;
overlapping chunks are not reconstructed into purported original page text.
Confidence labels describe rule evidence, not measured accuracy probabilities.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
import re
from typing import Any
import unicodedata


_YEAR = r"(?<!\d)(?P<year>[12]\d{3})(?!\d)"
_SEP = r"[\s_.:：\-]*"
_ANNUAL = r"(?:年度报告|年报|年度业绩|annual[\s_]+report|annual[\s_]+results|fiscal[\s_]+year|fy)"
_PERIOD_PATTERNS = [
    ("annual", re.compile(_YEAR + _SEP + r"(?:年\s*)?" + _ANNUAL, re.I)),
    ("annual", re.compile(_ANNUAL + _SEP + _YEAR, re.I)),
    ("quarter", re.compile(_YEAR + _SEP + r"(?:年\s*)?(?:第\s*)?(?P<quarter>[一二三四1-4])\s*(?:季度|季报)", re.I)),
    ("quarter", re.compile(_YEAR + _SEP + r"(?:年\s*)?(?:q|quarter\s*)(?P<quarter>[1-4])", re.I)),
    ("quarter", re.compile(r"(?:q|quarter\s*)(?P<quarter>[1-4])" + _SEP + _YEAR, re.I)),
    ("half_year", re.compile(_YEAR + _SEP + r"(?:年\s*)?(?P<half>[上下])\s*半[年期]", re.I)),
    ("half_year", re.compile(_YEAR + _SEP + r"(?:年\s*)?h(?P<half>[12])", re.I)),
    ("half_year", re.compile(r"h(?P<half>[12])" + _SEP + _YEAR, re.I)),
    ("half_year", re.compile(_YEAR + _SEP + r"(?:年\s*)?(?:半年度报告|半年度|half[\s_-]*year(?:[\s_]+report)?)", re.I)),
    ("half_year", re.compile(r"half[\s_-]*year(?:[\s_]+report)?" + _SEP + _YEAR, re.I)),
]
_DATE = re.compile(r"(?<!\d)(?P<year>[12]\d{3})\s*(?:[-/.]|年)\s*(?P<month>\d{1,2})\s*(?:[-/.]|月)\s*(?P<day>\d{1,2})(?:日)?(?!\d)")
_PERIOD_END = re.compile(r"(?:截至|截止|报告期末|期间结束于|as\s+of|period\s+ended|year\s+ended|quarter\s+ended)\s*[:：]?\s*$", re.I)
_STRUCTURAL = {"filename", "provided_title", "page_heading"}


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text)).casefold()


def _evidence(source, normalized, start, end, *, page_number=None, source_table=None,
              source_column=None, chunk_id=None, offset_basis=None, role="explicit_reporting_period",
              base_offset=0):
    evidence = {"source": source, "page_number": page_number, "text": normalized[start:end],
                "start": start + base_offset, "end": end + base_offset,
                "source_table": source_table, "source_column": source_column, "role": role,
                "offset_basis": offset_basis or f"{source}_text"}
    if chunk_id is not None:
        evidence["chunk_id"] = str(chunk_id)
    return evidence


def _merge_periods(periods):
    grouped = {}
    levels = {"low": 0, "medium": 1, "high": 2}
    for period in periods:
        key = period["value"]
        if key not in grouped:
            grouped[key] = {**period, "evidence": list(period["evidence"])}
        else:
            existing = grouped[key]
            for evidence in period["evidence"]:
                if evidence not in existing["evidence"]:
                    existing["evidence"].append(evidence)
            if levels[period["confidence"]] > levels[existing["confidence"]]:
                existing["confidence"] = period["confidence"]
    return list(grouped.values())


def extract_dates(text: str, *, source="row_text", page_number=None, source_table=None,
                  source_column=None, chunk_id=None, offset_basis=None, base_offset=0) -> list[dict]:
    """Parse unambiguous year-first Gregorian dates, retaining their exact role."""
    normalized = _normalize(text)
    result = []
    for match in _DATE.finditer(normalized):
        year, month, day = (int(match.group(k)) for k in ("year", "month", "day"))
        try:
            value = date(year, month, day).isoformat()
        except ValueError:
            continue
        # Context must end immediately before the date; another paragraph's
        # 'as of' cannot relabel an unrelated date mention.
        prefix = normalized[:match.start()].rsplit("\n", 1)[-1]
        period_end = bool(_PERIOD_END.search(prefix))
        role = "period_end" if period_end else "mentioned_date"
        evidence = _evidence(source, normalized, *match.span(), page_number=page_number,
                             source_table=source_table, source_column=source_column,
                             chunk_id=chunk_id, offset_basis=offset_basis, role=role,
                             base_offset=base_offset)
        result.append({"value": value, "year": year, "month": month, "day": day,
                       "role": role, "confidence": "high", "evidence": [evidence]})
    return result


def extract_periods(text: str, *, source="row_text", page_number=None, source_table=None,
                    source_column=None, chunk_id=None, offset_basis=None, confidence="medium",
                    base_offset=0) -> list[dict]:
    """Extract explicit annual/quarter/half/date periods plus low bare-year hints.

    Generic 'half-year' does not identify H1 versus H2. Its ``half`` stays None.
    Year-first dates need an adjacent period-end phrase to become periods.
    """
    normalized = _normalize(text)
    common = dict(page_number=page_number, source_table=source_table, source_column=source_column,
                  chunk_id=chunk_id, offset_basis=offset_basis, base_offset=base_offset)
    periods = []
    covered = []
    for kind, pattern in _PERIOD_PATTERNS:
        for match in pattern.finditer(normalized):
            year = int(match.group("year"))
            quarter = half = None
            if kind == "quarter":
                q = match.group("quarter")
                quarter = {"一": 1, "二": 2, "三": 3, "四": 4}.get(q)
                quarter = int(q) if quarter is None else quarter
                value = f"{year}-Q{quarter}"
            elif kind == "half_year":
                h = match.groupdict().get("half")
                half = {"上": 1, "下": 2, "1": 1, "2": 2}.get(h)
                value = f"{year}-H{half}" if half else f"{year}-H"
            else:
                value = f"{year}-annual"
            periods.append({"kind": kind, "year": year, "quarter": quarter, "half": half,
                            "start_date": None, "end_date": None, "value": value,
                            "confidence": confidence,
                            "evidence": [_evidence(source, normalized, *match.span(), **common)]})
            covered.append(match.span())
    for mention in extract_dates(text, source=source, **common):
        if mention["role"] == "period_end":
            periods.append({"kind": "date", "year": mention["year"], "quarter": None, "half": None,
                            "start_date": None, "end_date": mention["value"], "value": mention["value"],
                            "confidence": confidence, "evidence": mention["evidence"]})
            covered.extend((e["start"] - base_offset, e["end"] - base_offset) for e in mention["evidence"])
    for match in re.finditer(_YEAR, normalized):
        if any(start <= match.start() < end for start, end in covered):
            continue
        year = int(match.group("year"))
        periods.append({"kind": "year", "year": year, "quarter": None, "half": None,
                        "start_date": None, "end_date": None, "value": str(year), "confidence": "low",
                        "evidence": [_evidence(source, normalized, *match.span(), role="year_mention", **common)]})
    return _merge_periods(periods)


def _get(item, name, default=None):
    return item.get(name, default) if isinstance(item, Mapping) else getattr(item, name, default)


def _front_pages(pages):
    selected = []
    identities = []
    for index, page in enumerate(pages):
        number = _get(page, "page_number", _get(page, "page", index + 1))
        identity = number
        if identity not in identities:
            if len(identities) == 2:
                continue
            identities.append(identity)
        if identity in identities:
            selected.append((page, number))
    return selected


def infer_document_metadata(*, path: str | None = None, title: str | None = None,
                            pages: Iterable = (), text: str | None = None,
                            source_table: str | None = None, title_column: str | None = None,
                            text_column: str | None = None, path_column: str | None = None) -> dict[str, Any]:
    """Infer display metadata from import fields and the first two logical pages.

    Page mappings may carry chunk_id/offset_basis for metadata-only backfill.
    Permission decisions belong to the caller; source provenance is preserved
    on every evidence record so a DTO can suppress denied derived values.
    """
    sources = []
    title_candidates = []
    if title and title.strip():
        sources.append(dict(text=title.strip(), source="provided_title", source_table=source_table,
                            source_column=title_column, confidence="high", offset_basis="title_text"))
        title_candidates.append((0, title.strip(), sources[-1]))
    if path:
        # Handle both slash conventions without depending on the host OS.
        basename = str(path).replace("\\", "/").rsplit("/", 1)[-1]
        stem = Path(basename).stem
        if stem:
            sources.append(dict(text=stem, source="filename", source_table=source_table,
                                source_column=path_column, confidence="high", offset_basis="filename_text"))
            if any(char.isalpha() for char in stem):
                title_candidates.append((2, stem, {**sources[-1], "confidence": "low"}))
    front = _front_pages(pages)
    for page, number in front:
        body = str(_get(page, "text", ""))
        chunk_id = _get(page, "chunk_id")
        basis = _get(page, "offset_basis") or ("chunk_text" if chunk_id is not None else "page_text")
        provenance = dict(source_table=_get(page, "source_table", source_table),
                          source_column=_get(page, "source_column", text_column),
                          page_number=number, chunk_id=chunk_id, offset_basis=basis)
        sources.append(dict(text=body, source="page", confidence="medium", **provenance))
        headings = [str(_get(block, "text", "")) for block in _get(page, "blocks", ())
                    if _get(block, "kind") == "heading"]
        if not headings:
            headings = [match.group(1) for match in re.finditer(r"^\s*#{1,6}\s+(.+)$", body, re.M)]
        for heading in headings[:1]:
            offset = _normalize(body).find(_normalize(heading))
            if offset < 0:
                continue
            heading_source = dict(text=heading, source="page_heading", confidence="high",
                                  base_offset=offset, **provenance)
            sources.append(heading_source)
            title_candidates.append((1, heading.strip(), {**heading_source, "confidence": "medium"}))
    if text is not None:
        sources.append(dict(text=str(text), source="row_text", source_table=source_table,
                            source_column=text_column, confidence="medium", offset_basis="row_text"))

    inferred_title = None
    title_confidence = None
    title_evidence = []
    if title_candidates:
        _, inferred_title, title_source = min(title_candidates, key=lambda item: item[0])
        normalized = _normalize(title_source["text"])
        title_confidence = title_source["confidence"]
        title_evidence = [_evidence(title_source["source"], normalized, 0, len(normalized),
                                    **{k: v for k, v in title_source.items()
                                       if k not in {"text", "source", "confidence"}}, role="title_candidate")]
    periods = []
    dates = []
    for source in sources:
        periods.extend(extract_periods(**source))
        dates.extend(extract_dates(**{k: v for k, v in source.items() if k != "confidence"}))
    periods = _merge_periods(periods)
    explicit = [p for p in periods if p["kind"] != "year"]
    structural = [p for p in explicit if any(e["source"] in _STRUCTURAL for e in p["evidence"])]
    active = structural or explicit
    conflict = len(active) > 1
    primary = active[0] if len(active) == 1 else None
    unique_dates = {}
    for mention in dates:
        key = (mention["value"], mention["role"])
        if key not in unique_dates:
            unique_dates[key] = {**mention, "evidence": list(mention["evidence"])}
        else:
            for evidence in mention["evidence"]:
                if evidence not in unique_dates[key]["evidence"]:
                    unique_dates[key]["evidence"].append(evidence)
    return {"title": inferred_title, "title_confidence": title_confidence,
            "title_evidence": title_evidence, "reporting_period": primary, "periods": periods,
            "dates": list(unique_dates.values()), "period_conflict": conflict,
            "inference_scope": {"front_logical_pages": 2, "text_truncated": False,
                                "page_selection": "first_two_distinct_page_identities",
                                "heuristic_validated": False}}


def period_matches(reporting_period: Mapping | None, requested_period: Mapping | None) -> bool:
    """Require all requested fields to match one selected period; never filter."""
    if not reporting_period or not requested_period:
        return False
    if set(requested_period) - {"year", "quarter", "half", "date"}:
        return False
    supplied = False
    for field, value in requested_period.items():
        if value is None:
            continue
        supplied = True
        if field == "date":
            actual = reporting_period.get("end_date")
            if actual is None and reporting_period.get("kind") == "date":
                actual = reporting_period.get("value")
            if str(value) != actual:
                return False
        else:
            try:
                if int(value) != int(reporting_period.get(field)):
                    return False
            except (TypeError, ValueError):
                return False
    return supplied


def owner_display_label(owner: Mapping) -> str:
    """Keep the lexical stock code/name alias that caused a possible-owner hit."""
    values = list(dict.fromkeys(str(value) for value in owner.get("matched_values", ())
                               if value is not None and str(value)))
    table = str(owner.get("table", owner.get("table_name", "")))
    key = owner.get("key", owner.get("row_key"))
    value = owner.get("value")
    context = table
    if key is not None:
        context += f" {key}={value}" if value is not None else f" {key}"
    matched = " / ".join(values)
    if matched and context:
        return f"可能属于：{matched}（{context}）"
    return f"可能属于：{matched or context or '未知对象'}"
