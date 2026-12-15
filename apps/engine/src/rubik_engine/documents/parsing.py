"""Local document extraction and character-based chunks, without model calls.

Offsets address normalized extracted text, not source bytes: pages are joined by
two newlines; blocks within a page use two newlines. Table chunks repeat a sourced
title, scope, all header rows and units; compatible adjacent PDF pages can inherit
that context. Unreliable cell extraction retains aligned original lines instead.
Source spans cover original rows, while the repeated prefix is noncontiguous
display text. table_context.body_start_in_chunk/body_end_in_chunk are separate
Unicode display offsets. Notes retain source references for storage to resolve to
readable chunk ids. Unknown headers never turn the first data row into a header.
PDF extraction uses pdfplumber (MIT); image-only pages require a separate OCR step.
"""

from __future__ import annotations

import csv
from bisect import bisect_left, bisect_right
import re
import threading
from collections import Counter
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

from rubik_engine.documents.table_context import (
    context_for_rows,
    enrich_tables,
    group_word_lines,
    incomplete_horizontal_coverage,
    positioned_line,
    raw_geometry_evidence,
    render_context,
)


@dataclass(frozen=True)
class Block:
    kind: str
    text: str
    char_start: int
    char_end: int
    section: str = ""
    rows: tuple[tuple[str, ...], ...] = ()
    table_context: dict[str, object] | None = None


@dataclass(frozen=True)
class Page:
    document_id: str
    path: str
    page_number: int
    text: str
    char_start: int
    char_end: int
    blocks: tuple[Block, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Chunk:
    document_id: str
    path: str
    page_number: int
    section: str
    text: str
    char_start: int
    char_end: int
    kind: str = "text"
    table_context: dict[str, object] | None = None
    page_start: int | None = None
    page_end: int | None = None

    def __post_init__(self):
        # This parser emits one physical/logical page per chunk. Persist the
        # explicit range so old multi-page chunks are never mistaken for these.
        if self.page_start is None and self.page_end is None:
            object.__setattr__(self, "page_start", self.page_number)
            object.__setattr__(self, "page_end", self.page_number)


@dataclass(frozen=True)
class _RawBlock:
    kind: str
    text: str
    rows: tuple[tuple[str, ...], ...] = ()
    table_context: dict[str, object] | None = None
    geometry: dict[str, object] | None = None


_HEADING = re.compile(r"^(?:#{1,6}\s+.+|第[一二三四五六七八九十百\d]+[章节篇部].*|[一二三四五六七八九十]+[、．.].{1,70})$")
_MD_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?%?")
_CID_PLACEHOLDER = re.compile(r"\(cid:\d+\)")
_PDFIUM_LOCK = threading.Lock()
INDEX_REVISION = "table-context-v4-docx-explicit-pages"


def _cell(value: object) -> str:
    return "" if value is None else str(value).strip().replace("\r\n", "\n").replace("\n", "<br>").replace("|", r"\|")


def _table(rows: Iterable[Iterable[object]], geometry: dict | None = None, *, first_row_header: bool = False) -> _RawBlock | None:
    # Preserve empty cells and zero/False values; omit only entirely blank rows.
    cleaned = [tuple(_cell(c) for c in row) for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    if not cleaned:
        return None
    width = max(map(len, cleaned))
    padded = tuple(row + ("",) * (width - len(row)) for row in cleaned)
    context = context_for_rows(padded, geometry) if not first_row_header else context_for_rows(())
    if first_row_header:
        # Structured non-PDF formats keep their established first-row contract;
        # PDF callers retain the evidence-based header-band algorithm by default.
        context.update(header_rows=[list(padded[0])], column_labels=list(padded[0]),
                       header_row_indices=[0], body_row_start=1, first_row_header=True)
    count = len(context["header_rows"])
    lines = [_row(row) for row in padded]
    if count:
        lines.insert(context["body_row_start"], _row(("---",) * width))
    return _RawBlock("table", "\n".join(lines), padded, context, geometry)


def _row(row: Iterable[str]) -> str:
    return "| " + " | ".join(row) + " |"


def _text_blocks(text: str, *, first_row_header: bool = True) -> list[_RawBlock]:
    """Retain paragraph breaks and recognize explicit Markdown/Chinese headings."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    blocks: list[_RawBlock] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            blocks.append(_RawBlock("text", "\n".join(paragraph)))
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            flush()
        elif _HEADING.match(line):
            flush()
            blocks.append(_RawBlock("heading", line))
        elif i + 1 < len(lines) and "|" in line and _MD_SEPARATOR.match(lines[i + 1]):
            flush()
            rows = [re.split(r"(?<!\\)\|", line.strip("| "))]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(re.split(r"(?<!\\)\|", lines[i].strip("| ")))
                i += 1
            table = _table(rows, first_row_header=first_row_header)
            if table:
                blocks.append(table)
            continue
        else:
            paragraph.append(line)
        i += 1
    flush()
    return blocks


class _HTMLBlocks(HTMLParser):
    """Extract visible body blocks and tables, without fetching linked resources."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[_RawBlock] = []
        self.parts: list[str] = []
        self.heading = False
        self.hidden = 0
        self.in_table = False
        self.rows: list[list[str]] = []
        self.cells: list[str] = []
        self.cell_parts: list[str] = []

    def flush(self) -> None:
        text = re.sub(r"[ \t]+", " ", "".join(self.parts)).strip()
        if text:
            self.blocks.append(_RawBlock("heading" if self.heading else "text", text))
        self.parts.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "head"}:
            self.hidden += 1
        if self.hidden:
            return
        if tag == "table":
            self.flush()
            self.in_table = True
            self.rows = []
        elif self.in_table:
            if tag == "tr":
                self.cells = []
            elif tag in {"td", "th"}:
                self.cell_parts = []
            elif tag == "br":
                self.cell_parts.append("\n")
        elif tag in {"p", "div", "li", "section", "article", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.flush()
            self.heading = tag.startswith("h") and len(tag) == 2
        elif tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "head"} and self.hidden:
            self.hidden -= 1
            return
        if self.hidden:
            return
        if self.in_table:
            if tag in {"td", "th"}:
                self.cells.append("".join(self.cell_parts).strip())
            elif tag == "tr":
                self.rows.append(self.cells)
            elif tag == "table":
                table = _table(self.rows, first_row_header=True)
                if table:
                    self.blocks.append(table)
                self.in_table = False
        elif tag in {"p", "div", "li", "section", "article", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.flush()
            self.heading = False

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            (self.cell_parts if self.in_table else self.parts).append(data)


def _html(text: str) -> list[_RawBlock]:
    parser = _HTMLBlocks()
    parser.feed(text)
    parser.close()
    parser.flush()
    return parser.blocks


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeError:
            pass
    raise ValueError("Text encoding must be UTF-8, UTF-16 with BOM, or GB18030")


def _pdfium_text(path: Path, page_index: int) -> str:
    """Decode missing-ToUnicode fonts with the permissive PDFium backend.

    PDFium native calls must not run concurrently in threads within one process.
    A fallback avoids indexing CID numbers as document content; it cannot prove
    that a broken font's recovered Unicode is readable or semantically correct.
    """
    import pypdfium2

    with _PDFIUM_LOCK:
        document = pypdfium2.PdfDocument(path)
        try:
            page = document[page_index]
            try:
                text_page = page.get_textpage()
                try:
                    return text_page.get_text_range()
                finally:
                    text_page.close()
            finally:
                page.close()
        finally:
            document.close()


def _without_numeric_underline_glyphs(page):
    """Filter only decorative underscore glyphs geometrically over amounts.

    Observed source PDFs use tall underscore text boxes as underlines. Their
    boxes overlap the smaller digit boxes, project across the digits, and start
    within pdfplumber's ordinary word y tolerance. They otherwise interleave
    with digits during coordinate-based word assembly. Inline literal underscores
    neither overlap a digit's x interval nor extend below its character box.
    No digit, other text character or graphical table edge is filtered.
    """
    from pdfplumber.utils.text import DEFAULT_Y_TOLERANCE

    digits = sorted((glyph for glyph in page.chars
                     if len(glyph["text"]) == 1 and glyph["text"].isdecimal() and glyph.get("upright", True)),
                    key=lambda glyph: glyph["top"])
    tops = [glyph["top"] for glyph in digits]
    removed = set()
    for glyph in page.chars:
        if glyph["text"] != "_" or not glyph.get("upright", True):
            continue
        start = bisect_left(tops, glyph["top"] - DEFAULT_Y_TOLERANCE)
        end = bisect_right(tops, glyph["top"] + DEFAULT_Y_TOLERANCE)
        if any(glyph["top"] < digit["bottom"] < glyph["bottom"] and
               max(glyph["x0"], digit["x0"]) < min(glyph["x1"], digit["x1"])
               for digit in digits[start:end]):
            removed.add(id(glyph))
    return page.filter(lambda obj: id(obj) not in removed) if removed else page


def _pdf(path: Path) -> tuple[list[list[_RawBlock]], dict[int, tuple[str, ...]]]:
    import pdfplumber
    from pdfplumber.table import TableSettings

    pages = []
    warnings = {}
    with pdfplumber.open(path) as document:
        for page in document.pages:
            extraction_page = page
            try:
                extraction_page = _without_numeric_underline_glyphs(page)
                words = extraction_page.extract_words()
                if any(_CID_PLACEHOLDER.search(word["text"]) for word in words):
                    recovered = _pdfium_text(path, page.page_number - 1)
                    if not recovered.strip() or _CID_PLACEHOLDER.search(recovered):
                        raise ValueError(f"PDF font mapping could not be decoded on page {page.page_number}")
                    pages.append(_text_blocks(recovered, first_row_header=False))
                    warnings[page.page_number] = ("pdf_font_mapping_fallback: recovered Unicode may remain garbled; table structure is unavailable on this page",)
                    continue
                settings = TableSettings.resolve({})
                tables = extraction_page.find_tables(table_settings=settings)
                all_boxes = [table.bbox for table in tables]
                atoms: list[tuple[float, float, _RawBlock]] = []
                boxes = []
                fallback_bands: list[tuple[float, float]] = []
                for table_number, table in enumerate(tables):
                    if any(not (table.bbox[3] < top or table.bbox[1] > bottom) for top, bottom in fallback_bands):
                        continue
                    geometry = {
                        "page_width": page.width,
                        "column_edges": sorted({x for cell in table.cells for x in (cell[0], cell[2])}),
                        "row_cells": [[list(cell) if cell else None for cell in row.cells] for row in table.rows],
                        "snap_x_tolerance": settings.snap_x_tolerance,
                        "bbox": list(table.bbox),
                    }
                    block = _table(table.extract(), geometry)
                    if block:
                        # Reuse the observed malformed-table and number-loss guards.
                        # Rejected cells retain the original aligned source lines.
                        cells = [cell for row in block.rows for cell in row]
                        total = sum(map(len, cells))
                        bad_shape = len(block.rows) >= 4 and total > 0 and sum(map(len, block.rows[0])) > total * 0.5 and sum(not c for c in cells) > len(cells) * 0.5
                        a, b, c, d = table.bbox
                        source_text = " ".join(w["text"] for w in words if a <= (w["x0"] + w["x1"]) / 2 <= c and b <= (w["top"] + w["bottom"]) / 2 <= d)
                        others = [box for index, box in enumerate(all_boxes) if index != table_number]
                        incomplete = incomplete_horizontal_coverage(words, table.bbox, others, settings.snap_x_tolerance)
                        if bad_shape or Counter(_NUMBER.findall(source_text)) - Counter(_NUMBER.findall(block.text)) or incomplete:
                            # A narrow middle-column candidate must not remove row
                            # labels/other amounts from its source line band.
                            # A full-width aligned fallback owns the entire connected
                            # row band, including other candidate grids in that band.
                            # Excluding their words and then masking the band loses
                            # actual columns; emitting them too duplicates amounts.
                            while True:
                                connected = [box for box in all_boxes if not (box[3] < b or box[1] > d)]
                                top = min(box[1] for box in connected)
                                bottom = max(box[3] for box in connected)
                                if (top, bottom) == (b, d):
                                    break
                                b, d = top, bottom
                            atoms = [atom for atom in atoms if not atom[2].geometry or atom[2].geometry["bbox"][3] < b or atom[2].geometry["bbox"][1] > d]
                            boxes = [box for box in boxes if box[3] < b or box[1] > d]
                            raw_words = [word for word in words if b <= (word["top"] + word["bottom"]) / 2 <= d]
                            word_lines = group_word_lines(raw_words, settings.snap_y_tolerance)
                            raw_lines = [positioned_line(line) for _, line in word_lines]
                            if raw_lines:
                                rows = tuple((line,) for line in raw_lines)
                                raw_context = context_for_rows(rows, mode="raw_aligned")
                                # An invalid cell grid supplies no continuation proof.
                                raw_geometry = {**geometry, "column_edges": [], "bbox": [0, b, page.width, d]}
                                prior_bottom = max((box[3] for box in all_boxes if box[3] < b), default=0)
                                raw_geometry.update(raw_geometry_evidence(words, word_lines, b, prior_bottom,
                                                                          settings.snap_x_tolerance, settings.snap_y_tolerance))
                                block = _RawBlock("table", "\n".join(raw_lines), rows, raw_context, raw_geometry)
                                boxes.append((0, b, page.width, d))
                                fallback_bands.append((b, d))
                                atoms.append((b, 0, block))
                                reason = "incomplete_columns" if incomplete else "unreliable_cells"
                                warnings[page.page_number] = (*warnings.get(page.page_number, ()), f"pdf_table_structure_fallback: {reason}; original aligned lines retained")
                        else:
                            boxes.append(table.bbox)
                            atoms.append((table.bbox[1], table.bbox[0], block))
                lines: list[tuple[float, list[dict]]] = []
                for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
                    x = (word["x0"] + word["x1"]) / 2
                    y = (word["top"] + word["bottom"]) / 2
                    if any(a <= x <= c and b <= y <= d for a, b, c, d in boxes):
                        continue
                    if lines and abs(lines[-1][0] - word["top"]) <= 3:
                        lines[-1][1].append(word)
                    else:
                        lines.append((word["top"], [word]))
                # Group adjacent lines into paragraphs, keeping intervening tables in order.
                paragraph: list[str] = []
                paragraph_top = 0.0
                last_bottom = 0.0

                def flush() -> None:
                    if paragraph:
                        for block in _text_blocks("\n".join(paragraph), first_row_header=False):
                            atoms.append((paragraph_top, 0.0, block))
                        paragraph.clear()

                for top, line in lines:
                    text = " ".join(w["text"] for w in sorted(line, key=lambda w: w["x0"]))
                    height = max(w["bottom"] - w["top"] for w in line)
                    if paragraph and (top - last_bottom > height * 0.7 or any(last_bottom <= box[1] < top for box in boxes)):
                        flush()
                    if not paragraph:
                        paragraph_top = top
                    paragraph.append(text)
                    last_bottom = max(w["bottom"] for w in line)
                flush()
                blocks = [block for _, _, block in sorted(atoms, key=lambda x: (x[0], x[1]))]
                pages.append(blocks)
                if not any(block.text.strip() for block in blocks):
                    warnings[page.page_number] = (*warnings.get(page.page_number, ()), "pdf_no_extractable_text: page has no readable text; scanned/image-only content requires OCR")
            except Exception as exc:
                pages.append([])
                warnings[page.page_number] = (*warnings.get(page.page_number, ()),
                    f"pdf_page_extraction_failed: page skipped ({type(exc).__name__})")
            finally:
                if extraction_page is not page:
                    extraction_page.close()
                page.close()
    return pages, warnings


def _docx(path: Path) -> list[list[_RawBlock]]:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(path)
    pages: list[list[_RawBlock]] = [[]]
    last_break = None

    def page_break(kind):
        nonlocal last_break
        # Word can save a rendered marker after an author-inserted hard break.
        # It denotes the same boundary, rather than another blank page.
        if kind != 'rendered' or last_break not in {'hard', 'before'}:
            pages.append([])
        last_break = kind if last_break not in {'hard', 'before'} else last_break

    for element in document.element.body:
        if element.tag.endswith("}p"):
            paragraph = Paragraph(element, document)
            before = paragraph.paragraph_format.page_break_before
            style = paragraph.style
            while before is None and style is not None:
                before = style.paragraph_format.page_break_before
                style = style.base_style
            if before and pages[-1]:
                page_break('before')
            kind = "heading" if (paragraph.style and paragraph.style.name.lower().startswith("heading")) else "text"
            text: list[str] = []

            def flush():
                nonlocal last_break
                value = ''.join(text).strip()
                if value:
                    pages[-1].append(_RawBlock(kind, value))
                    last_break = None
                text.clear()

            # Run.text/Paragraph.text omit page breaks. Walk the source XML so
            # a break inside a run or hyperlink retains its exact text boundary.
            for node in element.iter():
                if node.tag == qn('w:t'):
                    text.append(node.text or '')
                elif node.tag in {qn('w:tab'), qn('w:ptab')}:
                    text.append('\t')
                elif node.tag == qn('w:noBreakHyphen'):
                    text.append('-')
                elif node.tag == qn('w:cr'):
                    text.append('\n')
                elif node.tag == qn('w:br'):
                    if node.get(qn('w:type')) == 'page':
                        flush()
                        page_break('hard')
                    elif node.get(qn('w:type')) != 'column':
                        text.append('\n')
                elif node.tag == qn('w:lastRenderedPageBreak'):
                    flush()
                    page_break('rendered')
            flush()
        elif element.tag.endswith("}tbl"):
            table = _table([[cell.text for cell in row.cells] for row in Table(element, document).rows], first_row_header=True)
            if table:
                pages[-1].append(table)
                last_break = None
    # Preserve authored/saved boundaries only; never infer Word layout from
    # text length, fonts, keep-with-next or available page height.
    return pages


def _xlsx(path: Path) -> list[list[_RawBlock]]:
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=False)
    pages = []
    try:
        for sheet in book.worksheets:
            blocks = [_RawBlock("heading", sheet.title)]
            table = _table(sheet.iter_rows(values_only=True), first_row_header=True)
            if table:
                blocks.append(table)
            pages.append(blocks)
    finally:
        book.close()
    return pages


def parse_file(path: str | Path, *, document_id: str | None = None) -> list[Page]:
    """Parse one supported local file; unsupported types raise ``ValueError``.

    PDF page numbers are physical; DOCX uses authored/saved page boundaries;
    XLSX pages are worksheets; other formats have one logical page.
    ``document_id`` defaults to the absolute path, never a digest.
    Exceptions from malformed/encrypted files propagate to the ingest caller.
    """
    source = Path(path).resolve()
    suffix = source.suffix.lower()
    warnings_by_page: dict[int, tuple[str, ...]] = {}
    if suffix == ".pdf":
        raw_pages, warnings_by_page = _pdf(source)
    elif suffix == ".docx":
        raw_pages = _docx(source)
    elif suffix == ".xlsx":
        raw_pages = _xlsx(source)
    elif suffix in {".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".tsv", ".eml"}:
        data = source.read_bytes()
        if suffix == ".eml":
            message = BytesParser(policy=policy.default).parsebytes(data)
            body = message.get_body(preferencelist=("plain", "html"))
            blocks = [_RawBlock("heading", str(message["subject"]))] if message["subject"] else []
            if body:
                content = body.get_content()
                blocks.extend(_html(content) if body.get_content_type() == "text/html" else _text_blocks(content))
            raw_pages = [blocks]
        else:
            text = _decode(data)
            if suffix in {".html", ".htm"}:
                raw_pages = [_html(text)]
            elif suffix in {".csv", ".tsv"}:
                import io

                try:
                    dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
                except csv.Error:
                    dialect = csv.excel_tab if suffix == ".tsv" else csv.excel
                table = _table(csv.reader(io.StringIO(text, newline=""), dialect), first_row_header=True)
                raw_pages = [[table] if table else []]
            else:
                raw_pages = [_text_blocks(text)]
    else:
        raise ValueError(f"Unsupported document format: {suffix or '(none)'}")

    pages = []
    geometries = {}
    offset = 0
    section = ""
    source_name = str(source)
    for number, raw_blocks in enumerate(raw_pages, 1):
        start = offset
        blocks = []
        texts = []
        for raw in raw_blocks:
            if texts:
                offset += 2
            if raw.kind == "heading":
                section = re.sub(r"^#{1,6}\s+", "", raw.text)
            blocks.append(Block(raw.kind, raw.text, offset, offset + len(raw.text), section, raw.rows, raw.table_context))
            if raw.geometry:
                geometries[(number, offset)] = raw.geometry
            texts.append(raw.text)
            offset += len(raw.text)
        pages.append(Page(document_id or source_name, source_name, number, "\n\n".join(texts), start, offset, tuple(blocks), warnings_by_page.get(number, ())))
        offset += 2
    return enrich_tables(pages, geometries)


def _text_chunks(page: Page, start: int, end: int, section: str, target: int, overlap: int, table_context: dict | None = None) -> list[Chunk]:
    chunks = []
    while start < end:
        stop = min(start + target, end)
        if stop < end:
            window = page.text[start - page.char_start:stop - page.char_start]
            # Prefer paragraph/sentence boundaries while keeping substantial chunks.
            cuts = [m.end() for m in re.finditer(r"\n\n|[。！？!?；;](?:\s|$)?|\.(?:\s|$)", window)]
            preferred = [cut for cut in cuts if cut >= target // 2]
            if preferred:
                stop = start + preferred[-1]
        text = page.text[start - page.char_start:stop - page.char_start]
        left = len(text) - len(text.lstrip())
        right = len(text.rstrip())
        if right > left:
            body = text[left:right]
            rendered, context = render_context(table_context, body) if table_context else (body, None)
            chunks.append(Chunk(page.document_id, page.path, page.page_number, section, rendered, start + left, start + right, table_context=context))
        if stop == end:
            break
        start = max(start + 1, stop - min(overlap, (stop - start) // 2))
    return chunks


def _table_chunks(page: Page, block: Block, target: int) -> list[Chunk]:
    context = block.table_context or context_for_rows(block.rows)
    raw = context.get("mode") == "raw_aligned"
    # Only this block's own explicit header band is omitted from the body.
    # Inherited/external headers have no contiguous span in this block.
    own = context_for_rows(block.rows)
    if context.get("first_row_header"):
        own = {"body_row_start": 1, "header_rows": block.rows[:1]}
    skip = own["body_row_start"] + (1 if own["header_rows"] and not raw else 0)
    lines = block.text.splitlines(keepends=True)
    cursor = block.char_start
    body_lines = []
    for index, line in enumerate(lines):
        value = line.rstrip("\r\n")
        if index >= skip:
            body_lines.append((value, cursor, cursor + len(value)))
        cursor += len(line)
    if not body_lines:
        body_lines = [(block.text, block.char_start, block.char_end)]
    prefix_size = len(render_context(context, "")[0])
    chunks = []
    parts = []

    def flush() -> None:
        if parts:
            body = "\n".join(line for line, _, _ in parts)
            text, metadata = render_context(context, body)
            chunks.append(Chunk(page.document_id, page.path, page.page_number, block.section, text, parts[0][1], parts[-1][2], "table", metadata))
            parts.clear()

    for line in body_lines:
        if parts and prefix_size + sum(len(part[0]) + 1 for part in parts) + len(line[0]) > target:
            flush()
        parts.append(line)
    flush()
    return chunks


def chunk_pages(pages: Iterable[Page], target_chars: int = 650, overlap: float = 0.15) -> list[Chunk]:
    """Chunk headings/paragraphs near 650 Unicode characters with 15% overlap.

    Chunks never cross page, section or table boundaries. Table rows are atomic,
    repeat their header and do not overlap; one oversized row can exceed target.
    This is a character budget, not a token or byte budget.
    """
    if target_chars < 1 or not 0 <= overlap < 1:
        raise ValueError("target_chars must be positive and overlap must be in [0, 1)")
    chunks = []
    for page in pages:
        blocks = page.blocks or (Block("text", page.text, page.char_start, page.char_end),)
        pending: list[Block] = []

        def flush() -> None:
            if pending:
                chunks.extend(_text_chunks(page, pending[0].char_start, pending[-1].char_end, pending[0].section, target_chars, int(target_chars * overlap)))
                pending.clear()

        for block in blocks:
            if block.kind == "table":
                flush()
                chunks.extend(_table_chunks(page, block, target_chars))
            elif block.table_context:
                flush()
                chunks.extend(_text_chunks(page, block.char_start, block.char_end, block.section, target_chars, int(target_chars * overlap), block.table_context))
            else:
                if pending and pending[-1].section != block.section:
                    flush()
                pending.append(block)
        flush()
    return chunks
