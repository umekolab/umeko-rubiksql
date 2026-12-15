"""说明 CSV 与规则 JSON 的解析。纯函数，不碰 HB。"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..errors import Unprocessable

# Labels that annotators leave in front of free text and that say nothing about the column.
# They would otherwise sit in every desc and in every retrieval vector. Extend as new ones show up.
ANNOTATION_LABELS = ("commonsense evidence:", "commonsense reasoning:")
_LABELS = re.compile("|".join(re.escape(label) for label in ANNOTATION_LABELS), re.IGNORECASE)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def clean_text(text: str) -> str:
    """Documentation as people exported it, made fit for desc: no control characters
    (broken bullets from old encodings), no annotator labels, no ragged whitespace."""
    text = _CONTROL.sub("", (text or "").replace("\r\n", "\n").replace("\r", "\n"))
    text = _LABELS.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def decode_text(data: bytes) -> str:
    """说明 CSV / 规则 JSON 的文本：先按 UTF-8（含 BOM）读；不是 UTF-8 再按 GB18030 读（中文 Excel 另存的 CSV 默认是 GBK）。
    GB18030 几乎能解任何字节，cp1252 这类西文编码也能「解」成一串生僻字，所以只在解出来的非 ASCII 字符基本都是
    GB2312 里的常用汉字和中文标点时才采用。都不行时抛出 UTF-8 的 UnicodeDecodeError，由调用方转成「不是标准格式」。"""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        utf8_error = exc
    try:
        text = data.decode("gb18030")
    except UnicodeDecodeError:
        raise utf8_error from None
    wide = [ch for ch in text if ord(ch) > 0x7F]
    common = sum(1 for ch in wide if _in_gb2312(ch))
    if wide and common / len(wide) >= 0.95:
        return text
    raise utf8_error


def _in_gb2312(ch: str) -> bool:
    try:
        ch.encode("gb2312")
    except UnicodeEncodeError:
        return False
    return True


def _name_key(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", value).casefold()


def with_display_name(display: str, column: str, description: str) -> str:
    """Put the business display name in front when it adds something the identifier does not."""
    display = clean_text(display)
    if not display or _name_key(display) == _name_key(column):
        return description
    if not description:
        return display
    return description if description.casefold().startswith(display.casefold()) else f"{display}: {description}"


@dataclass
class ColumnNote:
    table: str
    column: str
    description: str = ""
    knowledge_metadata: dict[str, str] = field(default_factory=dict)
    document_id: str = ""


#: 说明 CSV 的两种标准写法：一张表一个文件（旧版 BIRD 表头）/ 一个文件装多张表（带 table 列）
CSV_TABLE = "csv-table"
CSV_AGGREGATE = "csv-aggregate"


@dataclass
class Descriptions:
    columns: list[ColumnNote]
    tables: dict[str, str]
    warnings: list[str]
    documents: list[dict] = field(default_factory=list)
    #: 每个文件识别出的标准写法（相对路径 → CSV_TABLE / CSV_AGGREGATE）
    formats: dict[str, str] = field(default_factory=dict)


def parse_descriptions(directory: Path) -> Descriptions:
    """解析目录里的全部说明 CSV（新版汇总格式或旧版 BIRD 一表一文件），逐文件解析后合并。"""
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() == ".csv")
    if not files:
        raise Unprocessable("说明目录里没有 CSV 文件")
    merged = Descriptions(columns=[], tables={}, warnings=[])
    for file in files:
        one = parse_description_file(file, file.relative_to(directory).as_posix())
        merged.columns.extend(one.columns)
        for table, td in one.tables.items():
            merged.tables.setdefault(table, td)
        merged.warnings.extend(one.warnings)
        merged.documents.extend(one.documents)
        merged.formats.update(one.formats)
    return merged


def parse_description_file(file: Path, relative_name: str | None = None) -> Descriptions:
    """解析一个说明 CSV。上传时逐文件校验、构建时逐文件合并都走这里；格式不对抛 Unprocessable。"""
    relative_name = relative_name or file.name
    columns: list[ColumnNote] = []
    tables: dict[str, str] = {}
    warnings: list[str] = []
    documents: list[dict] = []
    document_id = f"customer-description-csv:{relative_name}"
    document_tables: dict[str, dict] = {}
    seen_in_file: dict[tuple[str, str], int] = {}
    try:
        text = decode_text(file.read_bytes())
    except UnicodeDecodeError as exc:
        raise Unprocessable(f"{file.name}：不是 UTF-8 或 GBK 编码的文本，无法按 CSV 读取") from exc
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise Unprocessable(f"{file.name}：没有表头")
    headers = {h.strip().lower(): h for h in reader.fieldnames if h and h.strip()}
    # 表头留空的列（常见于 Excel 里多写了一列取值含义）和比表头多出来的格子：内容不丢，并进取值说明 / 说明
    unnamed = [h for h in reader.fieldnames if not (h or "").strip()]
    rows_with_unnamed = 0
    legacy = "column" not in headers and "original_column_name" in headers
    if "column" not in headers and not legacy:
        raise Unprocessable(f"{file.name}：缺少必填列 column 或 original_column_name")
    known = {
        "table", "column", "description", "table_description",
        "original_column_name", "column_name", "column_description", "data_format", "value_description",
    }
    for h in headers:
        if h not in known:
            warnings.append(f"{file.name}：忽略未知列 {h}")
    default_table = file.stem
    for line_no, row in enumerate(reader, start=2):
        def get(key: str, _row: dict = row, _headers: dict = headers) -> str:
            value = (_row.get(_headers[key]) or "") if key in _headers else ""
            # CSV name cells identify physical objects; only descriptive prose
            # is trimmed. Quoted cells may deliberately contain outer spaces.
            return value if key in {"table", "column", "original_column_name"} else value.strip()

        stray = [(row.get(h) or "").strip() for h in unnamed] + [(v or "").strip() for v in row.get(None) or []]
        stray_text = clean_text("\n".join(v for v in stray if v))
        if stray_text:
            rows_with_unnamed += 1

        table = get("table") or default_table
        column = get("original_column_name") if legacy else get("column")
        if not column:
            required = "original_column_name" if legacy else "column"
            raise Unprocessable(f"{file.name} 第 {line_no} 行：{required} 为空")
        duplicate_key = (table.casefold(), column)
        first_line = seen_in_file.get(duplicate_key)
        if first_line is not None:
            raise Unprocessable(
                f"{file.name} 第 {line_no} 行：表 {table!r} 的列 {column!r} 重复（首次出现在第 {first_line} 行）"
            )
        seen_in_file[duplicate_key] = line_no
        td = clean_text(get("table_description"))
        if td and table not in tables:
            tables[table] = td
        table_document = document_tables.setdefault(
            table.casefold(), {"relation": table, "columns": []}
        )
        if td and "description" not in table_document:
            table_document["description"] = td
        if legacy:
            description = with_display_name(get("column_name"), column, clean_text(get("column_description")))
            value_description = clean_text("\n".join(v for v in (get("value_description"), stray_text) if v))
            if value_description:
                suffix = f"Value/domain description: {value_description}"
                description = f"{description}\n{suffix}" if description else suffix
            metadata: dict[str, str] = {}
            if description:
                metadata["description"] = description
            data_format = get("data_format")
            if data_format:
                metadata["data_format"] = data_format
            note = ColumnNote(
                table=table,
                column=column,
                description=description,
                knowledge_metadata=metadata,
                document_id=document_id,
            )
            columns.append(note)
            table_document["columns"].append({"name": column, **metadata})
        else:
            description = clean_text("\n".join(v for v in (get("description"), stray_text) if v))
            note = ColumnNote(
                table=table,
                column=column,
                description=description,
                document_id=document_id,
            )
            columns.append(note)
            column_document = {"name": column}
            if description:
                column_document["description"] = description
            table_document["columns"].append(column_document)
    if rows_with_unnamed:
        target = "value_description" if legacy else "description"
        warnings.append(f"{file.name}：{rows_with_unnamed} 行在没有表头的列里写了内容，已并入 {target}")
    documents.append({"document_id": document_id, "tables": list(document_tables.values())})
    return Descriptions(columns=columns, tables=tables, warnings=warnings, documents=documents,
                        formats={relative_name: CSV_AGGREGATE if "table" in headers else CSV_TABLE})


@dataclass
class RuleSpec:
    title: str
    description: str
    tags: list[str] = field(default_factory=list)
    triggers: list[str] = field(default_factory=list)
    scope: str = ""
    example: str = ""


@dataclass(frozen=True)
class RuleDuplicate:
    """同一个规则标题出现在两个文件里：first 是先出现（保留）的文件，second 是重复的那份。"""

    title: str
    first: str
    second: str


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", str(title).strip()).strip("_").lower()[:255]


def rule_files(path: Path) -> list[Path]:
    """规则可以是一个 JSON 文件，也可以是一个目录（多文件上传，含模型转换出的 converted/ 子目录）。"""
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".json")
    return [path]


def parse_rules_files(paths: list[Path], root: Path | None = None) -> tuple[list[RuleSpec], list[RuleDuplicate]]:
    """逐文件解析后合并；同一标题跨文件重复时只保留先出现的那条，重复项如实返回，由调用方决定是拒绝还是提示。"""
    rules: list[RuleSpec] = []
    duplicates: list[RuleDuplicate] = []
    first_seen: dict[str, str] = {}
    for path in paths:
        label = path.relative_to(root).as_posix() if root else path.name
        for rule in parse_rules(path):
            if rule.title in first_seen:
                duplicates.append(RuleDuplicate(rule.title, first_seen[rule.title], label))
                continue
            first_seen[rule.title] = label
            rules.append(rule)
    return rules, duplicates


def _reject_constant(_: str):
    # 严格 JSON：NaN / Infinity 进了知识库后既写不进 SQL 也序列化不出去，在入口就挡掉。
    raise Unprocessable("规则 JSON 不能包含 NaN / Infinity")


def parse_rules(path: Path) -> list[RuleSpec]:
    try:
        data = json.loads(decode_text(path.read_bytes()), parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise Unprocessable(f"规则 JSON 解析失败：第 {exc.lineno} 行 {exc.msg}") from exc
    except UnicodeDecodeError as exc:
        # 与说明 CSV 一致：不是 UTF-8 也算「不是标准格式」，交给初始化时的模型转换，而不是整包上传失败。
        raise Unprocessable(f"{path.name}：不是 UTF-8 或 GBK 编码的文本，无法按 JSON 读取") from exc
    if isinstance(data, dict):
        data = data.get("rules")
    if not isinstance(data, list):
        raise Unprocessable("规则 JSON 必须是数组或 {\"rules\": [...]}")
    seen: set[str] = set()
    rules: list[RuleSpec] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise Unprocessable(f"规则 #{index} 不是对象")
        title = str(item.get("title") or item.get("name") or item.get("label") or "").strip()
        key = normalize_title(title)
        if not key or not re.match(r"^[a-z]", key):
            raise Unprocessable(f"规则 #{index}：title 必须以英文字母开头，只含字母数字下划线（收到 {title!r}）")
        if key in seen:
            raise Unprocessable(f"规则 #{index}：title {title!r} 重复")
        seen.add(key)
        description = str(item.get("desc") or item.get("description") or item.get("rule") or item.get("text") or "").strip()
        if not description:
            raise Unprocessable(f"规则 #{index}（{title}）：description 不能为空")
        def strings(field: str, alias: str = "", *, _item: dict = item, _index: int = index, _title: str = title) -> list[str]:
            # 与旧入口一致：主字段存在时优先，空数组可显式清空；单个词不能拆成字符。
            value = _item.get(field, _item.get(alias, []))
            if isinstance(value, str):
                return [value.strip()] if value.strip() else []
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise Unprocessable(f"规则 #{_index}（{_title}）：{field} 必须是文本或文本数组")
            return list(dict.fromkeys(v.strip() for v in value if v.strip()))

        tags = strings("tags")
        triggers = strings("triggers", "aliases")
        rules.append(
            RuleSpec(
                title=key,
                description=description,
                tags=tags,
                triggers=triggers,
                scope=str(item.get("scope") or "").strip(),
                example=str(item.get("example") or "").strip(),
            )
        )
    return rules
