"""表范围规则。

写法由类型的 ``AllowlistStyle`` 决定：两段（``levels=1``）每行 ``schema.table`` 或 ``schema table``，``*`` / ``?`` 通配只允许在表名；
双引号组件沿用稳定 ID 语法，例如 ``scope." order lines "`` 保留物理名首尾空格；引号内的表名按字面匹配。
一段（``levels=0``，没有 schema 的类型）每行整行是名字或模式，schema 固定为伪 schema，加双引号表示按字面当一张表。
规则编译成正则后只匹配内省出的元数据，**从不把 pattern 传进 SQL**。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from rubiksql_hb.identifiers import RelationIdentifier

from ..errors import ValidationError
from .kinds.model import AllowlistStyle

__all__ = ["HINT_MARK", "AllowlistError", "Rule", "expand_rules", "parse_rules"]

#: 错误文字里「写法建议」的标记（只在建议与两段写法不同时出现）
HINT_MARK = "；写法："

_WILDCARDS = frozenset("*?")


class AllowlistError(ValidationError):
    """表范围规则不合法或匹配不到任何表。"""

    def __init__(self, message: str, *, source_line: str | None = None, style: AllowlistStyle | None = None):
        self.source_line = source_line
        # 一段写法（ES 等）的建议与两段不同，随文字进入任务事件，历史读取时 ``jobs/failures`` 按标记取回；
        # 两段写法用 ``jobs/failures`` 的固定建议，文字与改前相同。
        self.hint = style.hint() if style is not None and style.levels == 0 else None
        if self.hint:
            message += f"{HINT_MARK}{self.hint}"
        # 原文随异常进入任务事件；历史读取时也能取回真正写错的那一行。
        if source_line is not None:
            message += f"；规则原文：{json.dumps(source_line, ensure_ascii=False)}"
        super().__init__(message)


#: 没有声明写法时（老调用方）按两段名解析
_TWO_LEVEL = AllowlistStyle(levels=1, case_sensitive=False)


@dataclass(frozen=True, slots=True)
class Rule:
    schema: str
    pattern: str
    line: int
    #: 双引号括起：模式本身就是表名，``*`` / ``?`` 不展开
    literal: bool = False
    #: 一段写法或带引号两段写法的原样一行（不带伪 schema）
    raw: str | None = None
    #: 以它开头的隐藏表只在模式也以它开头时匹配
    hidden_prefix: str | None = None

    @property
    def text(self) -> str:
        return self.raw if self.raw is not None else f"{self.schema}.{self.pattern}"

    @property
    def is_wildcard(self) -> bool:
        return not self.literal and any(ch in _WILDCARDS for ch in self.pattern)

    def regex(self, *, case_sensitive: bool) -> re.Pattern[str]:
        parts: list[str] = []
        for ch in self.pattern:
            if ch == "*" and not self.literal:
                parts.append(".*")
            elif ch == "?" and not self.literal:
                parts.append(".")
            else:
                parts.append(re.escape(ch))
        hidden = ""
        if self.hidden_prefix and not self.pattern.startswith(self.hidden_prefix):
            hidden = f"(?!{re.escape(self.hidden_prefix)})"
        return re.compile("^" + hidden + "".join(parts) + "$", 0 if case_sensitive else re.IGNORECASE)


def parse_rules(text: str, style: AllowlistStyle | None = None, pseudo_schema: str | None = None) -> list[Rule]:
    """解析多行规则文本；空行与 ``#`` 注释行忽略；重复规则去重（保留首次出现）。"""
    style = style or _TWO_LEVEL
    if style.levels == 0:
        return _parse_flat(text, style, pseudo_schema or "")
    rules: list[Rule] = []
    seen: set[tuple[str, str, bool]] = set()
    for number, raw in enumerate(str(text or "").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        literal = False
        if '"' in line:
            try:
                relation = RelationIdentifier.from_stable_id(line)
                if relation.schema is None:
                    raise ValueError("schema required")
            except (TypeError, ValueError):
                raise AllowlistError(f"表范围第 {number} 行格式不正确：请完整引用 schema.table 的名字组件", source_line=line) from None
            schema, pattern = relation.schema, relation.relation
            literal = line.endswith('"')
        elif len(parts) == 2 and "." not in parts[0] and "." not in parts[1]:
            schema, pattern = parts
        elif len(parts) == 1 or "." in line:
            # 点已经分隔 Schema 和表名；内部空格属于标识符，不能再按空白拆分。
            names = line.split(".")
            if len(names) != 2 or not all(names):
                raise AllowlistError(f"表范围第 {number} 行格式不正确：请使用 schema.table 或 schema table，例如 public.orders", source_line=line)
            schema, pattern = names
        else:
            raise AllowlistError(f"表范围第 {number} 行格式不正确：每行只写一条 schema.table 或 schema table", source_line=line)
        if any(ch in _WILDCARDS for ch in schema):
            raise AllowlistError(f"表范围第 {number} 行：请指定具体 Schema，通配符 * 和 ? 只能用于表名", source_line=line)
        if any(ch in schema or ch in pattern for ch in "\"'`;/\\"):
            raise AllowlistError(f"表范围第 {number} 行含有不允许的字符", source_line=line)
        key = (schema, pattern, literal)
        if key in seen:
            continue
        seen.add(key)
        rules.append(Rule(schema=schema, pattern=pattern, line=number, literal=literal, raw=line if '"' in line else None))
    return rules


def _parse_flat(text: str, style: AllowlistStyle, schema: str) -> list[Rule]:
    """一段写法：每行一个名字或模式，schema 固定为伪 schema；``"…"`` 按字面当一张表；开头的 ``style.prefix`` 去掉。"""
    allowed = re.compile(f"^[{style.name_chars}*?]+$") if style.name_chars else None
    rules: list[Rule] = []
    seen: set[tuple[str, bool]] = set()
    for number, raw in enumerate(str(text or "").splitlines(), start=1):
        line = style.normalize(raw)
        if not line or line.startswith("#"):
            continue
        literal = style.quoted_literal and len(line) >= 2 and line[0] == line[-1] == '"'
        pattern = line[1:-1] if literal else line
        if not pattern or any(ch in pattern for ch in "\"'`;/\\ ") or (allowed is not None and not allowed.match(pattern)):
            raise AllowlistError(f"表范围第 {number} 行含有不允许的字符", source_line=line, style=style)
        if ":" in pattern:
            cluster, _, target = pattern.partition(":")
            if (not cluster or not target or ":" in target
                    or cluster.startswith(("_", "-", "+", "."))
                    or target.startswith(("_", "-", "+"))):
                raise AllowlistError(f"表范围第 {number} 行跨集群索引写法不正确（应为 <远端集群>:<索引名>）", source_line=line, style=style)
        key = (pattern, literal)
        if key in seen:
            continue
        seen.add(key)
        rules.append(Rule(schema=schema, pattern=pattern, line=number, literal=literal, raw=line, hidden_prefix=style.hidden_prefix))
    return rules


def expand_rules(
    rules: list[Rule],
    relations: list[tuple[str, str]],
    *,
    case_sensitive: bool,
    allow_empty: bool = False,
    style: AllowlistStyle | None = None,
) -> list[tuple[str, str]]:
    """把规则按顺序展开成 ``(schema, table)`` 列表（去重、保持首次命中的顺序）。

    Raises:
        AllowlistError: 某条规则匹配不到任何表。
    """
    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def same(a: str, b: str) -> bool:
        return a == b if case_sensitive else a.casefold() == b.casefold()

    for rule in rules:
        regex = rule.regex(case_sensitive=case_sensitive)
        hits = [(schema, table) for schema, table in relations if same(schema, rule.schema) and regex.match(table)]
        if not hits:
            if allow_empty:
                continue
            if style is not None and style.levels == 0:
                raise AllowlistError(f"表范围规则 {rule.text} 没有匹配到任何表，请核对{style.noun}名或模式", style=style)
            hint = "请核对 Schema 名与表名（区分大小写）" if case_sensitive else "请核对 Schema 名与表名"
            raise AllowlistError(f"表范围规则 {rule.text} 没有匹配到任何表，{hint}")
        for hit in hits:
            if hit not in seen:
                seen.add(hit)
                selected.append(hit)
    return selected
