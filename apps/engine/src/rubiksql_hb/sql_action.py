"""Strict plain-text protocol for SQL-bearing model actions."""

import json
from dataclasses import dataclass
import re


SQL_ACTIONS = frozenset({
    "run_sql",
    "run_sql_base",
    "submit_final_sql",
    "save_sql_as_table",
    "audit_measure_grain",
})
SQL_ACTION_PROTOCOL = "sql_action_v1"
SQL_ACTION_PROTOCOL_ERROR = (
    "SQL_ACTION_PROTOCOL_ERROR: nothing was executed. Return exactly one SQL action, or native "
    "knowledge/schema tool calls with no SQL action in the same turn. Keep action tags on "
    "column-zero lines and use a fence longer than any matching delimiter inside the SQL."
)


def native_sql_call_error(native_calls: list[dict] | None = None) -> str:
    """Return the rejection notice for a SQL tool invoked as a native call.

    The generic protocol error tells the model to "return exactly one SQL action" — which is
    what the model believes it just did, since it named a SQL tool and passed it SQL. Nothing
    in that sentence identifies the actual mistake, so the model does not retry in the text
    form; judges may then reason about candidates without executing them.

    So the notice names the tool that was refused, shows the exact text form, and carries the
    model's own SQL back inside it — there is nothing left to reconstruct, only to copy. The
    boundary is restated because the failure is a boundary confusion: knowledge tools ARE
    native calls, and a model told only "SQL is text" may convert those too.

    Args:
        native_calls: The rejected calls, in either the OpenAI ``{"function": {...}}`` or the
            Anthropic ``{"name": ..., "input": ...}`` shape. Absent or unparsable arguments
            simply leave the template's placeholder in place.

    Returns:
        str: The message to deliver in place of the tool result.
    """
    name, sql = "", ""
    for call in native_calls or []:
        fn = call.get("function") or {}
        candidate = str(fn.get("name") or call.get("name") or "")
        if candidate not in SQL_ACTIONS:
            continue
        name = candidate
        raw = fn.get("arguments") if "arguments" in fn else call.get("input")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                raw = None
        if isinstance(raw, dict):
            sql = str(raw.get("sql") or "")
        break

    if not name:
        # Native calls that are all knowledge tools mean the model mixed a text SQL action
        # with a legal native turn — a different mistake, and telling it "you called SQL
        # natively" would send it to correct something it did not do.
        return SQL_ACTION_PROTOCOL_ERROR

    return (
        f"SQL_ACTION_PROTOCOL_ERROR: you called `{name}` as a NATIVE tool call. It was not "
        "executed — SQL tools are not native tools on this route.\n\n"
        "Resend it as plain text in your reply, exactly like this:\n\n"
        f"<{name}>\n```sql\n{sql or '-- your SQL here'}\n```\n"
        f"</{name}>\n\n"
        "The tag lines and both fence lines each start at column zero. Knowledge and schema "
        "tools (get_col_info, search_values, query_knowledge, get_examples, get_rules, …) are "
        "unaffected — keep calling those natively."
    )


# Native-transport era (sql_native_v2): SQL tools ride the provider tool-call channel like
# every other capability, so the only prompt text still needed is how to READ their results.
# The text-protocol constants below it stay importable for tests and archaeology, but no
# prompt includes them anymore. Decision record: the escaping failure the text protocol was
# built to prevent measured 0/31,486 native calls (67% multi-line SQL) on the 7/27 archive,
# while the protocol itself cost 5.5%/15.2% of candidate/judge turns in rejections.
SQL_RESULTS_NOTE = r"""

## Reading SQL tool results
Tabular results are strict JSON objects with `columns`, positional `rows`, and `row_count`.
Interpret their values with normal JSON semantics: strings remain strings, while `null`, booleans,
and numbers keep their native JSON types. Decode ordinary JSON string escapes before copying a
stored value into SQL.
""".rstrip()

SQL_ACTION_INSTRUCTIONS = r"""

## SQL actions are plain text, not native tools
Use native tool calls only for knowledge and schema lookups. Execute SQL by writing exactly one
of the following actions in ordinary assistant text. Natural-language analysis may appear before
or after the action. The opening tag, both fence lines, and closing tag must each occupy a complete
column-zero line.

<run_sql>
```sql
SELECT ...
```
</run_sql>

<run_sql_base>
```sql
SELECT ...
```
</run_sql_base>

<submit_final_sql>
```sql
SELECT ...
```
</submit_final_sql>

<save_sql_as_table table_name="short_name">
```sql
SELECT ...
```
</save_sql_as_table>

The SQL fence may use backticks or tildes and must be at least three characters long. Its opening
info string is exactly `sql`; the closing fence uses the same character and length. If SQL itself
contains a matching column-zero fence or action-tag line, choose a longer fence or the other fence
character. Action attributes use double-quoted values; a literal double quote in an attribute is
forbidden, and XML entities are not decoded. Never combine a SQL action with native tool calls,
and never emit more than one SQL action in a turn. SQL results return as ordinary user text inside
the matching `<..._result>` tag.
Tabular results are strict JSON objects with `columns`, positional `rows`, and `row_count`.
Interpret their values with normal JSON semantics: strings remain strings, while `null`, booleans,
and numbers keep their native JSON types. Decode ordinary JSON string escapes before copying a
stored value into SQL.
""".rstrip()
AUDIT_SQL_ACTION_INSTRUCTIONS = r"""

This route additionally supports the following SQL action:

<audit_measure_grain entity_key="answer_entity_id" measure_aliases="metric_a,metric_b">
```sql
SELECT ...
```
</audit_measure_grain>
""".rstrip()

_ACTION_PATTERN = "|".join(sorted(SQL_ACTIONS, key=len, reverse=True))
_OPEN_RE = re.compile(
    rf"^<(?P<name>{_ACTION_PATTERN})(?P<attrs>(?: [a-z_]+=\"[^\"\r\n]*\")*)>\r?$",
    re.MULTILINE,
)
_TAG_LINE_RE = re.compile(
    rf"^</?(?:{_ACTION_PATTERN})(?: [a-z_]+=\"[^\"\r\n]*\")*>\r?$",
    re.MULTILINE,
)
_MALFORMED_OPEN_LINE_RE = re.compile(
    rf"^<(?P<name>{_ACTION_PATTERN})(?P<rest>[^\r\n]*)>\r?$",
    re.MULTILINE,
)
_ACTION_LIKE_TAG_LINE_RE = re.compile(
    rf"^</?(?:{_ACTION_PATTERN})(?:[^\r\n]*)>\r?$",
    re.MULTILINE,
)
_ATTR_RE = re.compile(r' (?P<name>[a-z_]+)="(?P<value>[^"\r\n]*)"')
_OPEN_FENCE_RE = re.compile(r"^(?P<fence>`{3,}|~{3,})sql$")
_BARE_SQL_FENCE_RE = re.compile(r"^(?:`{3,}|~{3,})sql\r?$", re.MULTILINE)

_ACTION_ATTRS = {
    "run_sql": (frozenset(), frozenset()),
    "run_sql_base": (frozenset(), frozenset()),
    "submit_final_sql": (frozenset(), frozenset()),
    "save_sql_as_table": (frozenset({"table_name"}), frozenset({"table_name"})),
    "audit_measure_grain": (
        frozenset({"entity_key"}),
        frozenset({"entity_key", "measure_aliases"}),
    ),
}


@dataclass(frozen=True)
class SqlAction:
    """One validated SQL text action.

    Attributes:
        name: Runtime MCP action name.
        sql: SQL body after removing only protocol delimiters.
        inputs: Structured runtime arguments derived from the tag and SQL body.
    """

    name: str
    sql: str
    inputs: dict[str, str]


@dataclass(frozen=True)
class SqlActionParse:
    """Result of parsing one assistant message.

    Attributes:
        status: One of `ok`, `none`, `bare_fence`, `incomplete`, `multiple`, or
            `collision`.
        natural_text: Assistant text outside the action, for rule-trigger matching.
        action: Validated action when `status` is `ok`.
        detail: Stable diagnostic detail for logs and tests.
    """

    status: str
    natural_text: str
    action: SqlAction | None = None
    detail: str = ""


def _without_structural_newline(value: str) -> str:
    """Remove the one newline required immediately before a closing fence."""
    if value.endswith("\r\n"):
        return value[:-2]
    if value.endswith(("\n", "\r")):
        return value[:-1]
    return value


def _parse_attrs(name: str, text: str) -> tuple[dict[str, str] | None, str]:
    """Validate one action tag's small attribute set."""
    matches = list(_ATTR_RE.finditer(text))
    if "".join(match.group(0) for match in matches) != text:
        return None, "invalid action attributes"
    attrs: dict[str, str] = {}
    for match in matches:
        key = match.group("name")
        if key in attrs:
            return None, f"duplicate attribute: {key}"
        attrs[key] = match.group("value")
    required, allowed = _ACTION_ATTRS[name]
    missing = sorted(required - attrs.keys())
    unexpected = sorted(attrs.keys() - allowed)
    if missing:
        return None, "missing attributes: " + ", ".join(missing)
    if unexpected:
        return None, "unexpected attributes: " + ", ".join(unexpected)
    if any(not attrs[key].strip() for key in required):
        return None, "required attributes must be non-empty"
    return attrs, ""


def parse_sql_action(content: str) -> SqlActionParse:
    """Parse a single strict SQL action from assistant text.

    The parser never guesses malformed SQL boundaries. Any exact column-zero action
    delimiter inside the body, duplicate action, or matching fence collision produces
    a non-`ok` result so the caller can execute nothing and request a repaired turn.

    Args:
        content: Complete assistant text exactly as returned by the provider.

    Returns:
        SqlActionParse: Parsed action and natural-language remainder, or a stable
        non-executable status.
    """
    openings = list(_OPEN_RE.finditer(content))
    opening_spans = {match.span() for match in openings}
    exact_tag_spans = {
        match.span()
        for match in _TAG_LINE_RE.finditer(content)
    }
    malformed_openings = [
        match
        for match in _MALFORMED_OPEN_LINE_RE.finditer(content)
        if match.span() not in opening_spans
    ]
    if malformed_openings:
        status = (
            "collision"
            if any(match.group("rest").count('"') >= 3 for match in malformed_openings)
            else "incomplete"
        )
        detail = (
            "literal double quote is forbidden inside action attributes"
            if status == "collision"
            else "malformed action opening"
        )
        return SqlActionParse(status, content, detail=detail)
    malformed_tags = [
        match
        for match in _ACTION_LIKE_TAG_LINE_RE.finditer(content)
        if match.span() not in exact_tag_spans
    ]
    if malformed_tags:
        return SqlActionParse(
            "incomplete",
            content,
            detail="malformed or unmatched action tag",
        )
    if not openings:
        if _BARE_SQL_FENCE_RE.search(content):
            return SqlActionParse("bare_fence", content, detail="SQL fence has no action tag")
        return SqlActionParse("none", content)
    if len(openings) > 1:
        return SqlActionParse("multiple", content, detail="multiple SQL action openings")

    opening = openings[0]
    name = opening.group("name")
    closing_re = re.compile(rf"^</{re.escape(name)}>\r?$", re.MULTILINE)
    closings = [
        match for match in closing_re.finditer(content)
        if match.start() >= opening.end()
    ]
    if not closings:
        natural = (content[:opening.start()] + content[opening.end():]).strip()
        return SqlActionParse("incomplete", natural, detail=f"missing </{name}>")
    if len(closings) > 1:
        natural = (content[:opening.start()] + content[closings[-1].end():]).strip()
        return SqlActionParse("collision", natural, detail=f"duplicate </{name}> line")

    closing = closings[0]
    structural_tags = list(_TAG_LINE_RE.finditer(content))
    if len(structural_tags) != 2:
        natural = (content[:opening.start()] + content[closing.end():]).strip()
        return SqlActionParse(
            "collision",
            natural,
            detail="action-tag line collides with SQL body or another action",
        )

    attrs, attr_error = _parse_attrs(name, opening.group("attrs"))
    if attrs is None:
        natural = (content[:opening.start()] + content[closing.end():]).strip()
        return SqlActionParse("incomplete", natural, detail=attr_error)

    inner = content[opening.end():closing.start()]
    lines = inner.splitlines(keepends=True)
    nonempty = [
        index for index, line in enumerate(lines)
        if line.rstrip("\r\n").strip()
    ]
    if len(nonempty) < 2:
        natural = (content[:opening.start()] + content[closing.end():]).strip()
        return SqlActionParse("incomplete", natural, detail="missing SQL fence or body")

    first, last = nonempty[0], nonempty[-1]
    opening_fence = _OPEN_FENCE_RE.fullmatch(lines[first].rstrip("\r\n"))
    if opening_fence is None:
        natural = (content[:opening.start()] + content[closing.end():]).strip()
        return SqlActionParse("incomplete", natural, detail="opening fence must end with exact `sql`")
    fence = opening_fence.group("fence")
    if lines[last].rstrip("\r\n") != fence:
        natural = (content[:opening.start()] + content[closing.end():]).strip()
        return SqlActionParse("incomplete", natural, detail="closing fence does not match opening fence")

    body_lines = lines[first + 1:last]
    if any(line.rstrip("\r\n") == fence for line in body_lines):
        natural = (content[:opening.start()] + content[closing.end():]).strip()
        return SqlActionParse("collision", natural, detail="matching fence line occurs inside SQL body")
    sql = _without_structural_newline("".join(body_lines))
    if not sql.strip():
        natural = (content[:opening.start()] + content[closing.end():]).strip()
        return SqlActionParse("incomplete", natural, detail="SQL body is empty")

    inputs = dict(attrs)
    if name == "audit_measure_grain":
        inputs = {"source_sql": sql, **inputs}
    else:
        inputs = {"sql": sql, **inputs}
    natural = (content[:opening.start()] + content[closing.end():]).strip()
    return SqlActionParse("ok", natural, SqlAction(name, sql, inputs))
