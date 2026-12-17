"""Model drafts for a user's own knowledge: rules, schema descriptions, skills, and corrections.

These helpers never write anything. The rule draft goes back to the user, who edits and saves it;
skills are text the web layer stores and exports and never enter answering.
"""

from __future__ import annotations

from ..hb.aux_model_pages import complete_value, retain_inline, stream_with_result_pages

import asyncio
import json
import logging
import math
import re
from datetime import datetime
from typing import Any

from rubiksql_hb.identifiers import RelationIdentifier

from ..errors import NotFound, Unprocessable, ValidationError
from ..hb.chat_wire import ChatRequestError
from ..hb.projected_rows import source_rows
from ..concurrency.pools import run_in_pool
from ..knowledge.user_rules import base_title, owner_key as clean_owner_key, summary_name
from ..llm.waits import aux_total_s, request_deadline
from ..llm.validation_feedback import format_issues, format_validation_error
from ..utils.jsonish import strip_fence

log = logging.getLogger(__name__)

#: Questions one grouping request sees; a longer history is first split by similarity.
GROUP_CHUNK = 200
#: A question type needs this many answered questions to become a skill.
MIN_GROUP = 3
MAX_SKILLS = 30
SKILL_CONCURRENCY = 4

RULE_SYSTEM = "你帮业务人员把问答中得到的经验整理成一条规则。以后他再问同类问题时，问数助手会参考这条规则。"
RULE_PROMPT = """下面是一整段问答记录（较早的在前）。最后标了【这一条】的回答，是用户追问之后认可的结论。
{transcript}
{note}
要求：
1. rule：写成以后同类问题都适用的做法——在什么情况下、用哪张表或哪个字段、加什么条件或怎么计算。一到三句话，不写这一次的具体数值和日期。
2. 用户在对话里纠正过的地方，不论是第几轮说的，都以纠正后的做法为准；用户没有提出异议的，就总结得出结论用到的关键口径（表、过滤条件、计算方式）。
3. 对话里问了几件不同的事时，只总结【这一条】回答所答的那件事，其他事的口径不要混进来；用户补充说明里指定了别的事，就按补充说明来。
4. 保留用户的说法，也保留数据库里的表名和字段名，方便以后对上。
5. keywords：以后提问里可能出现、出现就该用这条规则的业务词，0 到 4 个，每个 2 到 10 个字；太常见的词（如“多少”“统计”“数据”）不要。
6. name：2 到 6 个小写英文单词，用下划线连接，概括这条规则。
只输出一个 JSON 对象：{{"name": "...", "rule": "...", "keywords": ["..."]}}"""

DESCRIPTION_SYSTEM = "你帮业务人员按修改要求起草数据库表或字段的业务说明，草稿由用户审阅后保存。"
DESCRIPTION_PROMPT = """目标：{target}
当前说明资料：
{current}
用户修改要求：
{instruction}
要求：
1. 输出供用户保存的个人说明，用来补充或更正公共说明。提问时会同时提供公共说明和个人说明，冲突时个人说明优先，因此不必复制公共说明全文。
2. 当前个人说明里用户没有要求修改的内容应保留；与本次修改要求冲突时以修改要求为准。已有个人说明即使包含公共说明原文，也不要擅自删改。
3. 保留原有表名和字段名，不要改名。
4. 用简洁的句子写清个人补充或更正的业务含义、用途或口径，不要只输出修改意见。
5. 只使用当前说明和用户修改要求提供的信息，不要编造取值、单位、关联关系或其他业务事实。
只输出一个 JSON 对象：{{"description": "..."}}"""

GROUP_SYSTEM = "你帮业务人员整理他问过的数据问题，找出反复出现的同类问题。"
GROUP_PROMPT = """下面是一位用户问过的问题，每行一个编号。把解法相同的问题分到一组：解法相同指分析方式、用到的表和口径一样，只是时间、地区、产品之类的条件不同。字面不同但解法一样的放一组；解法不同的分开。
只输出一个 JSON 数组，每个元素是 {{"name": "这类问题的简短中文名", "members": [编号, ...]}}；只有一个问题的组不用列出。

{questions}"""

SKILL_SYSTEM = "你把一类数据问题的解法总结成一份可以照着做的说明（skill）。"
SKILL_PROMPT = """下面是同一类的 {count} 个问题，以及问数助手回答每个问题时最终执行的 SQL。把这类问题的解法总结成一份 skill，给以后遇到同类问题的人照着做。
只写这些问题和 SQL 里真实出现的表、字段和口径，不要编造。
读的人看不到下面的编号，不要写「问题 1」「问题 3 用……」这类指代，直接写清楚是哪种情况。
只输出一个 JSON 对象：
{{"title": "简短中文标题", "question_type": "一句话：适用于什么样的问题", "tables": ["表名.字段名：在这类问题里的作用"], "steps": ["每一步做什么，按顺序列出"], "caveats": ["口径或容易出错的地方"], "sql_example": "一条有代表性的 SQL，可变的条件可以写成注释说明"}}

{items}"""

LEARN_SYSTEM = "你帮业务人员从他和问数助手的对话里找出他明确纠正过、以后都要照做的口径。"
LEARN_PROMPT = """下面是一整段对话（较早的在前），只找用户明确纠正过的内容。
会话标题：{title}
{transcript}

已经记下的（不要重复）：
{existing}

用户撤销过的内容，不要再提：
{rejections}

当前数据源的表和字段（table 必须使用这里的稳定 relation id，column 使用这里的字段名）：
{schema}

要求：
1. 只在这种情况下产出：用户明确指出助手理解错了（口径、取值含义、表或字段的含义、该用哪个字段/哪张表），并给出了正确说法；后面的回答按纠正后的说法做了。
2. 用户回答助手的反问时定下的口径也算明确的口径：对话里助手先说「反问：……」，用户随后选了选项（「选「……」」）或写了回答。按用户选定或写明的内容产出，以后同类问题照做；用户说明只是这一次的不算。evidence 摘录用户回答的那句。
3. 不算纠正：普通追问、换时间/地区/条件、问新的问题、要求换展示方式或图表、让助手解释、用户只是同意或感谢。拿不准就不要产出。
4. 一条纠正只产出一条：是在说某张表或某个字段「是什么意思」→ type description（写出这个表/字段完整的新说明，不要在开头重复表名字段名）；是在说「这类问题该怎么算」→ type rule（rule 写成以后可以照做的一条规则，带上具体的表名、字段名和取值；name 为 2–6 个小写英文单词下划线连接；keywords 最多 4 个）。
5. 已经记下的不要重复；和已有内容意思相同的不要产出。用户撤销过的内容及其同义说法不要再次产出；description 只针对记录里的同一张表或同一个字段。
6. evidence 逐字摘录用户纠正的那句话。
7. 没有就输出 {{"items": []}}。只输出一个 JSON 对象。

有纠正时的格式：{{"items": [{{"type": "rule", "name": "bad_debt_status_only", "rule": "以后可以照做的规则", "keywords": ["业务词"], "evidence": "用户原话"}}, {{"type": "description", "kind": "table 或 column", "table": "稳定 relation id", "column": "字段名，table 时为 null", "desc": "完整的新说明", "evidence": "用户原话"}}]}}"""


LEARN_DEDUPE_PROMPT = """下面是从同一个用户的几段对话里学到的规则，按对话从新到旧编号。
{rules}
找出和排在它前面的某一条意思相同或基本相同的规则（只是说法不同、或只多了无关细节也算相同），返回它们的编号。
只输出一个 JSON 对象：{{"duplicates": [编号, ...]}}；没有就输出 {{"duplicates": []}}。"""


def _json(text: str, kind: type, reasons: list[str] | None = None) -> Any:
    body = strip_fence((text or "").strip())
    match = re.search(r"\{[\s\S]*\}" if kind is dict else r"\[[\s\S]*\]", body)
    try:
        value = json.loads(match.group(0) if match else body)
    except json.JSONDecodeError as exc:
        if reasons is not None:
            reasons.append(format_validation_error(exc))
        return None
    if not isinstance(value, kind):
        if reasons is not None:
            reasons.append(format_issues([{"loc": (), "type": "dict_type" if kind is dict else "list_type",
                                          "input": value}]))
        return None
    return value if match else None


async def _ask(client: Any, system: str, prompt: str, *, correction: tuple[str, str] | None = None) -> str:
    messages = [{"role": "user", "content": prompt}]
    if correction is not None:
        previous, reason = correction
        messages += [{"role": "assistant", "content": previous},
                     {"role": "user", "content": f"上一条回答未通过校验：{reason}\n请根据具体原因修正，并完整返回原要求的 JSON。"}]
    # Each physical attempt has its own auxiliary budget. Naming's short timer
    # must never wrap the whole draft, including validation corrections.
    for attempt in range(2):
        text = ""
        total = aux_total_s()
        try:
            with request_deadline(total):
                async with asyncio.timeout(total):
                    async for chunk in stream_with_result_pages(client, messages, tools=None, system=system):
                        text += chunk.text
            return text
        except TimeoutError:
            if attempt:
                raise
            log.info("知识辅助请求超时，自动重试一次")
    raise AssertionError("unreachable")


def _chat(models: Any, chat_model_id: str | None) -> tuple[Any, Any]:
    model = models.get_chat(chat_model_id) if chat_model_id else models.default_chat()
    if model is None:
        raise Unprocessable("尚未配置对话模型，请先在「模型」里添加", code="chat_model_missing")
    return model, models.chat_client(model.id)


# ---------- one rule from a conversation ----------

def _transcript(turns: list[dict[str, Any]], focus: int) -> str:
    """The whole conversation up to the chosen answer, nothing cut: a correction made
    many rounds earlier still decides the rule. ``draft_rule`` explicitly switches
    to nearby whole turns only after a provider context-limit response."""
    if not turns:
        raise ValidationError("没有可整理的对话")
    if not 0 <= focus < len(turns) or turns[focus].get("role") != "assistant":
        raise ValidationError("focus 必须指向一条回答")
    lines = []
    for index in range(focus + 1):
        turn = turns[index]
        text = str(turn.get("text") or "").strip()
        if turn.get("role") == "user":
            lines.append(f"用户：{text}")
        else:
            mark = "【这一条】" if index == focus else ""
            lines.append(f"助手{mark}：{text}")
            if turn.get("sql"):
                lines.append(f"（这次执行的 SQL：{str(turn['sql']).strip()}）")
    return "\n".join(lines)


def parse_rule_draft(text: str, *, reasons: list[str] | None = None) -> dict[str, Any] | None:
    value = _json(text, dict, reasons)
    if value is None:
        return None
    rule = re.sub(r"\s+\n", "\n", str(value.get("rule") or "")).strip()
    if not rule:
        if reasons is not None:
            reasons.append(format_issues([{"loc": ("rule",), "type": "missing" if "rule" not in value else "value_error",
                                          "msg": "规则内容不能为空", **({"input": value["rule"]} if "rule" in value else {})}]))
        return None
    keywords = []
    for item in value.get("keywords") or []:
        word = str(item or "").strip()
        if 1 < len(word) <= 20 and word not in keywords:
            keywords.append(word)
    return {"name": base_title(value.get("name")), "desc": rule, "triggers": keywords[:4]}


#: Words model services use when the input is over their context window (OpenAI, DeepSeek,
#: vLLM, Qwen/DashScope, Ark and the like); only checked on a 400 / 413 answer.
_TOO_LONG = ("context length", "context_length", "context window", "maximum context", "too long", "too many tokens",
             "input length", "exceed", "上下文", "超出", "过长", "超过最大")


def _too_long(exc: ChatRequestError) -> bool:
    text = str(exc).casefold()
    return getattr(exc, "status_code", None) in (400, 413) and any(marker in text for marker in _TOO_LONG)


async def draft_rule(models: Any, *, turns: list[dict[str, Any]], focus: int, note: str = "", chat_model_id: str | None = None) -> dict[str, Any]:
    from ..concurrency.pools import save_in_pool
    model, client = await save_in_pool(_chat, models, chat_model_id)
    transcript = _transcript(turns, focus)
    prompt = retain_inline(RULE_PROMPT.format(transcript=transcript,
                                note=f"用户补充说明（与上面的要求冲突时，以这条为准）：{note.strip()[:500]}\n" if note and note.strip() else ""),
                           RULE_PROMPT.format(transcript=transcript,
                                note=f"用户补充说明（与上面的要求冲突时，以这条为准）：{note.strip()}\n" if note and note.strip() else ""))
    correction = None
    reason = ""
    focal = False
    try:
        for _ in range(3):
            try:
                text = await _ask(client, RULE_SYSTEM, prompt, **({"correction": correction} if correction else {}))
            except ChatRequestError as exc:
                if not _too_long(exc):
                    raise
                if focal:
                    raise Unprocessable("焦点附近的对话仍超过模型容量，请在补充说明里写明要保留的口径", code="draft_too_long") from exc
                # Preserve whole turns around the chosen answer, never cut an
                # answer/SQL in half. Earlier turns are explicitly excluded.
                start = max(0, focus - 5)
                recent = turns[start:focus + 1]
                prompt = RULE_PROMPT.format(transcript=_transcript(recent, len(recent) - 1),
                    note="已因模型容量限制移出部分历史，只提供所选回答附近最多三轮。不得假定较早历史的口径；依据不足请在规则中说明。\n"
                         + (f"用户补充说明：{note.strip()}\n" if note.strip() else ""))
                correction = None
                focal = True
                continue
            reasons: list[str] = []
            draft = parse_rule_draft(text, reasons=reasons)
            if draft is not None:
                draft["name"] = draft["name"] or summary_name(draft["desc"])
                return {**draft, "model": model.model}
            reason = "\n".join(reasons)
            correction = (text, reason)
    except TimeoutError as exc:
        raise Unprocessable("规则起草自动重试后仍超时，已有草稿保留，请补充口径后重新起草", code="draft_timeout") from exc
    raise Unprocessable("模型按具体原因修正后仍未给出规则草稿，请补充要保留的口径后重新起草", code="draft_empty", detail={"reason": reason, "candidate": correction[0] if correction else ""})


def parse_description_draft(text: str, *, reasons: list[str] | None = None) -> dict[str, str] | None:
    value = _json(text, dict, reasons)
    if value is None:
        return None
    if not isinstance(value.get("description"), str) or not value["description"].strip():
        if reasons is not None:
            kind = "missing" if "description" not in value else "string_type" if not isinstance(value["description"], str) else "value_error"
            reasons.append(format_issues([{"loc": ("description",), "type": kind, "msg": "说明内容不能为空",
                                          **({"input": value["description"]} if "description" in value else {})}]))
        return None
    description = value["description"].strip()
    return {"description": description} if description else None


async def draft_description(models: Any, *, kind: str, table: str, instruction: str,
                            column: str | None = None, current: str = "",
                            chat_model_id: str | None = None) -> dict[str, str]:
    """Return a personal-description draft without saving it or cutting its input."""
    if kind not in ("table", "column"):
        raise ValidationError("kind 必须是 table 或 column")
    table = table.strip()
    column = (column or "").strip()
    instruction = instruction.strip()
    if not table:
        raise ValidationError("table 不能为空")
    if kind == "column" and not column:
        raise ValidationError("字段说明必须指定 column")
    if not instruction:
        raise ValidationError("请填写修改要求")
    from ..concurrency.pools import save_in_pool
    _, client = await save_in_pool(_chat, models, chat_model_id)
    target = f"表 {table}" if kind == "table" else f"字段 {table}.{column}"
    prompt = DESCRIPTION_PROMPT.format(target=target, current=current, instruction=instruction)
    correction = None
    reason = ""
    for _ in range(3):
        try:
            text = await _ask(client, DESCRIPTION_SYSTEM, prompt, **({"correction": correction} if correction else {}))
        except ChatRequestError as exc:
            if _too_long(exc):
                raise Unprocessable("说明和修改要求太长，模型一次读不完，请缩短后重试", code="draft_too_long") from exc
            raise
        reasons: list[str] = []
        draft = parse_description_draft(text, reasons=reasons)
        if draft is not None:
            return {"desc": draft["description"]}
        reason = "\n".join(reasons)
        correction = (text, reason)
    raise Unprocessable("模型没有给出可用的说明草稿，请再试一次或直接手写", code="draft_empty", detail={"reason": reason})


# ---------- explicit corrections, returned only; never saved ----------

def _full_transcript(turns: list[dict[str, Any]]) -> str:
    """Every turn and final SQL, without a selected-answer marker or truncation."""
    lines = []
    for turn in turns:
        speaker = "用户" if turn.get("role") == "user" else "助手"
        lines.append(f"{speaker}：{str(turn.get('text') or '').strip()}")
        if turn.get("sql"):
            lines.append(f"（这次执行的 SQL：{str(turn['sql']).strip()}）")
    return "\n".join(lines)


def _normal_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _correction_item(value: Any, turns: list[dict[str, Any]], rules: list[dict[str, Any]],
                     descriptions: list[dict[str, Any]], tables: list[dict[str, Any]],
                     columns: list[dict[str, Any]], description_lookup=None, *, case_sensitive_names=False, case_sensitive_columns=False,
                     reasons: list[str] | None = None) -> dict[str, Any] | None:
    def reject(reason):
        if reasons is not None:
            reasons.append(reason)
        return None
    if not isinstance(value, dict):
        return reject("条目必须是 JSON 对象")
    evidence = value.get("evidence")
    if not isinstance(evidence, str) or not _normal_text(evidence):
        return reject("evidence 必须填写用户原话，不能为空")
    if not any(_normal_text(evidence) in _normal_text(str(turn.get("text") or ""))
               for turn in turns if turn.get("role") == "user"):
        return reject("evidence 没有逐字出现在用户消息中，请引用实际用户原话")
    common = {"type": value.get("type"), "evidence": evidence.strip()}
    if value.get("type") == "rule":
        desc = value.get("desc", value.get("rule"))
        keywords = value.get("triggers", value.get("keywords", []))
        if not isinstance(desc, str) or not isinstance(keywords, list):
            return reject("rule/desc 必须是字符串，keywords/triggers 必须是数组")
        draft = parse_rule_draft(json.dumps({"name": value.get("name"), "rule": desc, "keywords": keywords}))
        if draft is None or not draft["name"]:
            return reject("rule 不能为空，name 必须给出有效英文短名")
        if any(_normal_text(draft["desc"]) == _normal_text(row.get("desc") or "") for row in rules):
            return None
        return {**common, **draft}
    if value.get("type") != "description" or value.get("kind") not in ("table", "column"):
        return reject("type 必须是 rule 或 description；description.kind 必须是 table 或 column")
    picked, desc = value.get("table"), value.get("desc")
    if not isinstance(picked, str) or not isinstance(desc, str) or not desc.strip():
        return reject("table 和 desc 必须是非空字符串")
    picked = picked.strip()
    matches = [row for row in tables if row["name"] == picked]
    if not matches and not case_sensitive_names:
        matches = [row for row in tables if RelationIdentifier.from_stable_id(row["name"]).relation.casefold() == picked.casefold()]
    if not matches:
        matches = [row for row in tables if RelationIdentifier.from_stable_id(row["name"]).relation == picked]
    if len(matches) != 1:
        return reject(f"table={picked!r} 无法唯一定位到当前数据源的表，请使用 schema 中的稳定 relation id")
    table = matches[0]["name"]
    kind, column, target = value["kind"], None, matches[0]
    if kind == "column":
        picked_column = value.get("column")
        if not isinstance(picked_column, str) or not picked_column.strip():
            return reject("字段说明必须填写 column")
        picked_column = picked_column.strip()
        candidates = [row for row in columns if row["table_name"] == table]
        matches = [row for row in candidates if row["name"] == picked_column]
        if not matches and not case_sensitive_columns:
            matches = [row for row in candidates if row["name"].casefold() == picked_column.casefold()]
        if len(matches) != 1:
            return reject(f"column={picked_column!r} 无法唯一定位到 table={table!r} 的字段")
        target, column = matches[0], matches[0]["name"]
    override = next((row for row in descriptions if row["kind"] == kind and row["table"] == table and row.get("column") == column), None)
    current = (override.get("desc") if override is not None else
               description_lookup(kind, table, column) if description_lookup is not None else target.get("desc")) or ""
    desc = desc.strip()
    if _normal_text(desc) == _normal_text(current):
        return None
    return {**common, "kind": kind, "table": table, "column": column, "desc": desc, "current": current}


async def learn_corrections(models: Any, user_rules: Any, owner_key: str, conversations: list[dict[str, Any]],
                            chat_model_id: str | None = None, *, rejections: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Read each eligible conversation once (one JSON retry); return proposals without writes."""
    from ..concurrency.pools import finish_pool_task, save_in_pool, submit_in_pool
    owner = clean_owner_key(owner_key)
    if not owner:
        raise ValidationError("owner_key 必须是 16 位小写十六进制")
    if len(conversations) > 50:
        raise ValidationError("一次最多学习 50 段对话")
    gate = asyncio.Semaphore(4)

    def context(source_id: str) -> tuple[list, list, list, list, Any, Any, Any] | None:
        try:
            source = user_rules.catalog.get_source(source_id)
            if not source.get("active_version"):
                raise Unprocessable("知识库尚未就绪", code="source_not_ready")
        except (NotFound, Unprocessable):
            return None
        cache = getattr(user_rules, "workspaces", None)
        lease = None
        if callable(getattr(cache, "open", None)) and callable(getattr(cache, "release", None)):
            version = source["active_version"]
            ws, meta = cache.open(source_id, version, expected_dimension=None, lease=True)
            lease = (cache, source_id, version)
        try:
            names = getattr(ws, "schema_names", None)
            if callable(names):
                tables, columns = names(source_id)
            else:
                tables = source_rows(ws, ws.entities.Table, source_id, ["name"])
                columns = source_rows(ws, ws.entities.Column, source_id, ["table_name", "name"])
            return (user_rules.list(owner, [source_id]), user_rules.list_descriptions(owner, [source_id]),
                    tables, columns, meta, ws, lease)
        except BaseException:
            if lease is not None:
                lease[0].release(*lease[1:])
            raise

    async def release(lease):
        if lease is not None:
            await save_in_pool(lease[0].release, *lease[1:])

    async def load_context(source_id):
        pending = submit_in_pool("learning", context, source_id)
        try:
            return await finish_pool_task(pending)
        except asyncio.CancelledError:
            # A running thread cannot be cancelled. Collect its lease before
            # propagating cancellation, so it cannot become an orphaned reader.
            data = pending.result()
            if data is not None:
                await release(data[-1])
            raise

    async def correction(*args, **kwargs):
        pending = submit_in_pool("learning", _correction_item, *args, **kwargs)
        try:
            return await finish_pool_task(pending)
        except asyncio.CancelledError:
            # Keep the workspace alive until the lazy read actually finishes.
            try:
                pending.result()
            finally:
                raise

    async def one(conversation: dict[str, Any]) -> dict[str, Any]:
        turns = conversation["turns"]
        if sum(turn.get("role") == "user" for turn in turns) < 2:
            return {"items": [], "failed": []}
        async with gate:
            source_id = conversation["source_id"]
            data = await load_context(source_id)
            if data is None:
                return {"items": [], "failed": []}
            rules, descriptions, tables, columns, meta, ws, lease = data

            try:
                def description_lookup(kind, table, column):
                    entity = ws.entities.Table if kind == "table" else ws.entities.Column
                    equal = {"name": table} if kind == "table" else {"table_name": table, "name": column}
                    rows = source_rows(ws, entity, source_id, [*equal, "desc"], equal=equal)
                    return next((row.get("desc") for row in rows
                                 if all(row.get(key) == value for key, value in equal.items())), "")
                existing = {"rules": [row.get("desc") or "" for row in rules], "descriptions": descriptions}
                transcript = _full_transcript(turns)
                mentioned = "\n".join(str(turn.get(field) or "") for turn in turns for field in ("text", "sql")).casefold()
                schema = [{"table": row["name"], "columns": [col["name"] for col in columns if col["table_name"] == row["name"]]}
                          for row in tables if row["name"].casefold() in mentioned
                          or RelationIdentifier.from_stable_id(row["name"]).relation.casefold() in mentioned]
                prompt = LEARN_PROMPT.format(title=conversation.get("title") or "", transcript=transcript,
                                           existing=json.dumps(existing, ensure_ascii=False), schema=json.dumps(schema, ensure_ascii=False),
                                           rejections=json.dumps([item for item in rejections or [] if item["source_id"] == source_id],
                                                                 ensure_ascii=False))
                _, client = await save_in_pool(_chat, models, chat_model_id)
                error = "模型没有给出可用的结果"
                accepted = {}
                correction_feedback = None
                pending = {}

                def target_key(raw):
                    if not isinstance(raw, dict):
                        return None
                    if raw.get("type") == "description":
                        return ("description", raw.get("kind"), raw.get("table"), raw.get("column"))
                    if raw.get("type") == "rule":
                        return ("rule", base_title(raw.get("name")) or raw.get("desc", raw.get("rule")))
                    return None

                def revision_key(raw):
                    if isinstance(raw, dict) and isinstance(raw.get("revision_of"), str) and raw["revision_of"] in pending:
                        return raw["revision_of"]
                    key = target_key(raw)
                    matches = [identity for identity, entry in pending.items() if key is not None and target_key(entry["candidate"]) == key]
                    return matches[0] if len(matches) == 1 else None

                try:
                    for attempt in range(2):
                        reasons = []
                        text = await _ask(client, LEARN_SYSTEM, prompt, **({"correction": correction_feedback} if correction_feedback else {}))
                        value = _json(text, dict, reasons)
                        if value is not None:
                            proposals = value.get("items")
                            if not isinstance(proposals, list):
                                reasons.append("items 必须是数组；没有纠正时返回 {\"items\": []}")
                            for number, raw in enumerate(proposals if isinstance(proposals, list) else [], 1):
                                from ..sources.kinds import names_case_sensitive, get
                                source_kind = getattr(meta, "source_kind", None)
                                exact = (names_case_sensitive(source_kind, meta)
                                         if source_kind and get(source_kind).sql.identifier_case == "mysql-server" else False)
                                # Retain the legacy call contract for sources
                                # that use the existing insensitive defaults.
                                policy = {"case_sensitive_names": True} if exact else {}
                                item_reasons = []
                                item = await correction(raw, turns, rules, descriptions, tables, columns, description_lookup,
                                                        reasons=item_reasons, **policy)
                                if item is not None:
                                    identity = json.dumps(item, ensure_ascii=False, sort_keys=True)
                                    accepted[identity] = {"conversation_id": conversation["id"], "source_id": source_id, **item}
                                revision = revision_key(raw) if attempt else None
                                if not item_reasons:
                                    # A valid revision (including a known duplicate)
                                    # resolves only its explicitly/uniquely matched
                                    # original; unrelated originals remain visible.
                                    if revision:
                                        pending.pop(revision)
                                elif revision:
                                    pending[revision].setdefault("revisions", []).append({"candidate": raw, "reason": "; ".join(item_reasons)})
                                else:
                                    candidate_id = f"{'retry_' if attempt else ''}item_{number}"
                                    pending[candidate_id] = {"candidate_id": candidate_id, "candidate": raw, "reason": "; ".join(item_reasons)}
                            if not reasons and not pending:
                                return {"items": list(accepted.values()), "failed": []}
                        error = "\n".join(reasons + [json.dumps(item, ensure_ascii=False) for item in pending.values()])
                        if pending:
                            error += "\n以上原始候选仍待确认。"
                        correction_feedback = (text, error + "\n请保留全部有效条目并修正以上条目，不要删除候选来掩盖问题。每条修订填写 revision_of，值为对应 candidate_id（如 item_1）；只确认该候选的修订关系，未修订的候选继续保留。")
                except (ChatRequestError, TimeoutError) as exc:
                    error = ("对话太长，模型一次读不完" if _too_long(exc) else "模型请求失败，请稍后重试") + (f"\n待确认候选：{error}" if correction_feedback else "")
                return {"items": list(accepted.values()), "failed": [{"conversation_id": conversation["id"], "error": ("待确认，原始候选及原因：" if correction_feedback else "") + error}]}
            finally:
                await release(lease)

    results = await asyncio.gather(*(one(conversation) for conversation in conversations))
    items = []
    descriptions_seen = set()
    rules_by_source: dict[str, list[int]] = {}
    # gather preserves input order even when newer conversations finish later.
    for result in results:
        for item in result["items"]:
            if item["type"] == "description":
                target = (item["source_id"], item["kind"], item["table"], item["column"])
                if target in descriptions_seen:
                    continue
                descriptions_seen.add(target)
            else:
                rules_by_source.setdefault(item["source_id"], []).append(len(items))
            items.append(item)

    duplicates = set()
    for indices in rules_by_source.values():
        if len(indices) < 2:
            continue
        try:
            _, client = await save_in_pool(_chat, models, chat_model_id)
            prompt = LEARN_DEDUPE_PROMPT.format(rules="\n".join(
                f"{number}. {items[index]['desc']}" for number, index in enumerate(indices, 1)))
            value = _json(await _ask(client, LEARN_SYSTEM, prompt), dict)
            numbers = value.get("duplicates") if value is not None else None
            if isinstance(numbers, list):
                duplicates.update(indices[number - 1] for number in numbers
                                  if type(number) is int and 1 < number <= len(indices))
        except Exception:
            # Dedupe is best effort; an unavailable model must not lose learned rules.
            continue
    return {"items": [item for index, item in enumerate(items) if index not in duplicates],
            "failed": [item for result in results for item in result["failed"]]}


# ---------- skills from a question history ----------

def _clean_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Only answered questions with their final SQL can teach a solution."""
    out = []
    for item in items:
        question = re.sub(r"\s+", " ", str(item.get("question") or "")).strip()
        sql = str(item.get("sql") or "").strip()
        if question and sql and item.get("ok", True):
            out.append({"question": retain_inline(question[:500], question), "sql": retain_inline(sql[:4000], sql), "source": str(item.get("source") or ""),
                        "source_id": str(item.get("source_id") or "")})
    return out


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def similar_chunks(vectors: list[list[float]], size: int) -> list[list[int]]:
    """Split a long history into chunks of similar questions, each at most ``size``.

    Greedy: the first unassigned question takes its most similar unassigned peers. The
    grouping model then only has to separate questions that are already close.
    """
    left = list(range(len(vectors)))
    chunks = []
    while left:
        seed = left[0]
        ranked = sorted(left, key=lambda i: -_cosine(vectors[seed], vectors[i]))
        chunk = sorted(ranked[:size])
        chunks.append(chunk)
        taken = set(chunk)
        left = [i for i in left if i not in taken]
    return chunks


def parse_groups(text: str, count: int, *, reasons: list[str] | None = None) -> list[dict[str, Any]]:
    value = _json(text, list, reasons) or []
    groups, used = [], set()
    issues = []
    for group_index, item in enumerate(value):
        if not isinstance(item, dict):
            issues.append({"loc": (group_index,), "type": "dict_type", "input": item})
            continue
        members = []
        for member_index, raw in enumerate(item.get("members") or []):
            loc = (group_index, "members", member_index)
            try:
                index = int(raw) - 1
            except (TypeError, ValueError):
                issues.append({"loc": loc, "type": "int_parsing", "input": raw})
                continue
            if 0 <= index < count and index not in used and index not in members:
                members.append(index)
            elif not 0 <= index < count:
                issues.append({"loc": loc, "type": "value_error", "msg": f"问题编号必须在 1 到 {count} 之间", "input": raw})
            else:
                issues.append({"loc": loc, "type": "value_error", "msg": "问题编号重复，已保留首次有效分组中的成员", "input": raw})
        if len(members) >= MIN_GROUP:
            used.update(members)
            groups.append({"name": str(item.get("name") or "").strip()[:60], "members": members})
        else:
            issues.append({"loc": (group_index, "members"), "type": "value_error",
                           "msg": f"有效成员不足 {MIN_GROUP} 个，该组未保留", "input": item.get("members")})
    if reasons is not None and issues:
        reasons.append(format_issues(issues))
    return groups


# The list is numbered already; "1. 第一步：……" would say it twice.
_STEP_PREFIX = re.compile(r"^(第\s*[一二三四五六七八九十\d]+\s*步|步骤\s*\d+)\s*[：:，,、.]?\s*")


def render_skill(skill: dict[str, Any], questions: list[str], sources: list[str], generated_at: str) -> str:
    """Fixed sections so every exported skill reads the same."""
    lines = [f"# {skill['title']}", "",
             f"- 数据源：{'、'.join(sources) or '—'}",
             f"- 依据：{len(questions)} 个提问",
             f"- 整理时间：{generated_at}", "",
             "## 适用的问题", "", skill.get("question_type") or "—", "", "例如：", ""]
    lines += [f"- {question}" for question in questions[:5]]
    for heading, key, numbered in (("用到的表和字段", "tables", False), ("解题步骤", "steps", True), ("口径与注意事项", "caveats", False)):
        values = [_STEP_PREFIX.sub("", v) if numbered else v for v in (str(v).strip() for v in skill.get(key) or [])]
        values = [v for v in values if v]
        if values:
            lines += ["", f"## {heading}", ""]
            lines += [f"{n}. {v}" if numbered else f"- {v}" for n, v in enumerate(values, 1)]
    if str(skill.get("sql_example") or "").strip():
        lines += ["", "## 示例 SQL", "", "```sql", str(skill["sql_example"]).strip(), "```"]
    return "\n".join(lines) + "\n"


def parse_skill(text: str, *, reasons: list[str] | None = None) -> dict[str, Any] | None:
    value = _json(text, dict, reasons)
    if value is None:
        return None
    if not str(value.get("title") or "").strip():
        if reasons is not None:
            reasons.append(format_issues([{"loc": ("title",), "type": "missing" if "title" not in value else "value_error",
                                          "msg": "标题不能为空", **({"input": value["title"]} if "title" in value else {})}]))
        return None
    value["title"] = str(value["title"]).strip()[:80]
    return value


async def summarize_skills(models: Any, items: list[dict[str, Any]], *, chat_model_id: str | None = None,
                           now: datetime | None = None) -> dict[str, Any]:
    from ..concurrency.pools import save_in_pool
    model, client = await save_in_pool(_chat, models, chat_model_id)
    answered = _clean_items(items)
    if len(answered) < MIN_GROUP:
        return {"skills": [], "questions": len(answered), "model": model.model}
    if len(answered) > GROUP_CHUNK:
        _, embedder = await save_in_pool(models.require_active_embedding_client)
        vectors = await run_in_pool("learning", embedder.embed_many, [item["question"] for item in answered])
        chunks = similar_chunks(vectors, GROUP_CHUNK)
    else:
        chunks = [list(range(len(answered)))]
    groups: list[list[int]] = []
    reasons: list[str] = []
    for chunk in chunks:
        numbered = "\n".join(f"{n}. {answered[i]['question']}" + (f"（{answered[i]['source']}）" if answered[i]["source"] else "")
                             for n, i in enumerate(chunk, 1))
        full_numbered = "\n".join(f"{n}. {complete_value(answered[i]['question'])}" + (f"（{answered[i]['source']}）" if answered[i]["source"] else "")
                                  for n, i in enumerate(chunk, 1))
        prompt = retain_inline(GROUP_PROMPT.format(questions=numbered), GROUP_PROMPT.format(questions=full_numbered))
        found = parse_groups(await _ask(client, GROUP_SYSTEM, prompt), len(chunk), reasons=reasons)
        groups += [[chunk[i] for i in group["members"]] for group in found]
    groups = sorted(groups, key=len, reverse=True)[:MAX_SKILLS]
    stamp = (now or datetime.now().astimezone()).strftime("%Y-%m-%d %H:%M")
    gate = asyncio.Semaphore(SKILL_CONCURRENCY)

    async def one(members: list[int]) -> dict[str, Any] | None:
        group = [answered[i] for i in members]
        listing = "\n\n".join(f"问题 {n}：{item['question']}\nSQL：{item['sql']}" for n, item in enumerate(group, 1))
        full_listing = "\n\n".join(f"问题 {n}：{complete_value(item['question'])}\nSQL：{complete_value(item['sql'])}"
                                      for n, item in enumerate(group, 1))
        async with gate:
            try:
                prompt = retain_inline(SKILL_PROMPT.format(count=len(group), items=listing),
                                       SKILL_PROMPT.format(count=len(group), items=full_listing))
                skill = parse_skill(await _ask(client, SKILL_SYSTEM, prompt), reasons=reasons)
            except Exception as exc:  # noqa: BLE001 — one failed group must not lose the others
                log.warning("skill 总结失败（%d 个问题）：%s", len(group), exc)
                return None
        if skill is None:
            return None
        questions = [item["question"] for item in group]
        sources = list(dict.fromkeys(item["source"] for item in group if item["source"]))
        source_refs, seen_sources = [], set()
        for item in group:
            identity = ("id", item["source_id"]) if item["source_id"] else ("name", item["source"])
            if identity[1] and identity not in seen_sources:
                seen_sources.add(identity)
                source_refs.append({"id": item["source_id"], "name": item["source"]})
        return {"title": skill["title"], "markdown": render_skill(skill, questions, sources, stamp),
                "questions": questions, "sources": sources, "source_refs": source_refs, "question_count": len(group)}

    skills = [skill for skill in await asyncio.gather(*(one(group) for group in groups)) if skill is not None]
    return {"skills": skills, "questions": len(answered), "model": model.model,
            **({"reason": "\n".join(reasons)} if reasons else {})}
