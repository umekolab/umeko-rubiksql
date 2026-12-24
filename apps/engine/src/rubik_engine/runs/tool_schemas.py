"""Core tool contract with product knowledge views and two product tools."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .query_scope import SQL_SCOPE_GUIDANCE

DEFAULT_TOOLS = (
    "get_rules", "get_examples", "get_db_info", "get_tab_info", "get_col_info",
    "search_columns", "search_values", "submit_final_sql", "save_sql_as_table",
    "list_temp_tables", "run_sql", "run_sql_base", "query_knowledge", "query_spec", "expand_examples",
)
_CONTRACT = json.loads((Path(__file__).parents[1] / "hb" / "main_tool_contract.json").read_text(encoding="utf-8"))
TOOLS = [{"type": "function", "function": {"name": name, "description": _CONTRACT[name]["description"], "parameters": copy.deepcopy(_CONTRACT[name]["input_schema"])}} for name in DEFAULT_TOOLS]

# Product-only projections keep the frozen 42-tool/core contract intact. These
# parameters are consumed by hb.knowledge_tools, never forwarded to core tools.
_KNOWLEDGE_GUIDANCE = {
    "search_columns": "Find relevant physical columns by meaning. Returns compact cards with stored/prepared descriptions, SQL types, documented units/formats and declared PK/FK; ranking and top_k are unchanged. Statistics are not included. Read get_tab_info(table_name) for full column docs and get_col_info(table_name,col_name,view) for statistical details. needs_detail means unique legacy/prepared content could not be fully represented; resolve it before relying on that field. Results are paged at complete records, never silent text prefixes.",
    "get_db_info": "Read the permitted database's table-and-relationship catalog: stored table purpose/prepared summaries, documented grain (unknown when absent), declared key endpoints, SQL relation names and cross-table overview. The first catalog includes complete column docs up to a configured budget, retrieved tables first. columns_complete=true means no get_tab_info is needed for those column docs; otherwise read get_tab_info(table_name). table_names narrows the catalog; outgoing key endpoints may refer to other permitted catalog tables, whose cards can be read separately. PK/FK and independent statistics do not prove business grain or join cardinality.",
    "get_tab_info": "Read a selected table's complete stored column documentation, SQL types and declared PK/FK. Column rows may be paged: has_more means more columns exist; follow next_args or narrow the relevant columns with search_columns. Column value observations are in get_col_info. Text is stored/preprocessed knowledge, not a fresh model summary.",
    "get_col_info": "Read stored column observations, not live business rows. view=summary (default) returns the selected column's prepared description, NULL/type/format/range facts, conflicts and observation identity. Omit col_name only for a paged table-wide summary. view=values requires col_name and returns stored top_values/counts, values_complete and sampling identity; a bounded list is not the live distinct domain. view=diagnostics requires col_name and returns documentation checks, unsupported metrics, separate same-name comparisons and maintenance details. view=full requires col_name and returns the complete stored profile_desc, profile_metrics and documentation. Preserve documented business meaning when measurements conflict; surface unresolved contradictions. needs_detail marks an unresolved information gap.",
}
_PAGE_PARAMETERS = {
    "offset": {"type": "integer", "minimum": 0, "default": 0, "description": "Record offset in the stable source/version result; use returned next_args."},
    "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50, "description": "Maximum records. The UTF-8 byte envelope may end a page earlier (16 KiB except the first budgeted table catalog)."},
    "field": {"type": "string", "description": "Only when field_readers returns it: JSON pointer to an oversized stored field. Returns lossless text/JSON fragments with next_args."},
    "text_offset": {"type": "integer", "minimum": 0, "default": 0, "description": "Character offset supplied by a field continuation; concatenate fragments before decoding JSON."},
}
for _tool in TOOLS:
    _function = _tool["function"]
    if _function["name"] in {"run_sql", "run_sql_base", "submit_final_sql"}:
        _function["parameters"]["properties"]["timeout_s"] = {
            "type": "number", "exclusiveMinimum": 0,
            "description": "Optional execution budget in seconds, clamped to the data source limit. On external sources, all model SQL defaults to the normal source budget, including simple reads. Local-file run_sql keeps its at-most-20-second default. Product-issued EXPLAIN and LIMIT 10 checks retain their separate 20-second budget. Does not shorten the independent exact result COUNT.",
        }
    if _function["name"] in _KNOWLEDGE_GUIDANCE:
        _function["description"] = (_KNOWLEDGE_GUIDANCE[_function["name"]] +
            " All results explicitly report completeness. Follow next_args for remaining records; record_too_large has field_readers and oversized common fields appear in deferred_fields with exact recovery arguments. Do not treat an incomplete page as an exhaustive answer.")
        _function["parameters"]["properties"].update(copy.deepcopy(_PAGE_PARAMETERS))
        if _function["name"] == "get_col_info":
            _function["parameters"]["properties"]["view"] = {"type": "string", "enum": ["summary", "values", "diagnostics", "full"], "default": "summary"}
        elif _function["name"] == "get_db_info":
            _function["parameters"]["properties"]["table_names"] = {"type": "array", "items": {"type": "string"}, "description": "Exact permitted stable table identifiers to include."}

#: 探查陌生库时的写法建议，只挂在 run_sql 的工具说明上（主提示词不加长）。
RUN_SQL_GUIDANCE = (
    "写法建议：①验证两张表能不能按某列对上时，可先从一张表 LIMIT 20 取键值，用 IN 到另一张表查是否存在，"
    "确认对得上再做完整 COUNT，不要拿整表 COUNT 去验证猜测。②几个计数合成一条（SUM(CASE WHEN …)），不要一条一条各扫一遍。"
    "③过滤条件（产品、时间范围等）在子查询里也要写上，让大表先缩小再连接。④比较类型不同的列（字符串对日期或数字）会收到提示；"
    "确实要比可写 CAST。⑤重复查询会附上次结果提示；需要重新查询时仍可执行，也可把旧查询包成子查询或 CTE 后继续读取。"
    "⑥结果截断时，用 WHERE/GROUP BY 缩小或汇总，或用 LIMIT/OFFSET 继续读取；不要只凭可见行下结论。"
    "⑦外部数据源上的模型 SQL 默认使用数据源时限（包括简单读取），可用 timeout_s 指定更短时限；本地文件探查默认最多 20 秒。"
    "读取表信息中的 n_rows、采样状态和大小提示，大表本身不禁止完整查询。"
    "大表、大小未知或重计划首次执行时会收到规模提示，可按需要先做 EXPLAIN 或小样本读取。"
)
for _tool in TOOLS:
    if _tool["function"]["name"] in {"search_columns", "get_db_info", "get_tab_info", "get_col_info", "query_knowledge", "query_spec"}:
        _tool["function"]["description"] += (
            " Table/column descriptions include labelled public and current-user personal text when available; personal takes precedence in a conflict."
        )
    if _tool["function"]["name"] == "run_sql":
        _tool["function"]["description"] += "\n" + RUN_SQL_GUIDANCE
    if _tool["function"]["name"] == "submit_final_sql":
        _tool["function"]["description"] += "\n" + SQL_SCOPE_GUIDANCE

#: main 15 个模型工具之外的产品工具（定义写在这里，不进 main 契约 JSON）。
PRODUCT_TOOLS = ("ask_user", "finish", "read_tool_result", "calculate")

CALCULATE_TOOL = {"type": "function", "function": {
    "name": "calculate",
    "description": "回答中凡由结果值计算的数字都用本工具。支持单个或多个十进制算式、四则运算、求和、差值、比例、百分比、平均值和舍入；循环小数明确标记近似。",
    "parameters": {"type": "object", "properties": {
        "expression": {"type": "string", "maxLength": 1024,
                       "description": "单个算式。支持+ - * /、括号和sum、diff、ratio、percent、average、round函数。sum/average接受多个数；diff按顺序相减；ratio/percent接受分子和分母；round接受数值及可选小数位数，按四舍六入五成双舍入。"},
        "expressions": {"type": "array", "minItems": 1, "items": {"type": "string", "maxLength": 1024},
                        "description": "多个独立算式，按输入顺序逐项返回；与expression二选一。"},
    }, "oneOf": [{"required": ["expression"]}, {"required": ["expressions"]}], "additionalProperties": False},
}}
PYTHON_TOOL = {"type": "function", "function": {
    "name": "run_python",
    "description": (
        "Analyze saved SQL results or earlier Python tables in an isolated Python process. "
        "Use input_ids from Tool result page result_id or returned Python outputs; inputs[id] is a pandas DataFrame. "
        "Every selected input contains all saved rows, never only the UI preview; input size failure is explicit. "
        "Saved source rows or cells may already be incomplete. Read input completeness and notices; every derived output "
        "inherits incomplete source status and bounds even when it contains only one aggregate row. "
        "pd, np and scipy are available. No network, credentials or database connections are available. "
        "Use show(df, name='meaningful name') to publish a result table immediately; new top-level DataFrames are also saved "
        "at completion (including a Python exception). Original input objects are exported only if explicitly shown. "
        "Only explicitly shown tables from a successful call can become the default main result. Auto-saved tables remain "
        "intermediate outputs unless you explicitly select one with finish(main_frame_id=...). Failed-call outputs remain "
        "intermediate and cannot be submitted as the answer. A Python helper does not replace an earlier submit_final_sql "
        "result unless finish explicitly names the Python frame. "
        "Each call is a fresh process: use returned result_ids as inputs for later calls. stdout, stderr, traceback and "
        "resource/termination details are recorded. Each output includes a frame_id, result_id, actual output row count "
        "and completeness record. A CSV is complete only when that record says so; output row count is not the source total. "
        "Use finish(main_frame_id=...) to select a Python output as the final result, and give chart "
        "columns from that selected table. You do not need submit_final_sql for a Python-derived final result. "
        "Use Python for computations over saved results that are difficult or error-prone in SQL; preserve SQL filters and business meaning. "
        "Derived sums, differences, day counts, rankings and comparisons are more reliable computed with code or SQL than estimated. "
        "Values you have not seen can be read from saved results or queried rather than guessed."
    ),
    "parameters": {"type": "object", "properties": {
        "code": {"type": "string", "description": "Complete Python source for this fresh process."},
        "input_ids": {"type": "array", "items": {"type": "string"}, "description": "Exposed saved result_ids (or current frame_ids) from this run, or explicitly authorized result_ids listed from earlier runs in this conversation."},
    }, "required": ["code", "input_ids"], "additionalProperties": False},
}}
PRODUCT_TOOL_DEFS = [
    CALCULATE_TOOL,
    {"type": "function", "function": {
        "name": "read_tool_result",
        "description": "Continue a saved tool result without re-running retrieval or SQL. Every model result is at most 16 KiB of UTF-8 text including status/continuation instructions. A large result begins with total items/characters and the current range; follow its exact next_args, field_readers, deferred_fields or next_record_args here. Whole items are paged; oversized fields use lossless character fragments (concatenate before decoding JSON). metadata preserves the original tool's continuation for later query pages. rendered_text_read_args reads the original full rendered text. Result IDs belong to this conversation and permitted source scope.",
        "parameters": {"type": "object", "properties": {
            "result_id": {"type": "string", "description": "The saved result_id supplied in the page."},
            "offset": {"type": "integer", "minimum": 0, "default": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
            "field": {"type": "string", "description": "Returned JSON pointer for a field/whole-item continuation."},
            "text_offset": {"type": "integer", "minimum": 0, "default": 0},
        }, "required": ["result_id"]},
    }},
    {"type": "function", "function": {
        "name": "ask_user",
        "description": "口径有歧义时向用户提问。必须先用 run_sql 查出能说明分歧的非空结果（例如对有分歧的字段 SELECT DISTINCT / GROUP BY 查出真实取值）：最近一次非空查询结果会作为证据展示给用户，没有证据的提问会被退回。还要说明这个选择为什么会改变结论。",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string"},
            "options": {"type": "array", "minItems": 2, "maxItems": 4, "items": {"type": "object", "properties": {"title": {"type": "string"}, "description": {"type": "string"}}, "required": ["title", "description"]}},
            "why_it_matters": {"type": "string"},
        }, "required": ["question", "options", "why_it_matters"]},
    }},
    {"type": "function", "function": {
        "name": "finish",
        "description": "提交给用户看的文字回答。回答里有库里的数据：在 submit_final_sql 成功之后调用；不需要查数据（问候、问你能做什么、库里没有这类数据）：直接调用。",
        "parameters": {"type": "object", "properties": {
            "answer_markdown": {"type": "string"},
            "followups": {"type": "array", "maxItems": 3, "items": {"type": "string"},
                          "description": "2-3 short questions the user could ask next about the same data, in the language of the user's question."},
            "chart": {"type": "object", "description": "How the interface should draw the final result; see the Result chart section.", "properties": {
                "kind": {"type": "string", "enum": ["kpi", "bar", "line", "pie", "table"]},
                "x": {"type": "string"},
                "y": {"type": "array", "items": {"type": "string"}},
                "requested": {"type": "boolean"},
            }, "required": ["kind"]},
            "referenced_rule_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 100,
                                    "description": "IDs of active run rules explicitly used in the answer."},
        }, "required": ["answer_markdown", "followups", "chart"]},
    }},
]
CHART_TYPES = ("kpi", "bar", "line", "pie", "table")

#: 提问人有账号时才挂到 finish 上：用户在对话里要求记住某个口径，模型把它整理成规则草稿，界面请用户确认后保存
RULE_PROPOSAL = {
    "type": "object",
    "description": ("只在用户这次明确要求记住某个做法或口径时填写（例如「记住：……」「以后都按……算」）：把要记住的内容整理成以后同类问题都适用的"
                    "一条规则，写清在什么情况下、用哪张表或哪个字段、加什么条件或怎么计算，保留库里的表名和字段名。用户没有要求记住就不要填。"
                    "界面会请用户确认后才保存，所以 answer_markdown 里不要说已经记住，说请他在下方确认保存。"),
    "properties": {
        "rule": {"type": "string"},
        "keywords": {"type": "array", "maxItems": 4, "items": {"type": "string"},
                     "description": "以后提问里出现就该用这条规则的业务词，2 到 10 个字；没有就留空"},
    },
    "required": ["rule"],
}


#: 用户在问题里要求先确认再查（「先问我再查」）时 ask_user 的说明：可以不带查询结果直接提问
ASK_FIRST_DESCRIPTION = ("向用户确认口径。用户要求先跟他确认再查数据：可以先看表和字段说明，然后直接提问，不要先执行查询；"
                         "用户答复之后再查。还要说明这个选择为什么会改变结论。")


ES_DATE_COUNT = "es_count_by_date"
_ES_DATE_COUNT_TOOL = {"type": "function", "function": {
    "name": ES_DATE_COUNT,
    "description": ("在一个有权限的 Elasticsearch 索引或别名上执行只读文档计数，每节点只并发查询一个分片。"
                    "只支持按一个日期字段过滤并精确计数，可按自然日分组。原 SQL 因集群负载无法完成时，可在统计口径一致时改用此工具。"
                    "工具没有额外过滤、去重或其他分组条件。只有这些条件均不需要时才使用。成功后调用 finish，最终表和完整 CSV 使用本次查询结果。"),
    "parameters": {"type": "object", "properties": {
        "db_id": {"type": "string"},
        "table": {"type": "string", "description": "已授权的单个确切索引或别名，可带 es. 前缀。"},
        "timestamp_field": {"type": "string", "description": "该表可见的日期字段名。"},
        "start": {"type": "string", "description": "含时区的 RFC3339 日期时间，含起点。"},
        "end": {"type": "string", "description": "含时区的 RFC3339 日期时间，不含终点。"},
        "group_by_day": {"type": "boolean"},
        "time_zone": {"type": "string", "description": "自然日时区。省略时用数据源设置，北京时间可填 +08:00。"},
        "day_column": {"type": "string", "description": "自然日列名，默认 day。"},
    }, "required": ["db_id", "table", "timestamp_field", "start", "end", "group_by_day"], "additionalProperties": False},
}}


def tools_for(*, followups: bool = True, chart: bool = True, multisource: bool = False, ask_first: bool = False, remember: bool = False,
              sources: list[Any] | None = None, python_workspace: bool = False, mode: str | None = None) -> list[dict]:
    """main 的 15 个 + 两个产品工具；宿主注入参数只作用于 main 的工具。

    追问 / 图表开关关闭时从 `finish` 的参数里去掉 `followups` / `chart`（模型不知道有这回事）。
    图表开关打开时 `chart` 是必填：用户没说要画图也要给，画不了就填 kind=table。
    ``ask_first``：用户要求先问再查，ask_user 的说明里去掉「必须先查出证据」。
    ``remember``：提问人有账号（能保存自己的规则）时，finish 多一个可选的 ``rule_proposal``。
    ``sources``：只给支持会话临时表的 SQLite 源提供 save_sql_as_table；多源时限定其 db_id。
    """
    # Document-only runs have a deliberately small contract. Keep this branch
    # here so the normal table tool schema remains byte-for-byte compatible.
    if mode == "documents":
        followups = False
        chart = False
        from ..documents.tools import _TOOLS as _DOCUMENT_TOOLS
        tools = copy.deepcopy(_DOCUMENT_TOOLS)
    else:
        tools = copy.deepcopy(TOOLS)
    if sources is not None:
        from ..sources import kinds

        es_sources = [source.id for source in sources if source.kind == "elasticsearch"]
        if es_sources:
            date_count_tool = copy.deepcopy(_ES_DATE_COUNT_TOOL)
            date_count_tool["function"]["parameters"]["properties"]["db_id"]["enum"] = es_sources
            tools.append(date_count_tool)
        # 会话临时表是类型的能力位（今天只有 SQLite 有）
        temp_source_ids = [source.id for source in sources if (kd := kinds.REGISTRY.get(source.kind)) is not None and kd.caps.temp_tables]
        if not temp_source_ids:
            tools = [tool for tool in tools if tool["function"]["name"] != "save_sql_as_table"]
        else:
            temp_tool = next(tool["function"] for tool in tools if tool["function"]["name"] == "save_sql_as_table")
            temp_tool["description"] += " Available only for the permitted SQLite sources; external sources must use a self-contained CTE."
            if multisource:
                temp_tool["parameters"]["properties"]["db_id"]["enum"] = temp_source_ids
    injected = {"session_id"} if multisource else {"session_id", "db_id"}
    for tool in tools:
        schema = tool["function"]["parameters"]
        schema["properties"] = {key: value for key, value in schema.get("properties", {}).items() if key not in injected}
        schema["required"] = [key for key in schema.get("required", []) if key not in injected]
    product = copy.deepcopy(PRODUCT_TOOL_DEFS)
    for tool in product:
        if ask_first and tool["function"]["name"] == "ask_user":
            tool["function"]["description"] = ASK_FIRST_DESCRIPTION
        if tool["function"]["name"] == "finish":
            if sources and any(source.kind == "elasticsearch" for source in sources):
                tool["function"]["description"] += " es_count_by_date 成功后可直接用其最终表回答。"
            if python_workspace:
                tool["function"]["description"] += " Python 派生结果可直接用 main_frame_id 选为最终结果，不要求再次 submit_final_sql。"
                tool["function"]["parameters"]["properties"]["main_frame_id"] = {
                    "type": "string", "description": "Select a frame_id returned by run_python as the final table/chart."}
            for name, enabled in (("followups", followups), ("chart", chart)):
                if not enabled:
                    tool["function"]["parameters"]["properties"].pop(name, None)
            if remember:
                tool["function"]["parameters"]["properties"]["rule_proposal"] = copy.deepcopy(RULE_PROPOSAL)
                tool["function"]["parameters"]["properties"]["description_proposal"] = {
                    "type": "object",
                    "description": ("只在用户这次明确纠正某张表或某个字段的含义、说明时填写。description 写出纠正后的完整说明正文，"
                                    "不要只写增删片段，也不要在开头重复表名或字段名（目标已由 table/column 指明）。普通查询、计算口径或没有明确纠正说明时不要填。"
                                    "界面会请用户确认后才保存，answer_markdown 里不能说说明已经保存或修改。"),
                    "properties": {
                        "kind": {"type": "string", "enum": ["table", "column"]},
                        "table": {"type": "string"},
                        "column": {"type": "string", "description": "kind=column 时填写真实字段名"},
                        "description": {"type": "string"},
                    },
                    "required": ["kind", "table", "description"],
                }
            parameters = tool["function"]["parameters"]
            parameters["required"] = [key for key in parameters["required"] if key in parameters["properties"]]
    for tool in tools:
        tool["function"]["description"] += " Final model text has a 16 KiB UTF-8 envelope; a saved page supplies exact read_tool_result continuation arguments. All raw returned fields and original rendered text remain readable; original query offsets are separate from saved-result offsets."
    if mode == "documents":
        product = [tool for tool in product if tool["function"]["name"] in {"ask_user", "finish", "read_tool_result"}]
        python_workspace = False
        for tool in tools:
            name = tool["function"]["name"]
            if name == "search_documents":
                tool["function"]["description"] = "Search the permitted document chunks with hybrid ranking. Results include document and chunk identifiers, page information, and text for citations."
                params = tool["function"]["parameters"]
                params["properties"].pop("entities", None)
            elif name == "read_document":
                tool["function"]["description"] = "Read a permitted document or chunk and verify exact text for citations."
        for tool in product:
            name = tool["function"]["name"]
            if name == "ask_user":
                tool["function"]["description"] = "Ask the user to resolve a material ambiguity that the permitted documents do not settle."
            elif name == "finish":
                tool["function"]["description"] = "Submit the final answer with verbatim document citations."
                fields = tool["function"]["parameters"]["properties"]
                for field in ("description_proposal", "main_frame_id", "chart"):
                    fields.pop(field, None)
                fields["answer_markdown"]["description"] = "Cite verified document passages using their [n] markers."
            elif name == "read_tool_result":
                tool["function"]["description"] = "Continue a saved document-tool result without repeating retrieval. Follow the supplied continuation arguments exactly."
    return tools + product + ([copy.deepcopy(PYTHON_TOOL)] if python_workspace else [])


def normalize_chart(value: Any, *, has_main_frame: bool) -> dict[str, Any] | None:
    """图表提示的形状归一：`finish.chart` 收敛成 {kind, x?, y?, requested?}。

    没有主结果帧 → None；kind 不支持时抛出带可用类型的 ValueError 交回模型；x / y 形状不对 → 去掉该字段；requested 只在为 true 时保留
    （用户点名了图型）；列名是否属于该帧由调用方核对。
    字段叫 `kind` 而不是 `type`：HB 的缓存键规范化会对每个 mapping 取 `.get("type")` 判断是否图片分片，
    JSON Schema 的 properties 里一旦有名为 `type` 的属性，它的 schema 对象就会被哈希而抛 TypeError。
    """
    if not has_main_frame or not isinstance(value, dict):
        return None
    kind = value.get("kind")
    if kind not in CHART_TYPES:
        raise ValueError(f"图表类型 {kind!r} 不支持；可用类型：{', '.join(CHART_TYPES)}。请保留回答和结果，选择支持的 kind 后重新提交 finish.chart。")
    out: dict[str, Any] = {"kind": kind}
    x = value.get("x")
    if isinstance(x, str) and x.strip():
        out["x"] = x.strip()
    y = value.get("y")
    if isinstance(y, list):
        cols = [c.strip() for c in y if isinstance(c, str) and c.strip()]
        if cols:
            out["y"] = cols
    if value.get("requested") is True:
        out["requested"] = True
    return out
