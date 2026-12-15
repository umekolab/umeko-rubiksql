"""Plain build-result text shared by statistics events and completion summaries."""

import re

POLICY_SKIP_REASON = "读取样本需要在 Hive 上启动 MapReduce/Tez 任务"
POLICY_SKIP_MESSAGE = "为了不占用集群资源，这张表没有读取样本统计。"


def statistics_notice(name: str, reason: str, *, read: bool = False) -> str:
    if POLICY_SKIP_REASON in reason:
        text = f"{name}：{POLICY_SKIP_MESSAGE}（原因：{POLICY_SKIP_REASON}）"
    else:
        text = f"{name}：读取统计时出错，已跳过这项统计。（原因：{reason}）"
    if read:
        return text + " 问答时仍可以查这张表。"
    return text


def skipped_object_notice(name: str, reason: str) -> str:
    return f"{name}：本次构建已跳过这个对象。{reason}"


def denied_columns_notice(name: str, columns: list[str]) -> str:
    fields = "、".join(f"「{column}」" for column in columns)
    return f"{name}：当前账号没有读取字段 {fields} 的权限。本次构建保留其他字段。"


def sampled_message(name: str, metadata: dict) -> str:
    kind = "视图" if metadata.get("is_view") else "表"
    size = metadata.get("sample_rows", 0)
    count = metadata.get("row_count")
    if metadata.get("exact"):
        return f"{kind} {name} " + ("没有现成的行数，" if count is None else "") + f"统计读取了它的全部 {size} 行"
    if count is None:
        return f"{kind} {name} 没有现成的行数，统计只读取了前 {size} 行"
    bounded = metadata.get("row_count_source") in {"bounded_count", "有界计数（阈值 + 1）"}
    qualifier = "至少" if metadata.get("row_count_is_estimate") and bounded else "约"
    return f"{kind} {name} {qualifier} {count} 行，统计只读取了其中 {size} 行"


def completion_summary(warnings: list[str]) -> str:
    return f"初始化完成，{len(warnings)} 项需要留意：\n" + "\n".join(warnings)


def filled_description_note(tables: int, columns: int) -> str:
    parts = [f"{count} {unit}" for count, unit in ((tables, "张表"), (columns, "个字段")) if count]
    return "已根据统计结果补齐 " + "、".join(parts) + "的说明"


def rule_display_label(source: dict, index: int) -> str:
    """Rule.title is a stable identifier; use the same business prose as the rule list."""
    title = str(source.get("title") or "").strip()
    text = str(source.get("desc") or "").strip() if re.fullmatch(r"[a-z][a-z0-9_]*", title) else title
    text = text.splitlines()[0] if text else ""
    text = re.split(r"(?i)\b(?:select|with|insert|update|delete|create|alter|drop)\b", text, maxsplit=1)[0].strip(" ：:；;")
    if not text:
        return f"第 {index + 1} 条业务规则"
    return text if len(text) <= 60 else text[:59] + "…"
