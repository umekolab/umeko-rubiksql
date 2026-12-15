"""Bound process-card text with a visible statement of omitted characters."""


def process_detail(text: str, limit: int = 16384) -> str:
    if len(text) <= limit:
        return text
    marker = "\n【文本节选：后续内容已省略；SQL 数据请查看该步结果表，下载完整 CSV。】"
    return text[:max(0, limit - len(marker))] + marker
