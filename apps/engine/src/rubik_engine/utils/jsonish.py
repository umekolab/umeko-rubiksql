"""模型输出里的 JSON 常被包在 ```json 围栏里；这里只负责剥围栏，解析与错误判定留给调用方。"""

from __future__ import annotations

import re

# 行首的开栏（可带 json 标记）与行尾的闭栏，连同紧邻的空白一起去掉。
# 各处的剥围栏正则曾略有出入（是否吞空白）；因为调用方都会再 strip、且 JSON 不在意空白，统一取吞空白的写法不改变任何解析结果。
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def strip_fence(text: str) -> str:
    return _FENCE.sub("", (text or "").strip()).strip()
