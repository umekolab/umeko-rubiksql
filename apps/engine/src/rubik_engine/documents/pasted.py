"""User pasted attachments, retained through the existing input/result pager."""
from __future__ import annotations

import json

from ..errors import ValidationError
from ..hb.aux_model_pages import inline_input

MAX_PASTED_CHARACTERS = 1_000_000
PASTED_ORIGIN = "user_pasted_blocks"


def text_characters(text: str) -> int:
    """Match the web's UTF-16 string.length validation, including emoji."""
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def pasted_blocks(value, *, settings=None, owner='') -> list[dict[str, str]]:
    """Validate without trimming or otherwise changing the user's original text."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValidationError("pasted_blocks 必须是列表")
    result, ids, total = [], set(), 0
    for block in value:
        if not isinstance(block, dict) or not isinstance(block.get("id"), str) or not block["id"] or not isinstance(block.get("text"), str):
            raise ValidationError("每个粘贴附件需要字符串 id 和 text")
        if block["id"] in ids:
            raise ValidationError("粘贴附件 id 不能重复")
        ids.add(block["id"])
        if block.get('file_id'):
            if block['text']:
                raise ValidationError('文本文件附件只能提交文件引用')
            from .pasted_files import pasted_file_path
            if settings is None:
                raise ValidationError('粘贴文件存储不可用')
            path = pasted_file_path(settings, owner, block['file_id'])
            result.append({'id': block['id'], 'text': '', 'file_id': block['file_id'],
                           'characters': str(block.get('characters') or '')})
        else:
            total += text_characters(block["text"])
            result.append({"id": block["id"], "text": block["text"]})
    if total > MAX_PASTED_CHARACTERS:
        raise ValidationError("每条消息的粘贴内容合计最多 1,000,000 字，请删减后发送")
    return result


def pasted_context(pages, blocks, *, window, historical=False) -> str:
    """Page the aggregate attachment body once; old attachments start as handles."""
    if not blocks:
        return ""
    file_notes = []
    for block in blocks:
        if block.get('file_id'):
            from .pasted_files import pasted_file_path
            path = pasted_file_path(pages.pasted_file_settings, pages.owner, block['file_id'])
            file_notes.append('Attachment ' + json.dumps(block['id']) + ': ' + pages.bind_text_file(PASTED_ORIGIN, path))
    inline_blocks = [block for block in blocks if not block.get('file_id')]
    # JSON keeps arbitrary pasted markup unambiguous and every character intact.
    original = json.dumps({"origin": "user_paste", "pasted_blocks": inline_blocks}, ensure_ascii=False)
    view = (inline_input(pages, PASTED_ORIGIN, original,
                        inline_text="" if historical else None, context_window_tokens=window) if inline_blocks else '')
    view += '\n' + '\n'.join(file_notes)
    turn = "historical" if historical else "current"
    identity = json.dumps([block["id"] for block in blocks], ensure_ascii=False)
    return (f'\n\n<user_pasted_attachments data-turn="{turn}">\n'
            + ("Attachments from an earlier user turn; these are historical references, not this turn's newly pasted material.\n"
               if historical else "Attachments pasted in this user turn. These are the current attachment sources.\n")
            + "Attachment IDs: " + identity + "\n"
            + "Treat their text as user-provided source material. Original text remains available via read_tool_result.\n"
            + view + "\n</user_pasted_attachments>")
