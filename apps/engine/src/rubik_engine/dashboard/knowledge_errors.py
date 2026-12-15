"""Public dashboard knowledge errors derived from the actual failing operation."""
from __future__ import annotations

from ..hb.embedding_wire import EmbeddingRequestError
from ..errors import ValidationError


def rule_failure_reason(failure) -> tuple[str, str]:
    error, stage = failure.error, failure.stage
    chain, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append(error)
        error = error.__cause__ or error.__context__
    embedding = stage == "embedding" or any(isinstance(item, EmbeddingRequestError) for item in chain)
    timeout = any(isinstance(item, TimeoutError) or getattr(item, "kind", None) == "timeout" for item in chain)
    if embedding:
        if timeout:
            return "embedding_timeout", "检索模型响应超时。请稍后重试；仍超时时，请管理员在「模型 → 检索模型」测试连接。"
        return "embedding_failed", "检索模型调用失败。请管理员在「模型 → 检索模型」测试连接，并按测试结果修正模型配置后重试。"
    if timeout:
        return "knowledge_timeout", "读取知识规则超时。请稍后重试；仍超时时，请管理员检查该数据源的知识库和服务负载。"
    if stage == "stored_rule" and any(isinstance(item, (ValueError, TypeError, KeyError)) for item in chain):
        return "stored_rule_invalid", "已保存的知识规则内容无法读取。请管理员在该数据源的知识库中检查并修正规则后重试。"
    for item in chain:
        if getattr(item, "code", None) == "knowledge_index_damaged":
            status = getattr(item, "detail", {}).get("index_status")
            if status in {"pending", "recovering"}:
                return "index_building", "知识库检索索引正在恢复。请等待恢复完成后重试；仍未恢复时，请管理员检查该数据源的知识库状态。"
            return "index_unavailable", "知识库检索索引无法读取。请管理员检查该数据源的知识库状态，并按页面提示恢复后重试。"
        if isinstance(item, FileNotFoundError) or getattr(item, "code", None) == "not_found":
            return "knowledge_missing", "知识库文件或版本不存在。请管理员在「数据源」中为该数据源构建知识库后重试。"
        if getattr(item, "code", None) in {"knowledge_outdated", "embedding_mismatch"}:
            return "knowledge_rebuild_required", "知识库与当前引擎或检索模型配置不一致。请管理员在「数据源」中重建知识库后重试。"
    return "knowledge_backend_failed", "知识库读取失败。请管理员检查该数据源的知识库状态；若状态正常仍失败，请联系维护人员处理。"


def unavailable_rules(source_name: str, *, failure=None, invalid_result=False) -> tuple[str, str]:
    if failure is not None:
        category, reason = failure["category"], failure["reason"]
    elif invalid_result:
        category, reason = "invalid_result", "知识规则读取结果格式异常。请联系维护人员处理后重试。"
    else:
        category, reason = "knowledge_read_failed", "知识规则读取失败，当前信息不足以确定具体原因。请管理员检查该数据源的知识库状态，并联系维护人员查看错误记录。"
    return category, f"看板暂时无法读取数据源「{source_name}」的知识规则。{reason}"


def source_not_ready(source: dict) -> ValidationError:
    state = (source.get("knowledge") or {}).get("state")
    if source.get("status") in {"running", "queued", "pausing", "paused"} or state == "building":
        category, reason = "knowledge_building", "知识库正在构建。请等待构建完成后重试；管理员可在「数据源」查看构建进度。"
    elif state == "none":
        category, reason = "knowledge_missing", "知识库尚未构建完成或文件已缺失。请管理员在「数据源」查看构建结果，完成构建后重试。"
    elif state in {"outdated", "mismatch"}:
        category, reason = "knowledge_rebuild_required", "知识库与当前引擎或检索模型配置不一致。请管理员在「数据源」重建知识库后重试。"
    else:
        category, reason = "source_not_ready", "数据源尚未就绪。请管理员在「数据源」查看状态，恢复后重试。"
    return ValidationError(f"暂时无法为数据源「{source.get('name') or '所选数据源'}」创建看板。{reason}",
                           detail={"source_id": source["id"], "operation": "open_knowledge", "reason": reason,
                                   "category": category})
