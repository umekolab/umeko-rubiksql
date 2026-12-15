"""Public model failures use classified reasons or the safe fallback summary."""
from __future__ import annotations

import json

import httpx

from ..hb.chat_wire import ChatRequestError
from ..errors import NotFound, Unavailable, ValidationError
from .fallback import failure_reason
from ..hb.compatibility import parameter_error


class ModelTimeoutError(Unavailable, TimeoutError):
    """Expose a model timeout through HTTP while retaining timeout scheduling."""


def unsupported_forced_tool_choice(exc: BaseException) -> bool:
    """Recognize explicit provider rejections without requiring a choice value."""
    rejection = parameter_error(exc)
    return rejection is not None and "tool_choice" in rejection.parameters


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain, seen = [], set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def configured_parameter_error_message(exc: BaseException) -> str | None:
    """Return only the shared, safe reason for an explicit admin rejection."""
    if any(getattr(error, "admin_parameter_keys", ()) for error in _exception_chain(exc)):
        return model_error_message(exc)
    return None


def raise_configured_parameter_error(exc: BaseException) -> None:
    """Optional model work must still surface explicit administrator rejections."""
    message = configured_parameter_error_message(exc)
    if message is not None:
        raise ValidationError(message) from exc


def model_error_message(exc: BaseException, *, retry_action: str = "请稍后重试", unknown_message: str = "模型请求失败") -> str:
    """Classify transport failures without copying provider bodies or tracebacks."""
    chain = _exception_chain(exc)
    if getattr(exc, "fallback_exhausted", False):
        # Fallback builds this from configured model names and failure_reason(),
        # which already excludes transport text, bodies and exception classes.
        return str(exc)
    else:
        # Preserve the specific cause even when an optional caller has wrapped
        # it in a domain ValidationError. Values and provider bodies stay private.
        rejected = next((error for error in chain if getattr(error, "rejected_parameter_keys", ())), None)
        if rejected is not None and getattr(rejected, "admin_parameter_keys", ()):
            fields = "、".join(rejected.admin_parameter_keys)
            return f"模型服务不支持管理员配置的参数 {fields}，请管理员调整该项设置；系统保留了原配置"
        if rejected is not None:
            fields = "、".join(rejected.rejected_parameter_keys)
            return f"模型服务不支持本次请求的参数 {fields}，已停止兼容重试；请管理员确认服务支持的请求格式"
        # Local configuration failures have no HTTP status; they are not temporary.
        if any(str(error) in {"尚未配置默认对话模型", "未配置默认聊天模型"} for error in chain):
            return "未设置默认对话模型，请联系管理员检查默认模型、模型名称、服务地址和访问密钥配置"
        if any(isinstance(error, (ValidationError, httpx.InvalidURL, httpx.UnsupportedProtocol))
               or isinstance(error, NotFound) and str(error) == "对话模型不存在" for error in chain):
            return "模型配置或请求参数有误，请联系管理员检查模型名称、服务地址和访问密钥"
        status = next((error.response.status_code if isinstance(error, httpx.HTTPStatusError)
                       else getattr(error, "status_code", None) for error in chain
                       if isinstance(error, httpx.HTTPStatusError) or getattr(error, "status_code", None) is not None), None)
        empty = any(isinstance(error, json.JSONDecodeError) and not error.doc.strip() for error in chain)
        reason = failure_reason(exc)
        if any(getattr(error, "kind", None) == "invalid_index" for error in chain):
            return "检索模型返回的 index 重复、缺失或超出范围，无法对应输入文本；请管理员检查模型服务的向量响应"
        if status is not None:
            reason = f"模型服务返回 HTTP {status}"
            if status in {401, 403}:
                return reason + "，请联系管理员检查访问密钥和权限"
            if status == 404:
                return reason + "，请联系管理员检查模型名称和服务地址"
            if any(unsupported_forced_tool_choice(error) for error in chain):
                if any("thinking" in str(error).casefold() for error in chain):
                    return "当前对话模型在思考模式下不支持强制函数调用，请联系管理员调整模型设置"
                return "当前对话模型不支持强制函数调用，请联系管理员调整模型设置"
            if 400 <= status < 500 and status not in {408, 429}:
                return reason + "，请联系管理员检查请求参数、模型名称和服务地址"
        elif empty:
            reason = "模型服务没有返回可读取的响应"
        elif reason == "请求超时":
            reason = "模型服务响应超时"
        elif reason == "网络连接失败":
            reason = "无法连接模型服务"
        elif any(isinstance(error, (ChatRequestError, json.JSONDecodeError)) for error in chain):
            reason = "模型服务返回的响应无法识别"
        else:
            # Unknown failures keep the caller's existing unavailable wording,
            # without an exception class or invented temporary/retry advice.
            return unknown_message
    return reason + "，" + retry_action + "；反复出现请联系管理员检查模型服务"
