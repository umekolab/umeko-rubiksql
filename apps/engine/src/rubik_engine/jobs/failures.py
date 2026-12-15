"""构建失败的分类：把一个异常变成「类别 + 代码 + 对象 + 可读原因 + 建议」。

原始异常与 traceback 由 JobService 写进引擎日志；这里产出的是给界面与事件表的脱敏摘要。分类走异常链
（``__cause__ / __context__``），先按类型、再按阶段与消息里的特征词。分类不改变失败本身，只决定怎么解释它。
"""

from __future__ import annotations

import errno
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from ..errors import EngineError
from ..hb.database.connectors import error_names, error_pattern
from ..hb.database.net.errors import driver_error_kind, driver_errors, without_driver_labels
from ..sources.redact import public_error, redact

__all__ = ["Failure", "classify", "failure_hint", "recoverable"]


def recoverable(failure: Failure) -> bool:
    """Only exhausted model calls and transient source transport errors retain work.

    Missing tables, invalid materials, permissions, cancellation and storage bugs
    still use the existing cleanup path. Transient failures may already have
    exhausted automatic recovery before reaching this retention decision.
    """
    # Discovery already retried the individual objects in this result.
    if failure.code == "source_timeout" and (failure.details or {}).get("skipped_objects"):
        return False
    return failure.category == "model" or failure.code in {
        "source_unreachable", "source_timeout", "source_connect_timeout", "source_discover",
    }


@dataclass(frozen=True, slots=True)
class Failure:
    code: str
    category: str
    message: str
    hint: str | None
    target: str | None = None
    #: 完整脱敏异常链；界面在主文案下显示摘要，复制诊断保留全文
    exception: str | None = None
    display_exception: str | None = None
    details: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# 通用说法在 hb.database.net.errors，驱动错误码（ORA-…、28P01、1049…）由各连接器声明；这里只加本分类器自己的说法
_TIMEOUT = error_pattern("timeout")
_TIMEOUT_NAMES = {"TimeoutError", "TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout"}
_PERMISSION = error_pattern("permission")
_UNREACHABLE = error_pattern("network", extra=r"lost connection")
_AUTH = error_pattern("auth", extra=r"密码")
_TLS = error_pattern("tls")
_DATABASE = error_pattern("database")

_MESSAGES: dict[str, str] = {
    "source_auth_required": "Elasticsearch 服务器要求认证，当前选择了无认证。",
    "source_auth": "数据库拒绝了这个账号登录：账号或密码不对。",
    "source_connect_timeout": "连接数据库超时，超过了等待时间。",
    "source_request_size": "Elasticsearch 请求超过服务端或代理允许的大小。",
    "source_unreachable": "连不上数据库：地址或端口不对，或者网络不通。",
    "source_scope": "检查可查询的表失败。",
    "source_tls": "和数据库建立加密连接失败：TLS 设置或 CA 证书不对。",
    "source_database": "数据库里没有这个库，或者这个账号看不到它。",
    "kerberos_ticket": "Kerberos 登录失败：主体、keytab 或密码不对，或者连不上 KDC。",
    "kerberos_clock_skew": "Kerberos 登录失败：本机与 KDC 的时间相差超过 5 分钟。",
    "kerberos_kdc_unreachable": "Kerberos 登录失败：找不到或连不上 KDC。",
    "kerberos_service_missing": "Kerberos 服务主体不存在：KDC 里没有这个服务主体。",
    "kerberos_preauth": "Kerberos 登录失败：KDC 拒绝了预认证，keytab 或口令不对。",
    "kerberos_client_missing": "Kerberos 登录失败：KDC 里没有这个客户端主体。",
    "source_no_fields": "表读不到任何字段：可能是空索引，或者账号没有读取字段的权限。",
    "source_plaintext_rejected": "连接被服务端直接断开：服务端可能开着 HTTPS（TLS），而这里没有启用。",
    "source_discover": "通过 ZooKeeper 找不到 Hive 服务。",
    "source_timeout": "数据库执行查询太慢，超过了等待时间。",
    "source_permission": "这个账号没有读取某些表的权限。",
    "source_error": "数据库拒绝执行系统发出的查询。",
    "source_endpoint": "数据库的 SQL 接口不可用：没装 SQL 插件，或者选的 SQL 风味不对。",
    "no_tables": "「允许查询的表」里的规则没有匹配到任何表。",
    "allowlist_invalid": "「允许查询的表」里有一行写法不对。",
    "descriptions_invalid": "上传的表和字段说明里，有表或字段在数据库里找不到。",
    "rules_invalid": "上传的业务规则文件格式不对，系统读不懂。",
    "metadata_invalid": "上传的旧版业务元数据里，有表或字段在数据库里找不到。",
    "embedding_failed": "检索模型没有响应，或者拒绝了请求。",
    "embedding_dimension": "检索模型没有响应，或者拒绝了请求。",
    "profile_failed": "对话模型调用失败。",
    "chat_failed": "对话模型调用失败。",
    "model_missing": "还没有设置需要用到的模型。",
    "disk_full": "服务器磁盘满了，知识库写不进去。",
    "workspace_write": "知识库写入失败。",
    "verify_mismatch": "知识库写入失败。",
    "restart": "服务重启打断了这次构建。",
    "schema_changed_while_paused": "暂停期间数据库里的表结构变了，不能接着之前的进度继续。",
    "internal": "系统内部出错了。",
}

_HINTS: dict[str, str] = {
    "source_auth_required": "请在认证方式中选择服务端接受的方式并填写相应凭据。",
    "source_auth": "改好账号密码后重试。",
    "source_connect_timeout": "核对数据库地址、端口和网络，确认数据库服务可用后重试。",
    "source_request_size": "请管理员核对对应的 Elasticsearch 和代理请求大小限制。",
    "source_unreachable": "核对地址和端口后重试。",
    "source_scope": "按下方原因核对表范围和账号权限后重试。",
    "source_tls": "核对 TLS 设置和证书后重试。",
    "source_database": "核对数据库名称和账号权限。",
    "kerberos_ticket": "核对 Kerberos 设置后重试。",
    "kerberos_clock_skew": "按 KDC（集群）的时间校准部署机时钟，偏差要在 5 分钟内；容器跟随宿主机时钟，校完直接重试。这不是账号或 keytab 的问题。",
    "kerberos_kdc_unreachable": "核对 KDC 地址与端口，确认部署机到 KDC 的网络已放行（TCP）；没有填 KDC 时要能通过 DNS 找到它。",
    "kerberos_service_missing": "请核对连接中的服务主体（SPN），并请管理员在 KDC 中确认或创建该服务主体。",
    "kerberos_preauth": "口令改过或 keytab 已失效（重新导出 keytab 会让旧文件失效）：请重新导出 keytab 或核对口令。",
    "kerberos_client_missing": "核对主体名与 REALM 的拼写和大小写，确认 KDC 里有这个主体。",
    "source_no_fields": "确认索引里有数据，并给账号补上这些索引的 read（含全部字段）与 view_index_metadata 权限；空索引请从「允许查询的表」里去掉。",
    "source_plaintext_rejected": "请打开连接设置里的「使用 HTTPS」（有的类型叫「使用 TLS」，Oracle 选 TCPS 协议）后重试。",
    "source_discover": "核对 ZooKeeper 地址和命名空间，或改用直连。",
    "source_timeout": "缩小「允许查询的表」的范围，或在「连接」里调大查询超时后重建。",
    "source_permission": "给账号补上这些表的查询权限后重建。",
    "source_error": "看下面的具体错误，确认这条查询在数据库里能否执行。",
    "source_endpoint": "把「SQL 风味」改成自动探测，或确认集群装了 SQL 插件；FusionInsight 还要把 SQL 接口加进接口鉴权白名单。",
    "no_tables": "核对表名，或改用 库名.* 后重试。",
    "allowlist_invalid": "每行写成 库名.表名，可以用 * 匹配任意多个字符、? 匹配一个字符，例如 shop.*。",
    "descriptions_invalid": "修正说明文件后重建。",
    "rules_invalid": "修正规则文件后重建。",
    "metadata_invalid": "修正文件后重建。",
    "embedding_failed": "去模型页点「测试」检查检索模型。",
    "embedding_dimension": "去模型页点「测试」检查检索模型。",
    "profile_failed": "去模型页点「测试」检查对话模型。",
    "chat_failed": "去模型页点「测试」检查对话模型。",
    "model_missing": "先在「模型」页设置好模型。",
    "disk_full": "清理服务器空间后重建。",
    "workspace_write": "点「复制诊断信息」发给维护人员。",
    "verify_mismatch": "点「复制诊断信息」发给维护人员。",
    "restart": "重新开始即可。",
    "schema_changed_while_paused": "重新发起一次构建。",
    "internal": "点「复制诊断信息」发给维护人员。",
}

_CATEGORY: dict[str, str] = {
    "source_auth_required": "source_connect",
    "source_unreachable": "source_connect", "source_auth": "source_connect", "source_tls": "source_connect",
    "source_connect_timeout": "source_connect",
    "source_request_size": "source_connect",
    "source_database": "source_connect", "source_endpoint": "source_connect",
    "kerberos_ticket": "source_connect", "source_discover": "source_connect",
    "kerberos_clock_skew": "source_connect", "kerberos_kdc_unreachable": "source_connect", "kerberos_service_missing": "source_connect",
    "kerberos_preauth": "source_connect", "kerberos_client_missing": "source_connect", "source_plaintext_rejected": "source_connect",
    "source_no_fields": "source_query",
    "source_timeout": "source_query", "source_permission": "source_query", "source_error": "source_query", "source_scope": "source_query",
    "no_tables": "material", "allowlist_invalid": "material", "descriptions_invalid": "material", "rules_invalid": "material", "metadata_invalid": "material", "identifier_too_long": "material",
    "embedding_failed": "model", "embedding_dimension": "model", "profile_failed": "model", "chat_failed": "model", "model_missing": "model",
    "disk_full": "knowledge_write", "workspace_write": "knowledge_write", "verify_mismatch": "knowledge_write",
    "restart": "restart", "cancelled": "cancelled", "internal": "internal",
}


def failure_hint(code: str) -> str | None:
    """失败码的固定建议（连接测试的步骤建议与失败卡片用同一句）。"""
    return _HINTS.get(code)


def _chain(exc: BaseException) -> list[BaseException]:
    out: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        out.append(current)
        current = current.__cause__ or current.__context__
    return out


def _names(exc: BaseException) -> set[str]:
    return {type(e).__name__ for e in _chain(exc)}


def _workspace_origin(exc: BaseException) -> bool:
    """知识后端与源库驱动可能使用同名异常；先看异常类的来源。"""
    origins = ("chromadb", "heavenbase", "rubik_engine.hb.workspace", "rubik_engine.knowledge.workspace")
    return any(
        cls.__module__ == origin or cls.__module__.startswith(origin + ".")
        for error in _chain(exc)
        for cls in type(error).__mro__
        for origin in origins
    )


def _text(exc: BaseException) -> str:
    return " | ".join(str(e) for e in _chain(exc))


def _source_code(text: str, *, phase: str, error: BaseException) -> str:
    if kind := driver_error_kind(error):
        return f"source_{kind}"
    text = without_driver_labels(text)
    if _TIMEOUT.search(text):
        return "source_timeout"
    # 先看登录失败再看权限：MySQL 1045「Access denied for user」是口令错，不是表权限
    if _AUTH.search(text):
        return "source_auth"
    if _PERMISSION.search(text):
        return "source_permission"
    if _DATABASE.search(text):
        return "source_database"
    if _TLS.search(text) and phase in {"connect", "introspect"}:
        return "source_tls"
    if _UNREACHABLE.search(text):
        return "source_unreachable"
    return "source_unreachable" if phase == "connect" else "source_error"


def _scope_code(text: str, error: BaseException) -> str:
    code = _source_code(text, phase="introspect", error=error)
    if code in {"source_unreachable", "source_auth", "source_tls", "source_database", "source_endpoint"}:
        # The source session was established. An object may have a different backend.
        return "source_scope"
    return code


def _material_code(text: str) -> str | None:
    if "没有匹配到任何表" in text:
        return "no_tables"
    if "说明" in text or "original_column_name" in text or "column 为空" in text or "descriptions" in text:
        return "descriptions_invalid"
    if "规则" in text and "回读" not in text:
        return "rules_invalid"
    if "metadata" in text or "业务元数据" in text or "relation" in text:
        return "metadata_invalid"
    return None


def _database_name(text: str) -> str | None:
    for pattern in (
        r"(?i)unknown\s+(?:database|schema|catalog)\s+[\"'`「]?([^\"'`」\s,;()]+)",
        r"(?i)(?:database|schema|catalog)\s+[\"'`「]?([^\"'`」\s,;()]+)[\"'`」]?\s+(?:does not exist|not exist)",
        r"(?:数据库|Schema)\s*[\"'`「]?([^\"'`」\s，,；;：:()]+)[\"'`」]?\s*不存在",
    ):
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def _allowlist_line(exc: BaseException, text: str) -> str | None:
    for error in _chain(exc):
        if isinstance(line := getattr(error, "source_line", None), str):
            return redact(line)
    # JSON 编码可保留引号、括号和异常链分隔符，不靠行号猜测表名。
    for match in re.finditer("；规则原文：", text):
        try:
            line, _ = json.JSONDecoder().raw_decode(text[match.end():])
        except ValueError:
            continue
        if isinstance(line, str):
            return redact(line)
    return None


def _allowlist_hint(exc: BaseException, text: str) -> str | None:
    """按数据源类型的表范围写法给的建议（``AllowlistStyle.hint``）；历史行只剩文字时按标记取回。"""
    from ..sources.allowlist import HINT_MARK

    for error in _chain(exc):
        if isinstance(hint := getattr(error, "hint", None), str) and hint and type(error).__name__ == "AllowlistError":
            return hint
    match = re.search(re.escape(HINT_MARK) + r"(.+?)(?=；规则原文：| \| |$)", text)
    return match.group(1) if match else None


def display_exception(raw: str | None) -> str | None:
    """去掉内省包装及已转成中文的字段发现异常类名，保留完整诊断供复制。"""
    parts: list[str] = []
    for part in (raw or "").split(" | "):
        part = re.sub(r"^(?:(?:IntrospectError|NoReadableFields)\s*[:：]\s*|内省失败\s*[:：]?\s*)+", "", part.strip())
        if part and part not in parts:
            parts.append(part)
    # 外层常把下层 public_error 原样嵌进消息，只保留那份具体错误。
    return " | ".join(part for part in parts if not any(part != other and part.endswith(other) for other in parts)) or None


_ES_CONNECTION_DIAGNOSTIC_KEYS = {
    "source_auth": "elasticsearch_connection_refusal",
    "source_permission": "elasticsearch_connection_refusal",
    "source_unreachable": "elasticsearch_sql_probe_network",
    "source_connect_timeout": "elasticsearch_sql_probe_network",
    "source_plaintext_rejected": "elasticsearch_plaintext_peer_closed",
    "source_request_size": "elasticsearch_request_size",
}


def _es_connection_diagnostic(code: str, diagnostic: str, target: str | None) -> Failure:
    message = redact(diagnostic)
    return Failure(code, _CATEGORY[code], message, None, target=target, exception=message,
                   display_exception=display_exception(message), details={_ES_CONNECTION_DIAGNOSTIC_KEYS[code]: True})


def stored_failure(db: Any, row: Any) -> dict[str, Any]:
    """只修正读取结果；没有原始错误时保留旧分类，不改历史行。"""
    from ..build_version import get_build_version, is_older_build

    result = dict(row)
    current_version = get_build_version()
    result.setdefault("engine_version", None)
    result.update(current_engine_version=current_version,
                  failure_from_older_version=result.get("status") == "failed" and is_older_build(result["engine_version"], current_version))
    if result.get("status") == "cancelled":
        failure = Failure("cancelled", "cancelled", "已取消", None)
    elif result.get("status") == "failed":
        from ..storage.db import loads

        event = db.one("SELECT payload_json FROM job_events WHERE job_id=? AND phase='failed' ORDER BY seq DESC LIMIT 1", (result["id"],))
        payload = loads(event["payload_json"], {}) if event else {}
        details = payload.get("details")
        if result.get("error_code") == payload.get("code") == "source_tls":
            from ..hb.database.elasticsearch.errors import EsTlsClientCertificateRequired, EsTlsHostnameMismatch

            diagnostics = (EsTlsHostnameMismatch(), EsTlsClientCertificateRequired())
            if diagnostic := next((item for item in diagnostics if payload.get("exception") == item.diagnostic), None):
                failure = Failure("source_tls", "source_connect", diagnostic.diagnostic, diagnostic.hint,
                                  target=payload.get("target"), exception=diagnostic.diagnostic,
                                  display_exception=display_exception(diagnostic.diagnostic), details=details)
                result.update(message=failure.message, error=failure.message, hint=failure.hint, failure=failure.as_dict())
                return result
        if (isinstance(details, dict) and (code := result.get("error_code")) in _ES_CONNECTION_DIAGNOSTIC_KEYS
                and details.get(_ES_CONNECTION_DIAGNOSTIC_KEYS[code]) is True
                and code == payload.get("code") and payload.get("category") == _CATEGORY[code]
                and isinstance(payload.get("exception"), str)):
            failure = _es_connection_diagnostic(code, payload["exception"], payload.get("target"))
            result.update(message=failure.message, error=failure.message, hint=failure.hint, failure=failure.as_dict())
            return result
        if (result.get("error_code") == "source_auth" and payload.get("code") == "source_auth"
                and payload.get("category") == "source_connect" and isinstance(payload.get("exception"), str)
                and re.search(r"(?:^| \| )BasicAuthBlocked:", payload["exception"])):
            # Reclassifying a serialized RuntimeError loses the local lockout decision.
            raw = redact(payload["exception"])
            message = redact(payload.get("message") or result.get("error") or _MESSAGES["source_auth"])
            hint = redact(payload["hint"]) if isinstance(payload.get("hint"), str) else _HINTS["source_auth"]
            failure = Failure("source_auth", "source_connect", message, hint, target=payload.get("target"),
                              exception=raw, display_exception=display_exception(raw), details=details)
            result.update(message=message, error=message, error_code=failure.code, hint=hint, failure=failure.as_dict())
            return result
        if result.get("error_code") in {"source_permission", "source_error", "source_no_fields", "source_timeout", "source_scope"} and isinstance(details, dict):
            notes = details.get("build_object_notes")
            if isinstance(notes, list) and notes and all(isinstance(note, str) for note in notes):
                # These are the verified, public build reasons saved by classify().
                # Reclassifying their wording would lose the object names and the 1356 ambiguity.
                message = redact("本次构建没有可用的对象。\n" + "\n".join(notes))
                code = result["error_code"]
                raw = redact(payload["exception"]) if payload.get("exception") else None
                failure = Failure(code, "source_query", message, result.get("hint"), exception=raw,
                                  display_exception=display_exception(raw), details=details)
                result.update(message=message, error=message, error_code=code, hint=failure.hint, failure=failure.as_dict())
                return result
        if (isinstance(details, dict) and details.get("skipped_objects") and payload.get("category") == "source_query"
                and (code := result.get("error_code")) in _MESSAGES and payload.get("code") == code):
            # Persisted by the scope check with native driver codes still present.
            raw = redact(payload["exception"]) if payload.get("exception") else None
            failure = Failure(code, "source_query", payload.get("message") or _MESSAGES[code], payload.get("hint"),
                              target=payload.get("target"), exception=raw, display_exception=display_exception(raw), details=details)
            result.update(message=failure.message, error=failure.message, error_code=code, hint=failure.hint, failure=failure.as_dict())
            return result
        if result.get("error_code") in {"KNOWLEDGE_STORAGE_TEXT_LENGTH", "knowledge_index_damaged"}:
            code = result["error_code"]
            fallback = "知识库存储无法读取，请管理员检查。" if code == "knowledge_index_damaged" else "知识库字段长度超过产品当前支持范围。"
            failure = Failure(code, "knowledge_write" if code == "knowledge_index_damaged" else "product_issue", result.get("error") or payload.get("error") or fallback,
                              result.get("hint"), target=payload.get("target"), exception=payload.get("exception"),
                              display_exception=payload.get("display_exception"), details=payload.get("details"))
            result.update(message=failure.message, error=failure.message, error_code=failure.code, hint=failure.hint, failure=failure.as_dict())
            return result
        raw = payload.get("exception")
        if not raw:
            raw = next((text for text in (payload.get("error"), result.get("error"))
                        if isinstance(text, str) and text and text not in _MESSAGES.values()
                        and not re.fullmatch(r"数据库里没有「.+」这个库，或者这个账号看不到它。", text)), None)
        if not raw:
            return result
        raw = redact(raw)
        timings = payload.get("stage_timings") or {}
        phase = next(reversed(timings), result.get("phase")) if isinstance(timings, dict) else result.get("phase")
        if re.search(r"(?:IntrospectError|OperationalError|DBAPIError|DatabaseError|InterfaceError|ProgrammingError):", raw) or _DATABASE.search(raw):
            phase = "introspect"
        failure = classify(RuntimeError(raw), phase=phase, activity=result.get("activity"))
        # 调度、结构复核和标识符容量的具体终态，不能从失去异常类型的文字重新推断。
        if result.get("error_code") in {"restart", "restart_exhausted", "schema_changed_while_paused", "identifier_too_long"}:
            code = result["error_code"]
            failure = Failure(code, _CATEGORY.get(code, payload.get("category") or "internal"), _MESSAGES.get(code, result.get("error") or result.get("message") or "系统内部出错了。"), _HINTS.get(code, result.get("hint")), target=payload.get("target"), exception=raw, display_exception=display_exception(raw))
        else:
            failure = Failure(failure.code, failure.category, failure.message, failure.hint, failure.target or payload.get("target"), raw, display_exception(raw))
    else:
        return result
    result.update(message=failure.message, error=failure.message, error_code=failure.code, hint=failure.hint, failure=failure.as_dict())
    return result


def _concrete_target(value: str | None) -> str | None:
    """只接受明确的 库.表 或 库.表.字段，避免把当前活动当作出错对象。"""
    value = re.sub(r"^(?:表|字段)\s+", "", value or "")
    if value and re.fullmatch(r"[\w$`\"-]+(?:\.[\w$`\"-]+){1,2}", value):
        return value
    return None


def _sql_step_code(exc: BaseException) -> str:
    """「检查 SQL 接口」这一步：接口不在（插件没装、风味选错）、身份被拒、或没有 SQL 权限。"""
    from ..hb.database.net.errors import AuthRejected, PermissionDenied

    chain = _chain(exc)
    if any(isinstance(e, PermissionDenied) for e in chain):
        return "source_permission"
    if any(isinstance(e, AuthRejected) for e in chain):
        return "source_auth"
    return "source_endpoint"


#: 对端不回应就关掉连接：明文请求打到 HTTPS / TLS 端口上的典型表现
_PEER_CLOSED = re.compile(r"(?i)remotedisconnected|remote end closed connection|connection aborted|connection reset by peer"
                          r"|badstatusline|empty reply|unexpected eof|server disconnected without sending a response")

#: 读不到任何字段：异常带 ``no_readable_fields``；历史记录只剩文字时认这句
_NO_FIELDS_MARK = "读不到任何字段"


def _no_fields_error(exc: BaseException) -> BaseException | None:
    return next((e for e in _chain(exc) if getattr(e, "no_readable_fields", False)), None)


def classify(exc: BaseException, *, phase: str | None, activity: str | None = None, plaintext: bool = False) -> Failure:
    """按类型、阶段与特征词分类；主文案用固定中文，具体错误保存在 exception。

    ``plaintext``：这次连接没有启用 TLS，而该类型支持 TLS。此时建连被对端直接断开归为「服务端可能开着 HTTPS」。
    """
    from ..hb.chat_wire import ChatRequestError
    from ..hb.database.config import DatabaseOpenError
    from ..hb.database.elasticsearch.errors import EsError, EsPlaintextPeerClosed, EsSqlProbeNetworkError, EsTlsHandshakeError
    from ..hb.database.elasticsearch.scope import IndexScopeError
    from ..hb.database.net.errors import AuthRequired
    from ..hb.database.net.steps import StepFailure
    from ..hb.embedding_wire import EmbeddingRequestError
    from ..knowledge.builder import BuildCancelled, NoReadableBuildObjects
    from ..knowledge.convert import ConversionDeferred
    from ..knowledge.load_throttle import SourceProbeFailed
    from ..knowledge.profile_requests import ProfileDeferred
    from ..sources.introspect import AllTablesFailed, IdentifierCapacityError, IntrospectError
    from ..sources.allowlist import AllowlistError
    from rubiksql_hb.register import KnowledgeStorageLengthError
    from ..hb.index_recovery import KnowledgeIndexUnavailable, is_hnsw_failure

    if isinstance(exc, NoReadableBuildObjects):
        details = {"build_object_notes": [redact(note) for note in exc.notes]}
        code = exc.code
        raw = None
        if isinstance(exc.__cause__, AllTablesFailed):
            scope = classify(exc.__cause__, phase=phase)
            details.update(scope.details or {})
            raw = scope.exception
            if code == "source_error" and scope.code in {"source_permission", "source_timeout", "source_scope"}:
                code = scope.code
        return Failure(code, "source_query", redact(str(exc)), None, exception=raw,
                       display_exception=display_exception(raw), details=details)

    index_error = next((error for error in _chain(exc) if isinstance(error, KnowledgeIndexUnavailable)), None)
    if index_error is not None or is_hnsw_failure(exc):
        rebuild = index_error is not None and index_error.detail.get("index_status") == "needs_rebuild" and index_error.detail.get("disk_failure_confirmed")
        message = index_error.message if index_error else "知识库的检索索引无法加载，可能是临时读取失败。请稍后重试；仍失败时请重启引擎后重试。"
        return Failure(code="knowledge_index_damaged", category="knowledge_write",
                       message=message,
                       hint=("自动本地恢复无法完成，请管理员重建。管理员重建会照常读取源数据库，并按构建设置使用模型。" if rebuild else "请稍后重试；仍失败时请重启引擎后重试。"),
                       target=str(index_error.detail.get("source_id")) if index_error else None,
                       exception=public_error(exc), display_exception=message,
                       details=index_error.detail if index_error else None)

    storage_error = next((error for error in _chain(exc) if isinstance(error, KnowledgeStorageLengthError)), None)
    if storage_error is not None:
        details = dict(storage_error.details)
        target = ".".join(str(details[key]) for key in ("table", "column") if details.get(key)) or None
        message = "知识库字段长度超过产品当前支持范围，需要维护人员修复；调整管理员设置无法解决。"
        return Failure(code=storage_error.code, category=storage_error.category, message=message,
                       hint="请把对象、字段和长度信息交给维护人员处理。", target=target,
                       exception=redact(str(storage_error)), display_exception=redact(str(storage_error)), details=details)

    if isinstance(exc, SourceProbeFailed):
        # A dedicated connection probe is always a connection/introspection
        # failure, even when it interrupts statistics or a later build phase.
        return classify(exc.source_error, phase="introspect", activity=activity)

    phase = phase or ""
    # 具体错误不随主文案简化或截断；只在展示处限制可见长度。
    exception = " | ".join(
        public_error(e, max_chars=len(str(e)) + len(type(e).__name__) + 10)
        for e in _chain(exc)
    )
    text = _text(exc)
    names = _names(exc)
    # 历史行只剩脱敏字符串时，已保存的类型名仍能参与同一套分类。
    names.update(re.findall(r"\b([A-Za-z_]\w*(?:Error|Cancelled)|Unprocessable)\s*:", text))
    chain = _chain(exc)
    if limited := next((e for e in chain if isinstance(e, EsError) and e.request_size_setting and e.diagnostic), None):
        return _es_connection_diagnostic("source_request_size", limited.diagnostic, limited.index)
    if peer_closed := next((e for e in chain if isinstance(e, EsPlaintextPeerClosed)), None):
        return _es_connection_diagnostic("source_plaintext_rejected", str(peer_closed), None)
    if sql_network_error := next((e for e in chain if isinstance(e, EsSqlProbeNetworkError)), None):
        code = "source_connect_timeout" if sql_network_error.timed_out else "source_unreachable"
        return _es_connection_diagnostic(code, sql_network_error.diagnostic, None)
    index_scope = next((e for e in chain if isinstance(e, IndexScopeError)), None)
    if index_scope is not None:
        reason = redact(str(index_scope))
        return Failure(code="source_scope", category="source_query", message="白名单里没有可查询的 Elasticsearch 索引。",
                       hint=_HINTS["source_scope"], target=None, exception=reason, display_exception=reason)
    code: str
    target: str | None = None
    capacity_error = next((e for e in _chain(exc) if isinstance(e, IdentifierCapacityError)), None)
    scope_error = next((e for e in chain if isinstance(e, AllTablesFailed)), None)

    if isinstance(exc, BuildCancelled) or "BuildCancelled" in names:
        code = "cancelled"
    elif capacity_error is not None:
        code = "identifier_too_long"
    elif re.search(r"(?i)ShortText.*exceeds.*255", text):
        code = "internal"
    elif names & {"Unprocessable", "EngineError", "ValidationError"} and re.search(r"请先.{0,15}(?:配置|设置)(?:并激活)?(?:默认)?(?:对话|检索)模型", text):
        code = "model_missing"
    elif any(isinstance(e, AllowlistError) for e in _chain(exc)) or "AllowlistError:" in text or "没有匹配到任何表" in text or re.search(r"表范围第\s*\d+\s*行", text):
        if _allowlist_line(exc, text) is not None or re.search(r"表范围第\s*\d+\s*行", text):
            code = "allowlist_invalid"
        else:
            code = "source_database" if _DATABASE.search(text) else ("no_tables" if "没有匹配到任何表" in text else "allowlist_invalid")
    elif isinstance(exc, ConversionDeferred):
        code = "chat_failed"
    elif isinstance(exc, ProfileDeferred):
        code = "profile_failed"
    elif isinstance(exc, EngineError):
        code = exc.code if exc.code in {"schema_changed_while_paused", "restart"} else (
            "model_missing" if exc.code in {"embedding_missing", "chat_model_missing"} else "internal")
    elif any(isinstance(e, EmbeddingRequestError) for e in _chain(exc)) or "EmbeddingRequestError" in names:
        code = "embedding_dimension" if "维向量" in text else "embedding_failed"
    elif (any(isinstance(e, ChatRequestError) for e in _chain(exc)) or "ChatRequestError" in names) and not re.search(r"整理(?:描述|表和字段说明)失败", text):
        # 整理描述自己包了一层「整理描述失败（表名）」，仍归 profile_failed，带上是哪张表
        code = "chat_failed"
    elif any(isinstance(e, AuthRequired) for e in _chain(exc)):
        code = "source_auth_required"
    elif _no_fields_error(exc) is not None or (_NO_FIELDS_MARK in text and not any(isinstance(e, IntrospectError) for e in _chain(exc))):
        # 活的异常按第一张失败表的类型判断（汇总消息里别的表的原因不算）；只剩文字的历史记录才认这句话
        code = "source_no_fields"
    elif scope_error is not None:
        code = _scope_code(text, scope_error)
    elif any(isinstance(e, StepFailure) for e in _chain(exc)):
        step = next(e for e in _chain(exc) if isinstance(e, StepFailure))
        native = driver_error_kind(step.cause)
        timeout = native == "timeout" or native is None and (
            isinstance(step.cause, TimeoutError) or _TIMEOUT.search(without_driver_labels(text)) or _names(step.cause) & _TIMEOUT_NAMES
        )
        if step.step == "tls" and isinstance(step.cause, EsTlsHandshakeError):
            code = "source_tls"
        elif step.step in {"tcp", "tls", "handshake", "session"} and timeout:
            code = "source_connect_timeout"
        elif step.step == "handshake":
            # 登录步骤也可能没有收到响应；只有明确的认证拒绝才说明账号密码有误。
            if "AuthRejected" in _names(step.cause) or re.search(r"\bHTTP\s+401\b|invalid credentials|unauthorized", text, re.I):
                code = "source_auth"
            else:
                code = _source_code(text, phase="connect", error=step.cause)
        elif step.step == "scope":
            code = _scope_code(text, step.cause)
        else:
            code = {"ticket": "kerberos_ticket", "discover": "source_discover", "tls": "source_tls"}.get(step.step) or (
                _sql_step_code(exc) if step.step == "sql" else _source_code(text, phase="connect", error=step.cause))
    elif "KerberosError" in names:
        code = "kerberos_ticket"
    elif _workspace_origin(exc):
        # Chroma 的 InternalError 不是源库的 DBAPI InternalError；包装异常也保留该来源。
        code = "workspace_write"
    elif any(isinstance(e, DatabaseOpenError) for e in _chain(exc)) or "DatabaseOpenError" in names:
        code = _source_code(text, phase="connect", error=exc)
        if code == "source_timeout" or (code == "source_unreachable" and names & _TIMEOUT_NAMES):
            code = "source_connect_timeout"
    elif any(isinstance(e, IntrospectError) for e in _chain(exc)) or "IntrospectError" in names:
        code = _source_code(text, phase=phase or "introspect", error=exc)
        target = activity
    elif names & ({"OperationalError", "DBAPIError", "DatabaseError", "InterfaceError", "ProgrammingError", "InternalError"} | error_names()):
        code = _source_code(text, phase=phase, error=exc)
        target = activity
    elif isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ENOSPC:
        code = "disk_full"
    elif isinstance(exc, ValueError) or "ValueError" in names:
        if re.search(r"整理(?:描述|表和字段说明)失败", text):
            code = "profile_failed"
            match = re.search(r"整理描述失败（(.+?)）|整理表和字段说明失败[^（]*（(.+?)：", text)
            target = next((group for group in match.groups() if group), None) if match else None
        elif "向量维度" in text or "维度不符" in text:
            code = "embedding_dimension"
        elif "生成向量失败" in text or "向量" in text:
            code = "embedding_failed"
        else:
            code = _material_code(text) or ("workspace_write" if phase in {"write", "verify", "publish"} else "internal")
    elif isinstance(exc, RuntimeError):
        if "规则回读数量不一致" in text:
            code = "verify_mismatch"
        elif phase in {"write", "verify", "publish", "import_rules"}:
            code = "workspace_write"
        elif phase in {"introspect", "statistics"}:
            code = _source_code(text, phase=phase, error=exc)
            target = activity
        else:
            code = "internal"
    elif isinstance(exc, TimeoutError) or names & _TIMEOUT_NAMES:
        code = "chat_failed" if phase in {"convert", "profile"} else "embedding_failed" if phase in {"embedding", "import_rules"} else "source_connect_timeout" if phase == "connect" else "source_timeout"
        target = activity
    elif names & {"ConnectError", "ConnectionError", "NetworkError", "ReadError", "WriteError", "RemoteProtocolError"}:
        code = "chat_failed" if phase in {"convert", "profile"} else "embedding_failed" if phase in {"embedding", "import_rules"} else "source_unreachable"
    elif isinstance(exc, OSError):
        code = "workspace_write" if phase in {"write", "verify", "publish", "import_rules"} else "source_unreachable"
    else:
        code = "internal"

    if code == "kerberos_ticket":
        from ..hb.database.net.kerberos import gss_reason

        # 认不出的原因（REALM、加密类型、keytab 缺失…）留在通用的 kerberos_ticket
        reason = gss_reason(text)
        code = ("kerberos_clock_skew" if reason == "clock_skew" else "kerberos_kdc_unreachable" if reason == "kdc_unreachable"
                else "kerberos_service_missing" if reason == "service_missing" else "kerberos_preauth" if reason == "preauth"
                else "kerberos_client_missing" if reason == "client_missing" else "kerberos_ticket")
    if plaintext and code in {"source_unreachable", "internal"} and _PEER_CLOSED.search(text):
        code = "source_plaintext_rejected"
    if code in {"source_timeout", "source_error", "source_permission"} and target is None:
        target = activity
    # 阶段/活动/SQL 摘要不是表名，不把它们重复显示为「对象」。
    target = _concrete_target(target)
    message = _MESSAGES.get(code, "已取消")
    if code == "source_auth_required":
        required = next(e for e in _chain(exc) if isinstance(e, AuthRequired))
        if required.accepted_methods:
            message = "Elasticsearch 服务器要求认证，当前选择了无认证；服务端接受的认证方式：" + "、".join(required.accepted_methods) + "。"
    if code == "identifier_too_long":
        message = redact(str(capacity_error))
    if code == "allowlist_invalid" and (line := _allowlist_line(exc, text)) is not None:
        message = f"「允许查询的表」里有一行写法不对：{line}"
    hint = _HINTS.get(code)
    if code == "source_tls":
        tls_errors = (*chain, *(error.cause for error in chain if isinstance(error, StepFailure)))
        if tls_error := next((e for e in tls_errors if isinstance(e, EsTlsHandshakeError)), None):
            message = exception = tls_error.diagnostic
            hint = tls_error.hint
    if code in {"source_auth", "source_permission"}:
        from ..hb.database.elasticsearch.errors import EsAuthRejected, EsPermissionDenied

        rejection = next((error for error in driver_errors(exc) if isinstance(error, (EsAuthRejected, EsPermissionDenied))), None)
        if rejection is not None:
            return _es_connection_diagnostic(code, str(rejection), target)
    if code == "source_auth":
        from ..hb.database.elasticsearch.auth import BasicAuthBlocked

        # StepFailure carries its original exception in `cause` even before
        # being raised; do not require Python's `raise ... from` linkage to
        # retain the typed local stop. Other classifications keep their chain.
        auth_causes = [error.cause for error in chain if isinstance(error, StepFailure)]
        basic_stop = next((error for error in [*chain, *auth_causes] if isinstance(error, BasicAuthBlocked)), None)
        if basic_stop is not None:
            # A local account-lock stop has actionable instructions; retain
            # them in the primary UI fields, not only the expanded exception.
            message = redact(str(basic_stop))
            hint = basic_stop.admin_hint or ("更正密码后仍被拒绝，已停止继续尝试；请管理员确认账号状态并处理，不要反复测试。"
                    if basic_stop.correction_exhausted else
                    "先请管理员确认账号未锁定及密码格式，再通过「修改连接」明确更正密码并保存；相同的已拒绝密码不会重发。")
    if code == "source_no_fields":
        message, hint = _no_fields_copy(exc, text, message, hint)
    if code in {"allowlist_invalid", "no_tables"} and (style_hint := _allowlist_hint(exc, text)):
        hint = style_hint
    if code == "source_database":
        if "数据库文件不存在" in text:
            message = "找不到这个数据库文件。"
            hint = "核对数据库文件是否存在，以及服务是否能读取它。"
        elif database := _database_name(text):
            message = f"数据库里没有「{database}」这个库，或者这个账号看不到它。"
    details = None
    if scope_error is not None:
        # The structure event retains the typed diagnostic. Its public reason is already actionable text.
        details = {"skipped_objects": [
            {"name": name, "reason": reason.removeprefix("NoReadableFields: ")}
            for name, reason in scope_error.skipped
        ]}
    return Failure(code=code, category=_CATEGORY.get(code, "internal"), message=message, hint=hint, target=target,
                   exception=exception, display_exception=display_exception(exception), details=details)


def _no_fields_copy(exc: BaseException, text: str, message: str, hint: str | None) -> tuple[str, str | None]:
    """读不到字段：单张表用它自己的原因；范围里全部表都这样时说匹配了几张。历史记录只剩文字时用固定文案。"""
    from ..sources.introspect import AllTablesFailed

    error = _no_fields_error(exc)
    if error is None:
        return message, hint
    detail = redact(str(error))
    hint = getattr(error, "hint", None) or hint
    summary = next((e for e in _chain(exc) if isinstance(e, AllTablesFailed)), None)
    if summary is not None and summary.total > 1:
        if summary.no_fields == summary.total:
            return f"匹配到 {summary.total} 张表，全部读不到任何字段：可能是空索引，或者账号没有读取字段的权限。", hint
        return f"匹配到 {summary.total} 张表，结构全部读取失败，其中 {summary.no_fields} 张读不到任何字段：可能是空索引，或者账号没有读取字段的权限。", hint
    return detail, hint
