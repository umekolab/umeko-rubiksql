"""对话模型与检索模型的配置（engine.db）、连通测试、客户端构造。"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable

from ..errors import Conflict, NotFound, Unprocessable, ValidationError
from ..concurrency.pools import save_in_pool
from ..admin_diagnosis import configure_test, observed_test
from ..hb.chat_wire import ChatWire
from ..hb.embedding_wire import EmbeddingWire
from ..hb.llm import ChatClient, EmbeddingClient, LLMSpec
from ..ids import new_id
from ..settings import Settings
from ..sources.redact import public_error, redact
from ..storage import Database, Secrets
from ..storage.db import now_iso


def _check_url(url: str) -> str:
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValidationError("请填写完整的服务地址，以 http:// 或 https:// 开头，并保留服务要求的路径（例如 /v1）")
    return url


def _wire_json(row: Any) -> Any:
    """库里存的调用格式 JSON；列不存在、为空或不是 JSON 都当没有。"""
    try:
        text = row["wire_json"]
    except (IndexError, KeyError):
        return None
    try:
        return json.loads(text) if text else None
    except json.JSONDecodeError:
        return None


def _wire(row: Any) -> EmbeddingWire | None:
    return EmbeddingWire.from_json(_wire_json(row))


def _chat_wire(row: Any) -> ChatWire | None:
    return ChatWire.from_json(_wire_json(row))


def _check_extra(text: str | dict | None) -> str:
    if text is None or text == "" or text == {}:
        return ""
    if isinstance(text, dict):
        return json.dumps(text, ensure_ascii=False)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError("附加请求参数的 JSON 格式不正确。请检查双引号、逗号和大括号；不需要附加参数时可清空此项") from exc
    if not isinstance(value, dict):
        raise ValidationError("附加请求参数必须是用 { } 包裹的 JSON 对象，不能填写数组、数字或 null；不需要时可留空")
    return json.dumps(value, ensure_ascii=False)


def _context_window(value: Any) -> int | None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValidationError("上下文长度上限必须是正整数；不需要时可留空")
    return value


EMBEDDING_PROBE_TEXTS = ("你好，世界", "The quick brown fox jumps over the lazy dog.", "数据库查询与数据分析")


def _configuration_write(method):
    """Serialize validated configuration changes, including compatibility probes."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._config_lock:
            return method(self, *args, **kwargs)
    return wrapped


@dataclass
class ChatModel:
    id: str
    name: str
    model: str
    base_url: str
    has_api_key: bool
    extra_body: dict[str, Any] | None
    is_default: bool
    created_at: str
    updated_at: str
    #: 测试 / 首次调用选出的调用格式；None 表示还没探测过
    wire: ChatWire | None = None
    fallback_enabled: bool = False
    fallback_ids: list[str] = field(default_factory=list)
    context_window_tokens: int | None = None

    def public(self) -> dict[str, Any]:
        out = self.__dict__.copy()
        out["wire"] = self.wire.to_json() if self.wire else None
        out["wire_label"] = self.wire.label() if self.wire else None
        return out


@dataclass
class EmbeddingModel:
    id: str
    name: str
    model: str
    base_url: str
    has_api_key: bool
    dimension: int
    is_active: bool
    created_at: str
    updated_at: str
    #: 测试 / 首次调用选出的调用格式；None 表示还没探测过
    wire: EmbeddingWire | None = None
    fallback_enabled: bool = False
    fallback_ids: list[str] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        out = self.__dict__.copy()
        out["wire"] = self.wire.to_json() if self.wire else None
        out["wire_label"] = self.wire.label() if self.wire else None
        return out


class ModelService:
    def __init__(self, db: Database, secrets: Secrets, settings: Settings, *, workspaces=None) -> None:
        self.db = db
        self.secrets = secrets
        self.settings = settings
        self._workspaces = workspaces
        self._chat_clients: dict[tuple[str, str], ChatClient] = {}
        self._embed_clients: dict[tuple[str, str], EmbeddingClient] = {}
        self._lock = threading.Lock()
        self._config_lock = threading.RLock()
        from .fallback import CooldownRegistry
        self._fallback_cooldown = CooldownRegistry()
        #: 测试钩子：HB mock gateway 的 mock_chat / mock_embed 可调用（仅 llm_gateway=mock 时生效）
        self._mock: dict[str, Any] = {}

    def _fallback_fields(self, table: str, model_id: str, enabled: Any, ids: Any) -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise ValidationError("备用模型开关必须是布尔值")
        if not isinstance(ids, list) or len(ids) > 3 or any(not isinstance(item, str) or not item for item in ids):
            raise ValidationError("备用模型必须是列表，最多选择 3 个")
        if model_id in ids or len(set(ids)) != len(ids):
            raise ValidationError("备用模型不能包含自身或重复模型")
        for candidate_id in ids:
            if self.db.one(f"SELECT id FROM {table} WHERE id = ?", (candidate_id,)) is None:
                raise ValidationError("备用模型不存在，或与主模型类型不同")
        return {"fallback_enabled": int(enabled), "fallback_ids_json": json.dumps(ids)}

    def _remove_fallback_references(self, cur, table: str, model_id: str) -> None:
        for row in cur.execute(f"SELECT id, fallback_ids_json FROM {table}").fetchall():
            ids = json.loads(row["fallback_ids_json"])
            if model_id in ids:
                cur.execute(f"UPDATE {table} SET fallback_ids_json = ?, updated_at = ? WHERE id = ?",
                            (json.dumps([item for item in ids if item != model_id]), now_iso(), row["id"]))

    def _check_embedding_compatibility(self, primary: dict[str, Any], fallback: dict[str, Any]) -> None:
        from .fallback import failure_reason

        def incompatible(detail: str) -> ValidationError:
            return ValidationError(f"「{fallback['name']}」和当前的检索模型不是同一个模型：用同样几句话测试，两边结果不一致。备用检索模型只能是同一个模型的另一个服务地址；要换成别的检索模型，需要用新模型重建所有知识库。（测试结果：{detail}）")

        def reason(exc: BaseException) -> str:
            # Reuse transport classification; public wording never includes exception text.
            classified = failure_reason(exc)
            current, seen = exc, set()
            while current is not None and id(current) not in seen:
                seen.add(id(current))
                status = getattr(current, "status_code", None)
                if isinstance(status, int):
                    explanation = ({401: "密钥无效或没有权限", 403: "密钥无效或没有权限",
                                    404: "地址或模型名不对", 429: "请求太频繁"}.get(status)
                                   or ("服务出错" if 500 <= status < 600 else None))
                    return f"HTTP {status}：{explanation}" if explanation else "未知错误"
                if getattr(current, "kind", None) == "not_vector":
                    return "返回内容不是向量"
                current = current.__cause__ or current.__context__
            return {"请求超时": "请求超时", "网络连接失败": "连接被拒绝或地址不可达"}.get(classified, "未知错误")

        if int(primary["dimension"]) != int(fallback["dimension"]):
            raise incompatible(f"维度 {fallback['dimension']}≠{primary['dimension']}")
        clients = []
        config = primary
        try:
            vectors = []
            for config in (primary, fallback):
                key = self.secrets.decrypt(config["api_key_enc"]) if config.get("api_key_enc") else ""
                spec = LLMSpec(model=config["model"], base_url=config["base_url"], api_key=key,
                               timeout_s=self.settings.llm_timeout_s, gateway=self.settings.llm_gateway,
                               http_proxy=self.settings.http_proxy, http_keepalive=self.settings.model_http_keepalive, http_keepalive_idle_s=self.settings.model_http_idle_s, mock=self._mock_options())
                # Fresh raw clients deliberately bypass configured fallback and do not persist discovery results.
                client = EmbeddingClient(spec, int(config["dimension"]), wire=_wire(config))
                clients.append(client)
                if client.wire is None:
                    found = client.discover()
                    if found.wire is None:
                        if found.actual_dimension is not None:
                            detail = (f"维度 {found.actual_dimension}≠{primary['dimension']}" if config is fallback else
                                      f"维度 {fallback['dimension']}≠{found.actual_dimension}")
                            raise incompatible(detail)
                        raise found.cause() or RuntimeError()
                try:
                    vectors.append([client.embed(text) for text in EMBEDDING_PROBE_TEXTS])
                except Exception as exc:
                    if getattr(exc, "kind", None) == "dimension":
                        actual = exc.actual_dimension
                        detail = (f"维度 {actual}≠{primary['dimension']}" if config is fallback else
                                  f"维度 {fallback['dimension']}≠{actual}")
                        raise incompatible(detail) from exc
                    if getattr(exc, "kind", None) == "invalid_numbers":
                        raise incompatible("返回的数字无效") from exc
                    raise
            for left, right in zip(*vectors, strict=True):
                if len(left) != int(primary["dimension"]) or len(right) != len(left):
                    raise incompatible(f"维度 {len(right)}≠{len(left)}" if len(right) != len(left) else f"维度 {len(right)}≠{primary['dimension']}")
                if any(not math.isfinite(value) for value in (*left, *right)):
                    raise incompatible("返回的数字无效")
                norm = math.sqrt(sum(value * value for value in left)) * math.sqrt(sum(value * value for value in right))
                if not norm or not math.isfinite(norm):
                    raise incompatible("返回的数字无效")
                cosine = sum(a * b for a, b in zip(left, right, strict=True)) / norm
                if not math.isfinite(cosine):
                    raise incompatible("返回的数字无效")
                if cosine < 0.99:
                    raise incompatible(f"相似度 {cosine:.2f}，需要 0.99 以上")
        except ValidationError:
            raise
        except Exception as exc:
            from .endpoint_evidence import primary_unavailable
            if config is primary and primary["model"] == fallback["model"] and primary_unavailable(exc):
                self._check_saved_embedding(primary, fallback)
                return
            # Never expose provider exceptions: they can contain credentials or request details.
            if getattr(exc, "kind", None) == "invalid_numbers":
                raise incompatible("返回的数字无效") from exc
            raise ValidationError(f"没能连上「{config['name']}」，无法检查它和当前检索模型是否一致：{reason(exc)}。请先在这个模型上点「测试」确认能连通。") from exc
        finally:
            for client in clients:
                client.close()

    def _check_saved_embedding(self, primary: dict[str, Any], proposed: dict[str, Any]) -> None:
        """Validate only the new endpoint against real, currently saved vectors."""
        from .endpoint_evidence import cosine_matches, rebuild_required, saved_samples
        from ..knowledge.versions import WorkspaceCache

        if primary["model"] != proposed["model"] or int(primary["dimension"]) != int(proposed["dimension"]):
            raise rebuild_required("模型名或向量维度发生了变化")
        if self._workspaces is None:
            self._workspaces = WorkspaceCache(self.settings.knowledge_dir,
                capacity=self.settings.knowledge_cache_capacity,
                budget_bytes=self.settings.knowledge_cache_budget_bytes, idle_s=self.settings.knowledge_cache_idle_s)
        samples = saved_samples(self.db, self._workspaces, primary)
        key = self.secrets.decrypt(proposed["api_key_enc"]) if proposed.get("api_key_enc") else ""
        spec = LLMSpec(model=proposed["model"], base_url=proposed["base_url"], api_key=key,
                       timeout_s=self.settings.llm_timeout_s, gateway=self.settings.llm_gateway,
                       http_proxy=self.settings.http_proxy, http_keepalive=self.settings.model_http_keepalive,
                       http_keepalive_idle_s=self.settings.model_http_idle_s, mock=self._mock_options())
        client = EmbeddingClient(spec, int(proposed["dimension"]), wire=_wire(proposed))
        try:
            for text, stored in samples:
                if not cosine_matches(stored, client.embed(text), int(primary["dimension"])):
                    raise rebuild_required("新地址返回的向量与现有知识库不一致（相似度须达到 0.99）")
        except ValidationError:
            raise
        except Exception as exc:
            raise rebuild_required("新地址未能返回可比较的有效向量，请检查新地址与密钥") from exc
        finally:
            client.close()

    def _validate_embedding_links(self, proposed: dict[str, Any], *, incoming: bool) -> None:
        for candidate_id in json.loads(proposed["fallback_ids_json"]):
            candidate = self.db.one("SELECT * FROM embedding_models WHERE id = ?", (candidate_id,))
            self._check_embedding_compatibility(proposed, dict(candidate))
        if incoming:
            for row in self.db.query("SELECT * FROM embedding_models"):
                if row["id"] != proposed["id"] and proposed["id"] in json.loads(row["fallback_ids_json"]):
                    self._check_embedding_compatibility(dict(row), proposed)

    # ---------- 对话模型 ----------
    def _chat_row(self, row) -> ChatModel:
        return ChatModel(
            id=row["id"], name=row["name"], model=row["model"], base_url=row["base_url"], has_api_key=bool(row["api_key_enc"]),
            extra_body=json.loads(row["extra_body_json"]) if row["extra_body_json"] else None,
            is_default=bool(row["is_default"]), created_at=row["created_at"], updated_at=row["updated_at"], wire=_chat_wire(row),
            fallback_enabled=bool(row["fallback_enabled"]), fallback_ids=json.loads(row["fallback_ids_json"]),
            context_window_tokens=row["context_window_tokens"],
        )

    def list_chat(self) -> list[ChatModel]:
        return [self._chat_row(r) for r in self.db.query("SELECT * FROM chat_models ORDER BY is_default DESC, created_at")]

    def get_chat(self, model_id: str) -> ChatModel:
        row = self.db.one("SELECT * FROM chat_models WHERE id = ?", (model_id,))
        if row is None:
            raise NotFound("对话模型不存在")
        return self._chat_row(row)

    def default_chat(self) -> ChatModel | None:
        row = self.db.one("SELECT * FROM chat_models WHERE is_default = 1")
        return self._chat_row(row) if row else None

    @_configuration_write
    def create_chat(self, *, name: str, model: str, base_url: str, api_key: str | None, extra_body: Any = None, fallback_enabled: bool = False, fallback_ids: list[str] | None = None, context_window_tokens: int | None = None) -> ChatModel:
        if not name.strip():
            raise ValidationError("请填写模型的显示名称，方便在列表中选择")
        if not model.strip():
            raise ValidationError("请填写模型名，使用模型服务提供的准确名称")
        now = now_iso()
        model_id = new_id()
        fallback = self._fallback_fields("chat_models", model_id, fallback_enabled, fallback_ids if fallback_ids is not None else [])
        with self.db.tx() as cur:
            count = cur.execute("SELECT count(*) FROM chat_models").fetchone()[0]
            cur.execute(
                "INSERT INTO chat_models(id,name,model,base_url,api_key_enc,extra_body_json,is_default,created_at,updated_at,fallback_enabled,fallback_ids_json,context_window_tokens) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (model_id, name.strip(), model.strip(), _check_url(base_url), self.secrets.encrypt(api_key) if api_key else None,
                 _check_extra(extra_body), 1 if count == 0 else 0, now, now, fallback["fallback_enabled"], fallback["fallback_ids_json"], _context_window(context_window_tokens)),
            )
        return self.get_chat(model_id)

    @_configuration_write
    def update_chat(self, model_id: str, patch: dict[str, Any]) -> ChatModel:
        current = self.db.one("SELECT * FROM chat_models WHERE id = ?", (model_id,))
        if current is None:
            raise NotFound("对话模型不存在")
        fields: dict[str, Any] = {}
        if "name" in patch:
            if not str(patch["name"]).strip():
                raise ValidationError("请填写模型的显示名称，方便在列表中选择")
            fields["name"] = str(patch["name"]).strip()
        if "model" in patch:
            if not str(patch["model"]).strip():
                raise ValidationError("请填写模型名，使用模型服务提供的准确名称")
            fields["model"] = str(patch["model"]).strip()
        if "base_url" in patch:
            fields["base_url"] = _check_url(patch["base_url"])
        if "extra_body" in patch:
            fields["extra_body_json"] = _check_extra(patch["extra_body"])
        if "context_window_tokens" in patch:
            fields["context_window_tokens"] = _context_window(patch["context_window_tokens"])
        if "api_key" in patch and patch["api_key"] is not None:
            fields["api_key_enc"] = self.secrets.encrypt(patch["api_key"]) if patch["api_key"] else None
        if any(key in fields and fields[key] != current[key] for key in ("model", "base_url", "extra_body_json")):
            # 端点、模型或附加参数变了，旧的调用格式不再可信：下次测试或调用时重新探测
            fields["wire_json"] = None
        if "fallback_enabled" in patch or "fallback_ids" in patch:
            fields.update(self._fallback_fields("chat_models", model_id,
                          patch.get("fallback_enabled", bool(current["fallback_enabled"])),
                          patch.get("fallback_ids", json.loads(current["fallback_ids_json"]))))
        if fields:
            fields["updated_at"] = now_iso()
            sets = ", ".join(f"{k} = ?" for k in fields)
            self.db.execute(f"UPDATE chat_models SET {sets} WHERE id = ?", (*fields.values(), model_id))
        with self._lock:
            self._chat_clients = {k: v for k, v in self._chat_clients.items() if k[0] != model_id}
        return self.get_chat(model_id)

    @_configuration_write
    def delete_chat(self, model_id: str) -> None:
        current = self.get_chat(model_id)
        if current.is_default:
            raise Conflict("默认模型不能删除，请先把默认切换到其他模型")
        with self.db.tx() as cur:
            self._remove_fallback_references(cur, "chat_models", model_id)
            cur.execute("DELETE FROM chat_models WHERE id = ?", (model_id,))

    def set_default_chat(self, model_id: str) -> ChatModel:
        self.get_chat(model_id)
        with self.db.tx() as cur:
            cur.execute("UPDATE chat_models SET is_default = 0")
            cur.execute("UPDATE chat_models SET is_default = 1, updated_at = ? WHERE id = ?", (now_iso(), model_id))
        return self.get_chat(model_id)

    def chat_spec(self, model_id: str | None, *, override: dict[str, Any] | None = None) -> LLMSpec:
        """得到可用于调用的 spec；override 用于「测试连接」时用未保存的字段。"""
        api_key = ""
        base: dict[str, Any] = {}
        if model_id:
            row = self.db.one("SELECT * FROM chat_models WHERE id = ?", (model_id,))
            if row is None:
                raise NotFound("对话模型不存在")
            base = {"model": row["model"], "base_url": row["base_url"], "extra_body": json.loads(row["extra_body_json"]) if row["extra_body_json"] else None}
            base["context_window_tokens"] = row["context_window_tokens"]
            api_key = self.secrets.decrypt(row["api_key_enc"]) if row["api_key_enc"] else ""
        if override:
            if "context_window_tokens" in override:
                base["context_window_tokens"] = _context_window(override["context_window_tokens"])
            for key in ("model", "base_url"):
                if override.get(key):
                    base[key] = override[key]
            if "extra_body" in override:
                text = _check_extra(override["extra_body"])
                base["extra_body"] = json.loads(text) if text else None
            if override.get("api_key"):
                api_key = override["api_key"]
        if not base.get("model") or not base.get("base_url"):
            raise ValidationError("请先填写服务地址和模型名")
        _check_url(base["base_url"])
        return LLMSpec(
            model=base["model"], base_url=base["base_url"], api_key=api_key, extra_body=base.get("extra_body"),
            admin_extra_body=base.get("extra_body") or {},
            context_window_tokens=base.get("context_window_tokens"),
            input_context_window_tokens=self.settings.model_context_window_tokens,
            timeout_s=self.settings.llm_timeout_s, gateway=self.settings.llm_gateway, http_proxy=self.settings.http_proxy, http_keepalive=self.settings.model_http_keepalive, http_keepalive_idle_s=self.settings.model_http_idle_s, mock=self._mock_options(),
        )

    def chat_client(self, model_id: str, *, configure_spec: Callable[[ChatClient], LLMSpec] | None = None) -> ChatClient:
        """Use configured fallback; optional request-only specs apply to each candidate."""
        from .fallback import ChatFallbackClient

        def client_factory(candidate: str) -> ChatClient:
            raw = self._raw_chat_client(candidate)
            if configure_spec is None:
                return raw
            # Discovery belongs to the saved configuration, even when this
            # request alone enables thinking or structured output.
            return ChatClient(configure_spec(raw), wire=raw.wire,
                              on_wire=lambda found: self._save_chat_wire(candidate, raw.spec, found))

        model = self.get_chat(model_id)
        if model.fallback_enabled and model.fallback_ids:
            client = ChatFallbackClient(model_id, model.fallback_ids, client_factory,
                                        names={item.id: item.name for item in self.list_chat()}, cooldown=self._fallback_cooldown)
            # This factory is already called at the service's sync/worker
            # boundary. Async spec/limiter reads must not lazily query the DB.
            client._client(model_id)
            client.context_window_tokens = model.context_window_tokens
            client.input_context_window_tokens = self.settings.model_context_window_tokens
            return client
        return client_factory(model_id)

    def _raw_chat_client(self, model_id: str) -> ChatClient:
        spec = self.chat_spec(model_id)
        row = self.db.one("SELECT wire_json FROM chat_models WHERE id = ?", (model_id,))
        wire = _chat_wire(row) if row else None
        # 调用格式也进缓存键：测试选出新格式后，下一次取客户端就换成新的
        key = (model_id, f"{spec.model}|{spec.base_url}|{json.dumps(wire.to_json() if wire else None)}")
        with self._lock:
            client = self._chat_clients.get(key)
            if client is None:
                client = ChatClient(spec, wire=wire, on_wire=lambda found: self._save_chat_wire(model_id, spec, found))
                self._chat_clients = {k: v for k, v in self._chat_clients.items() if k[0] != model_id}
                self._chat_clients[key] = client
            return client

    def _save_chat_wire(self, model_id: str, spec: LLMSpec, wire: ChatWire) -> None:
        """只在配置没被改过时落库：探测期间管理员改了地址 / 模型 / 附加参数，这个结果就作废。"""
        self.db.execute(
            "UPDATE chat_models SET wire_json = ? WHERE id = ? AND model = ? AND base_url = ? AND extra_body_json = ?",
            (json.dumps(wire.to_json()), model_id, spec.model, spec.base_url, _check_extra(spec.extra_body)),
        )

    def _prepare_chat_test(self, model_id, override):
        # Configuration, credentials and client initialization share one worker
        # boundary; the asynchronous discovery below retains its original loop.
        spec = self.chat_spec(model_id, override=override)
        configure_test(spec.base_url, secrets=(spec.api_key,), model=spec.model)
        saved = self.db.one("SELECT model, base_url, extra_body_json FROM chat_models WHERE id = ?", (model_id,)) if model_id else None
        persist = saved is not None and (saved["model"], saved["base_url"], saved["extra_body_json"]) == (spec.model, spec.base_url, _check_extra(spec.extra_body))
        client = ChatClient(spec, on_wire=(lambda found: self._save_chat_wire(str(model_id), spec, found)) if persist else None)
        return spec, client

    @observed_test("model")
    async def test_chat(self, model_id: str | None, override: dict[str, Any] | None) -> dict[str, Any]:
        """先试标准调用格式，不行再并行试其余格式；报告选中的格式与每种格式的结果。

        密钥不是前置条件：内网私有服务多数不鉴权，真正需要密钥的服务会以 401 说明问题。
        测的是已保存的地址 / 模型 / 附加参数（可临时换密钥）时，选中的格式直接落库。
        """
        empty: dict[str, Any] = {"wire": None, "wire_label": None, "attempts": []}
        try:
            spec, client = await save_in_pool(self._prepare_chat_test, model_id, override)
        except ValidationError as exc:
            return {"ok": False, "elapsed_ms": 0, "model": None, "supports_tools": False, "reports_usage": None, **empty, "error": exc.message}
        secrets = (spec.api_key,)
        try:
            found = await client.discover()
        except Exception as exc:  # noqa: BLE001
            from .public_errors import model_error_message
            return {"ok": False, "elapsed_ms": 0, "model": spec.model, "supports_tools": False, "reports_usage": None, **empty,
                    "error": model_error_message(exc, unknown_message=public_error(exc, secrets=secrets))}
        attempts = []
        for attempt in found.attempts:
            item = attempt.public()
            item["error"] = redact(item["error"], secrets) if item["error"] else None
            attempts.append(item)
        error = found.error()
        return {
            "ok": found.supports_tools, "elapsed_ms": found.elapsed_ms, "model": spec.model, "supports_tools": found.supports_tools,
            "reports_usage": found.reports_usage if found.wire is not None else None,
            "wire": found.wire.to_json() if found.wire else None, "wire_label": found.wire.label() if found.wire else None,
            "attempts": attempts, "error": redact(error, secrets) if error else None,
        }

    # ---------- 检索模型 ----------
    def _embed_row(self, row) -> EmbeddingModel:
        return EmbeddingModel(
            id=row["id"], name=row["name"], model=row["model"], base_url=row["base_url"], has_api_key=bool(row["api_key_enc"]),
            dimension=int(row["dimension"]), is_active=bool(row["is_active"]), created_at=row["created_at"], updated_at=row["updated_at"],
            wire=_wire(row),
            fallback_enabled=bool(row["fallback_enabled"]), fallback_ids=json.loads(row["fallback_ids_json"]),
        )

    def list_embeddings(self) -> list[EmbeddingModel]:
        return [self._embed_row(r) for r in self.db.query("SELECT * FROM embedding_models ORDER BY is_active DESC, created_at")]

    def get_embedding(self, model_id: str) -> EmbeddingModel:
        row = self.db.one("SELECT * FROM embedding_models WHERE id = ?", (model_id,))
        if row is None:
            raise NotFound("检索模型不存在")
        return self._embed_row(row)

    def active_embedding(self) -> EmbeddingModel | None:
        row = self.db.one("SELECT * FROM embedding_models WHERE is_active = 1")
        return self._embed_row(row) if row else None

    @_configuration_write
    def create_embedding(self, *, name: str, model: str, base_url: str, api_key: str | None, dimension: int,
                         copy_api_key_from: str | None = None, fallback_enabled: bool = False, fallback_ids: list[str] | None = None) -> EmbeddingModel:
        if not name.strip():
            raise ValidationError("请填写检索模型的显示名称，方便在列表中选择")
        if not model.strip():
            raise ValidationError("请填写模型名，使用模型服务提供的准确名称")
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValidationError("向量维度必须是大于 0 的整数")
        now = now_iso()
        model_id = new_id()
        api_key_enc = self.secrets.encrypt(api_key) if api_key else None
        if not api_key and copy_api_key_from:
            self.get_embedding(copy_api_key_from)
            api_key_enc = self.db.one("SELECT api_key_enc FROM embedding_models WHERE id = ?", (copy_api_key_from,))["api_key_enc"]
        fallback = self._fallback_fields("embedding_models", model_id, fallback_enabled, fallback_ids if fallback_ids is not None else [])
        proposed = {"id": model_id, "name": name.strip(), "model": model.strip(), "base_url": _check_url(base_url), "dimension": dimension,
                    "api_key_enc": api_key_enc, "wire_json": None, **fallback}
        self._validate_embedding_links(proposed, incoming=False)
        self.db.execute(
            "INSERT INTO embedding_models(id,name,model,base_url,api_key_enc,dimension,is_active,created_at,updated_at,fallback_enabled,fallback_ids_json) VALUES (?,?,?,?,?,?,0,?,?,?,?)",
            (model_id, name.strip(), proposed["model"], proposed["base_url"], proposed["api_key_enc"], dimension, now, now,
             fallback["fallback_enabled"], fallback["fallback_ids_json"]),
        )
        return self.get_embedding(model_id)

    @_configuration_write
    def update_embedding(self, model_id: str, patch: dict[str, Any]) -> EmbeddingModel:
        self.get_embedding(model_id)
        if "is_active" in patch:
            raise ValidationError("请用 activate 接口切换生效的检索模型")
        fields: dict[str, Any] = {}
        for key in ("name", "model"):
            if key in patch:
                if not str(patch[key]).strip():
                    raise ValidationError("显示名称与模型名不能为空")
                fields[key] = str(patch[key]).strip()
        if "base_url" in patch:
            fields["base_url"] = _check_url(patch["base_url"])
        if "dimension" in patch:
            if not isinstance(patch["dimension"], int) or patch["dimension"] <= 0:
                raise ValidationError("向量维度必须是大于 0 的整数")
            fields["dimension"] = patch["dimension"]
        if "api_key" in patch and patch["api_key"] is not None:
            fields["api_key_enc"] = self.secrets.encrypt(patch["api_key"]) if patch["api_key"] else None
        current = self.get_embedding(model_id)
        verify_endpoint = patch.get("verify_endpoint", False)
        if not isinstance(verify_endpoint, bool):
            raise ValidationError("替换服务地址的确认必须是布尔值")
        if any(key in fields and fields[key] != getattr(current, key) for key in ("model", "base_url", "dimension")):
            if current.is_active and not verify_endpoint:
                raise Conflict("生效中的检索模型不能直接修改模型名、服务地址或维度，请保存为候选模型后应用", code="active_embedding_edit")
            # 端点、模型或维度变了，旧的调用格式不再可信：下次测试或调用时重新探测
            fields["wire_json"] = None
        stored = dict(self.db.one("SELECT * FROM embedding_models WHERE id = ?", (model_id,)))
        if "fallback_enabled" in patch or "fallback_ids" in patch:
            fields.update(self._fallback_fields("embedding_models", model_id,
                          patch.get("fallback_enabled", bool(stored["fallback_enabled"])),
                          patch.get("fallback_ids", json.loads(stored["fallback_ids_json"]))))
        changed = any(key in fields and fields[key] != stored[key] for key in ("model", "base_url", "dimension", "api_key_enc"))
        # An active key edit can route to different weights even at the same URL.
        if current.is_active and "api_key_enc" in fields and not verify_endpoint:
            verify_endpoint = self.db.one(
                "SELECT 1 FROM sources s JOIN knowledge_versions k ON k.source_id=s.id "
                "AND k.version=s.active_version WHERE k.embedding_model_id=? LIMIT 1", (model_id,),
            ) is not None
        if verify_endpoint:
            # Validation precedes every field write; this path never probes the old address.
            if fields.get("fallback_ids_json", stored["fallback_ids_json"]) != stored["fallback_ids_json"]:
                raise ValidationError("直接替换服务时请保持备用模型列表不变；替换成功后再单独设置备用模型")
            fields["wire_json"] = None
            self._check_saved_embedding(stored, {**stored, **fields})
        elif changed or "fallback_enabled" in patch or "fallback_ids" in patch:
            self._validate_embedding_links({**stored, **fields}, incoming=changed)
        if fields:
            fields["updated_at"] = now_iso()
            sets = ", ".join(f"{k} = ?" for k in fields)
            self.db.execute(f"UPDATE embedding_models SET {sets} WHERE id = ?", (*fields.values(), model_id))
        with self._lock:
            self._embed_clients = {k: v for k, v in self._embed_clients.items() if k[0] != model_id}
        return self.get_embedding(model_id)

    @_configuration_write
    def delete_embedding(self, model_id: str) -> None:
        current = self.get_embedding(model_id)
        if current.is_active:
            raise Conflict("生效中的检索模型不能删除，请先应用其他检索模型")
        with self.db.tx() as cur:
            from ..jobs.dependencies import assert_embedding_deletable
            assert_embedding_deletable(self.db, model_id)
            self._remove_fallback_references(cur, "embedding_models", model_id)
            cur.execute("DELETE FROM embedding_models WHERE id = ?", (model_id,))

    def mark_active_embedding(self, model_id: str) -> EmbeddingModel:
        self.get_embedding(model_id)
        with self.db.tx() as cur:
            cur.execute("UPDATE embedding_models SET is_active = 0")
            cur.execute("UPDATE embedding_models SET is_active = 1, updated_at = ? WHERE id = ?", (now_iso(), model_id))
        return self.get_embedding(model_id)

    def embedding_spec(self, model_id: str | None, *, override: dict[str, Any] | None = None) -> tuple[LLMSpec, int]:
        api_key = ""
        base: dict[str, Any] = {}
        if model_id:
            row = self.db.one("SELECT * FROM embedding_models WHERE id = ?", (model_id,))
            if row is None:
                raise NotFound("检索模型不存在")
            base = {"model": row["model"], "base_url": row["base_url"], "dimension": int(row["dimension"])}
            api_key = self.secrets.decrypt(row["api_key_enc"]) if row["api_key_enc"] else ""
        if override:
            for key in ("model", "base_url", "dimension"):
                if override.get(key) not in (None, ""):
                    base[key] = override[key]
            if override.get("api_key"):
                api_key = override["api_key"]
        if not base.get("model") or not base.get("base_url"):
            raise ValidationError("请先填写服务地址和模型名")
        dimension = base.get("dimension")
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValidationError("向量维度必须是大于 0 的整数")
        _check_url(base["base_url"])
        spec = LLMSpec(model=base["model"], base_url=base["base_url"], api_key=api_key, timeout_s=self.settings.llm_timeout_s,
                       gateway=self.settings.llm_gateway, http_proxy=self.settings.http_proxy, http_keepalive=self.settings.model_http_keepalive, http_keepalive_idle_s=self.settings.model_http_idle_s, mock=self._mock_options())
        return spec, dimension

    def embedding_client(self, model_id: str, *, isolated: bool = False) -> EmbeddingClient:
        from .fallback import EmbeddingFallbackClient
        model = self.get_embedding(model_id)
        if model.fallback_enabled and model.fallback_ids:
            client = EmbeddingFallbackClient(model_id, model.fallback_ids,
                                           lambda candidate: self._raw_embedding_client(candidate, isolated=isolated),
                                           names={item.id: item.name for item in self.list_embeddings()}, cooldown=self._fallback_cooldown)
            client._client(model_id)
            return client
        return self._raw_embedding_client(model_id, isolated=isolated)

    def _raw_embedding_client(self, model_id: str, *, isolated: bool = False) -> EmbeddingClient:
        spec, dimension = self.embedding_spec(model_id)
        row = self.db.one("SELECT wire_json FROM embedding_models WHERE id = ?", (model_id,))
        wire = _wire(row) if row else None
        # Build pause is job-owned. Queries against the active knowledge version
        # must keep using the shared client without inheriting that pause flag.
        if isolated:
            return EmbeddingClient(spec, dimension, wire=wire,
                on_wire=lambda found: self._save_wire(model_id, spec, dimension, found),
                batch_size=self.settings.embed_batch_size, max_workers=self.settings.embed_max_workers)
        # 调用格式也进缓存键：测试选出新格式后，下一次取客户端就换成新的
        key = (model_id, f"{spec.model}|{spec.base_url}|{dimension}|{json.dumps(wire.to_json() if wire else None)}")
        with self._lock:
            client = self._embed_clients.get(key)
            if client is None:
                client = EmbeddingClient(spec, dimension, wire=wire, on_wire=lambda found: self._save_wire(model_id, spec, dimension, found),
                                         batch_size=self.settings.embed_batch_size, max_workers=self.settings.embed_max_workers)
                self._embed_clients = {k: v for k, v in self._embed_clients.items() if k[0] != model_id}
                self._embed_clients[key] = client
            return client

    def _save_wire(self, model_id: str, spec: LLMSpec, dimension: int, wire: EmbeddingWire) -> None:
        """只在配置没被改过时落库：探测期间管理员改了地址 / 模型 / 维度，这个结果就作废。"""
        self.db.execute(
            "UPDATE embedding_models SET wire_json = ? WHERE id = ? AND model = ? AND base_url = ? AND dimension = ?",
            (json.dumps(wire.to_json()), model_id, spec.model, spec.base_url, dimension),
        )

    @observed_test("embedding")
    def test_embedding(self, model_id: str | None, override: dict[str, Any] | None) -> dict[str, Any]:
        """并行试各种调用格式，报告选中的格式与每种格式的结果。测的是已保存的地址 / 模型 / 维度（可临时换密钥）时，选中的格式直接落库。"""
        try:
            spec, dimension = self.embedding_spec(model_id, override=override)
        except ValidationError as exc:
            return {"ok": False, "elapsed_ms": 0, "requested_dimension": None, "actual_dimension": None, "wire": None, "wire_label": None, "attempts": [], "error": exc.message}
        configure_test(spec.base_url, secrets=(spec.api_key,), expected_dimension=dimension, model=spec.model)
        saved = self.db.one("SELECT model, base_url, dimension FROM embedding_models WHERE id = ?", (model_id,)) if model_id else None
        persist = saved is not None and (saved["model"], saved["base_url"], int(saved["dimension"])) == (spec.model, spec.base_url, dimension)
        client = EmbeddingClient(spec, dimension, on_wire=(lambda found: self._save_wire(str(model_id), spec, dimension, found)) if persist else None)
        secrets = (spec.api_key,)
        try:
            found = client.discover()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "elapsed_ms": 0, "requested_dimension": dimension, "actual_dimension": None, "wire": None, "wire_label": None, "attempts": [],
                    "error": public_error(exc, secrets=secrets)}
        finally:
            client.close()
        attempts = []
        for attempt in found.attempts:
            item = attempt.public()
            item["error"] = redact(item["error"], secrets) if item["error"] else None
            attempts.append(item)
        error = found.error()
        return {
            "ok": found.wire is not None, "elapsed_ms": found.elapsed_ms, "requested_dimension": dimension, "actual_dimension": found.actual_dimension,
            "wire": found.wire.to_json() if found.wire else None, "wire_label": found.wire.label() if found.wire else None,
            "attempts": attempts, "error": redact(error, secrets) if error else None,
        }

    def require_active_embedding_client(self) -> tuple[EmbeddingModel, EmbeddingClient]:
        active = self.active_embedding()
        if active is None:
            raise Unprocessable("尚未配置检索模型，请先在「模型 → 检索模型」里添加并应用", code="embedding_missing")
        return active, self.embedding_client(active.id)

    # ---------- 测试钩子 ----------
    def _mock_options(self) -> dict[str, Any]:
        return dict(self._mock) if self.settings.llm_gateway == "mock" else {}

    def set_mock(self, options: dict[str, Any]) -> None:
        """测试用：设置 HB mock gateway 的 mock_chat / mock_embed 可调用。"""
        self._mock = dict(options)
        with self._lock:
            self._chat_clients.clear()
            self._embed_clients.clear()
