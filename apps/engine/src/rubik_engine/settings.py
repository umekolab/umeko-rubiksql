"""环境变量 → 类型化配置。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from . import __version__

DEFAULT_TABLE_READINGS_MAX_AGE_DAYS = 7
DEFAULT_SAMPLE_COOLDOWN_INITIAL_S = 10 * 60
DEFAULT_SAMPLE_COOLDOWN_MAX_S = 6 * 60 * 60


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RUBIK_", extra="ignore")

    api_token: str = Field(min_length=8)
    secret_key: str = Field(min_length=16)
    data_dir: Path = Path("./data")
    host: str = "127.0.0.1"
    port: int = 8990
    max_concurrent_runs: int = 8
    #: None derives independent capacities from CPU/run limits and Python memory.
    pool_tools_workers: int | None = Field(default=None, ge=1)
    #: Save workers grow with caller-admitted demand; this is an initial floor, never a cap.
    pool_saves_workers: int | None = Field(default=None, ge=1)
    pool_python_workers: int | None = Field(default=None, ge=1)
    pool_builds_workers: int | None = Field(default=None, ge=1)
    pool_starter_workers: int | None = Field(default=None, ge=1)
    pool_learning_workers: int | None = Field(default=None, ge=1)
    pool_reasoning_workers: int | None = Field(default=None, ge=1)
    #: 一次提问的模型轮数上限；0 = 不限（默认）。模型探查复杂库时经常超过二十几步，超过就失败会把已经做的工作全部作废，
    #: 所以只保留为可选的保险，用户随时可以取消提问
    max_steps: int = 0
    #: 按模板生成看板时，把模板预览图也给模型看；模型拒收图片时自动只给示例数据。
    dashboard_template_image: bool = True
    #: 名额持有者多久没有进展才结束排队；空值取 max(llm_timeout_s, sql_timeout_s) + max(30秒, 10%)。
    dashboard_queue_timeout_s: float | None = Field(default=None, gt=0)
    #: 区块获得执行名额后，完成本次生成的时间额度，包含模型重试、SQL 和本地处理。
    dashboard_block_budget_s: float = Field(default=3600.0, gt=0)
    #: 看板事件连接多久没有任何字节时显示连接失败；引擎按至多其三分之一间隔发送阶段进度。
    dashboard_event_idle_timeout_s: float = Field(default=45.0, gt=0)
    sql_timeout_s: float = 120.0
    #: 只暂停产品自动试读，不限制用户 SQL；再次超时翻倍，成功即清除。
    sample_cooldown_initial_s: float = Field(default=DEFAULT_SAMPLE_COOLDOWN_INITIAL_S, gt=0)
    sample_cooldown_max_s: float = Field(default=DEFAULT_SAMPLE_COOLDOWN_MAX_S, gt=0)
    #: SQLite 探查查询（run_sql）的 CPU 时间上限。最终 SQL（run_sql_base / submit_final_sql）只有 30 秒，
    #: 探查跑满 120 秒的写法本来就交不出答案；外部库（Hive 等）的正常查询本身就慢，仍按 sql_timeout_s
    sqlite_probe_timeout_s: float = 30.0
    #: 回答正文的语言和提问不一致、或写了表名字段名 SQL 时，交卷前用一次独立的短请求改写措辞（见 runs/wording.py）
    answer_wording: bool = True
    feature_documents: bool = True
    #: 追问打开、回答有查询结果而模型交卷时没给追问：用一次独立的短请求补 2–3 条（见 runs/followups.py），与措辞改写同时发
    answer_followups: bool = True
    #: 实验性正文证据要求；默认关闭，只有显式启用时追加一句主提示词。
    answer_evidence_required: bool = False
    #: 正文结束前，最多提示模型一次哪些数字没有直接结果来源；是否修改由模型决定。
    answer_number_feedback: bool = True
    #: 有待计算数字时，独立模型用真实结果与算式工具核查；正文修正由模型提交。
    answer_number_checker: bool = True
    #: 事实链的展示生成方式：只有 model_led（说明句由模型直接读取执行事实写出，程序只核对）。
    reasoning_chain_variant: Literal["model_led"] = "model_led"
    #: 首次按需构建链时实测前几个业务选择；每项只测首个可执行备选，不影响正常回答。
    reasoning_chain_max_impact_items: int | None = Field(default=None, ge=0)
    frame_max_rows: int = 1000
    frame_max_bytes: int = 2 * 1024 * 1024
    #: 模型 SQL 预览行数；显式传给 renderer，保持原来实际生效的 64 行。
    model_rows: int = 64
    #: Python tools are offered only when the OS sandbox backend is available.
    python_workspace_enabled: bool = True
    python_max_processes: int = Field(default=8, ge=1, le=32)
    python_backend: Literal["auto", "windows", "wsl", "bubblewrap", "container"] = "auto"
    python_landlock: Literal["auto", "off"] = "auto"
    python_runtime: str | None = None
    python_jobs_root: Path | None = None
    python_service_timeout_seconds: float = Field(default=5.0, gt=0)
    python_wsl_distro: str | None = None
    python_cgroup_root: str | None = None
    python_memory_bytes: int = Field(default=2 * 1024**3, gt=0)
    python_cpu_seconds: float = Field(default=60.0, gt=0)
    python_wall_seconds: float = Field(default=120.0, gt=0)
    python_startup_seconds: float = Field(default=300.0, gt=0)
    python_startup_cpu_seconds: float = Field(default=60.0, gt=0)
    python_max_input_bytes: int = Field(default=512 * 1024**2, gt=0)
    python_max_output_bytes: int = Field(default=512 * 1024**2, gt=0)
    #: 首份表目录的完整列 JSON 字符预算；后续按需读取不变，0 禁用预展开。
    catalog_column_characters: int = Field(default=30_000, ge=0)
    #: 未填写模型自身上限时使用的默认预算；不是自动发现的模型能力。
    model_context_window_tokens: int = Field(default=256_000, gt=0)
    #: 输入预算预留，非供应商能力；问答仍默认发同值cap，看板使用模型显式cap或服务默认输出预算。
    model_output_reserve_tokens: int | None = Field(default=8192, gt=0)
    run_retention_days: int = 7
    #: Release clarification sessions after this idle interval; transcript remains resumable.
    suspended_idle_seconds: float = Field(default=30 * 60, gt=0)
    upload_max_mb: int = 512
    llm_timeout_s: float = 180.0
    query_embed_timeout_s: float = 5.0
    #: 批量 embedding：每个 HTTP 请求的条数与并发数。DashScope text-embedding-v3 上限 10 条 / 请求
    embed_batch_size: int = 10
    embed_max_workers: int = 8
    http_proxy: str | None = None
    #: 模型 HTTP 连接复用；空闲达到该时长主动关闭，不重发已开始读写的请求。
    model_http_keepalive: bool = True
    model_http_idle_s: float = Field(default=60.0, gt=0)
    #: 仅问答路径保留 Hive 连接，构建/连接测试仍自行关闭。
    hive_query_pool: bool = True
    hive_query_pool_idle_s: float = Field(default=300.0, gt=0)
    #: 内网自签证书：额外信任的 CA / 服务器证书 PEM；默认空 = 只信任系统与 certifi 的公共 CA
    tls_ca_file: Path | None = None
    #: POC 阶段默认关闭模型请求的证书校验（内网 IP 端点最省事）；生产可设为 false 并配 tls_ca_file
    tls_insecure: bool = True
    log_level: str = "info"
    #: 构建任务多久没有真实活动算停滞（只告警不中止）；心跳间隔与节流是代码常量
    build_stall_warn_s: float = 600.0
    #: 跨构建表读数最多沿用原始观察时间后的这些天数；缺失变化信号只记诊断。
    table_readings_max_age_days: float = Field(default=DEFAULT_TABLE_READINGS_MAX_AGE_DAYS, ge=0)
    #: 兼容旧环境变量；不再按条数裁剪事件，完整历史随整个任务按天过期。
    job_events_keep: int = 0
    #: 已结束任务连同全部事件保留的天数，按任务创建时间计算。
    job_retention_days: int = 30
    #: 文件大小 + 已加载列索引的估算预算；不是进程 RSS 上限，运行中租约可暂时超预算。
    #: RUBIK_KNOWLEDGE_CACHE_BUDGET_BYTES；未设置时取机器可用内存，索引可用 RUBIKSQL_VALUE_INDEX_MEMORY_BYTES 覆盖。
    knowledge_cache_budget_bytes: int | None = Field(default=None, gt=0)
    #: 空闲多少秒后释放，0 = 不按空闲释放。
    knowledge_cache_idle_s: float = 0
    knowledge_cache_capacity: int | None = Field(default=None, ge=1)
    disable_startup_warm: bool = False
    strict_source_chat_model: bool = False
    disable_assist_backfill: bool = False
    #: 测试用：让所有模型走 HeavenBase 的 mock gateway（见 hb/llm.py）
    llm_gateway: str = "openai"

    @field_validator("model_context_window_tokens", "model_output_reserve_tokens", mode="before")
    @classmethod
    def _budget_integer(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("模型请求预算必须是正整数，不能是布尔值")
        return value

    @field_validator("data_dir", mode="after")
    @classmethod
    def _resolve(cls, value: Path) -> Path:
        return value.resolve()

    @property
    def version(self) -> str:
        return __version__

    @property
    def python_workspace_config(self) -> dict:
        return {"enabled": self.python_workspace_enabled, "backend": self.python_backend,
                "landlock": self.python_landlock,
                "max_processes": self.python_max_processes,
                "runtime_python": self.python_runtime, "jobs_root": self.python_jobs_root,
                "service_timeout_seconds": self.python_service_timeout_seconds,
                "wsl_distro": self.python_wsl_distro,
                "cgroup_root": self.python_cgroup_root, "memory_bytes": self.python_memory_bytes,
                "cpu_seconds": self.python_cpu_seconds, "wall_seconds": self.python_wall_seconds,
                "startup_seconds": self.python_startup_seconds, "startup_cpu_seconds": self.python_startup_cpu_seconds,
                "max_input_bytes": self.python_max_input_bytes, "max_output_bytes": self.python_max_output_bytes}

    @property
    def knowledge_dir(self) -> Path:
        return self.data_dir / "knowledge"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def engine_db(self) -> Path:
        return self.data_dir / "engine.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()  # type: ignore[call-arg]
    for path in (settings.data_dir, settings.knowledge_dir, settings.uploads_dir, settings.data_dir / "hb-home"):
        path.mkdir(parents=True, exist_ok=True)
    return settings
