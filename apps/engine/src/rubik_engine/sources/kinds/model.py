"""类型注册表的数据模型：一种数据源类型的全部声明式知识都写成这些数据类。

本包是叶子模块：只放数据与纯函数，不 import ``hb/``。实现（物化证书、取票、HB 配置翻译、真分步测试）
在 ``hb/database/connectors/``，按 kind 字符串对上。

约束尽量写成数据（``When`` 条件），校验、清理、画像与 web 表单（经 ``schema.json``）才能共用一份；
只有跨字段、带格式的检查才写成函数（``KindDef.checks``），它们只在引擎跑。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ...errors import ValidationError

__all__ = [
    "TLS_VERIFY_MODES",
    "AllowlistStyle",
    "Capabilities",
    "Choice",
    "Dimension",
    "FieldDef",
    "FieldType",
    "KindDef",
    "Need",
    "PortRule",
    "SourceSpecError",
    "SqlTraits",
    "TlsVerifyMode",
    "When",
    "either",
    "on",
]

FieldType = Literal[
    "text", "int", "bool", "enum", "secret", "pem", "keytab", "host", "host_list",
    "host_port_list", "principal", "service_principal", "realm_kdc_map", "domain_realm_map",
    "kv_map", "path", "tz",
]
TlsVerifyMode = Literal["full", "ca", "off"]
#: ``full`` 校验证书链与主机名；``ca`` 只校验证书链（证书 CN 不是所连地址时）；``off`` 只加密不核验身份
TLS_VERIFY_MODES: tuple[TlsVerifyMode, ...] = ("full", "ca", "off")

Scalar = str | bool


class SourceSpecError(ValidationError):
    """来源规格不合法（message 为中文，可直接返回给前端）。"""


@dataclass(frozen=True, slots=True)
class When:
    """``all`` 里每个键的生效值都在允许集合内（AND），且 ``any`` 为空或其中一个成立（OR）。空 When 恒真。

    求值对象是 ``engine.values()`` 算出的生效值（缺省值已填、布尔已归一），不是原始 connection。
    """

    all: Mapping[str, tuple[Scalar, ...]] = field(default_factory=dict)
    any: tuple[When, ...] = ()

    def holds(self, values: Mapping[str, Any]) -> bool:
        return self.failing(values) is None

    def failing(self, values: Mapping[str, Any]) -> str | None:
        """不成立时返回最该怪的那个键（拼「X 时不接受 Y」用）；成立返回 None。

        ``any`` 全不成立时，取满足条件最多的那个分支里第一个不满足的键。
        """
        for key, allowed in self.all.items():
            if values.get(key) not in allowed:
                return key
        if not self.any:
            return None
        best: tuple[int, str] | None = None
        for alternative in self.any:
            missed = alternative.failing(values)
            if missed is None:
                return None
            satisfied = sum(1 for key, allowed in alternative.all.items() if values.get(key) in allowed)
            if best is None or satisfied > best[0]:
                best = (satisfied, missed)
        return best[1] if best else None

    def keys(self) -> set[str]:
        out = set(self.all)
        for alternative in self.any:
            out |= alternative.keys()
        return out

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {key: list(allowed) for key, allowed in self.all.items()}
        if self.any:
            out["any"] = [alternative.to_json() for alternative in self.any]
        return out


def on(**conditions: Scalar | tuple[Scalar, ...]) -> When:
    """``on(auth="kerberos", tls=True)``；取值写元组表示任一：``on(auth=("none", "ldap"))``。"""
    return When(all={key: value if isinstance(value, tuple) else (value,) for key, value in conditions.items()})


def either(*alternatives: When) -> When:
    return When(any=alternatives)


@dataclass(frozen=True, slots=True)
class Choice:
    value: str
    when: When = When()
    #: 选中这一项时的状态说法，拼进「{label}不接受 {key}」，如「LDAP / 口令认证」「Hive 直连」
    label: str = ""
    #: ``when`` 不成立时的中文错误
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Dimension:
    """连接的一个正交维度（端点、传输、认证、SQL 风味…），键同时是 connection 里的键。用户选了就不会被清理改掉。"""

    key: str
    choices: tuple[Choice, ...]
    default: str
    #: 没填时按其他字段推断（Trino 的 auth 按有无口令），不填就用 ``default``；只在引擎里生效，不进 schema.json
    infer: Callable[[Mapping[str, Any]], str] | None = None

    def choice(self, value: Any) -> Choice | None:
        return next((choice for choice in self.choices if choice.value == value), None)


@dataclass(frozen=True, slots=True)
class Need:
    """``when`` 成立时必填；``message`` 是缺了时的中文错误（可用 {label} 与 {key}）。"""

    when: When = When()
    message: str = ""


@dataclass(frozen=True, slots=True)
class FieldDef:
    key: str
    type: FieldType
    #: None = 无默认；可以是函数（按其他生效值推，只用于画像，不进 schema.json）
    default: Any = None
    #: True = 活跃时必填；或若干 ``Need``，各自的条件成立时必填
    required: bool | tuple[Need, ...] = False
    #: 不成立 → 不活跃：校验时拒绝出现、清理时删除、表单不显示
    when: When = When()
    #: 进 ``secrets()``、画像只报「已设置」、改连接时留空 = 保留
    secret: bool = False
    #: ``type == "enum"`` 的取值；带 ``when`` 的选项不可用时清理会删掉这个键
    choices: tuple[Choice, ...] = ()
    #: max_len / max_items / min / max / default_port
    limits: Mapping[str, int] = field(default_factory=dict)
    #: 错误文案里的中文名（「端口」「查询超时」）；空则用键名
    label: str = ""
    #: ``required=True`` 时缺了的错误；空则「{类型} 数据源缺少连接参数 {key}」。可用 {label}（类型名）与 {key}
    missing: str = ""
    #: 不活跃却出现时的错误，按 ``when.failing()`` 怪到的键选；``"*"`` 兜底。可用 {label}（类型名）与 {key}
    rejected: Mapping[str, str] = field(default_factory=dict)
    #: 字段自己的格式检查：(值, 类型名) → 中文错误或 None
    valid: Callable[[Any, str], str | None] | None = None
    #: 引擎管理的键（ES 判出的风味、服务端版本）：只由连接测试的 ``connection_updates`` 写，请求里带了就忽略，表单不显示
    managed: bool = False
    #: ``host_port_list`` 可以写成 URL 的协议及其缺省端口（ES：https→443、http→80）；空 = 只收 host[:port]。
    #: 写了协议的地址在保存前由 ``engine.normalize`` 规整成 host:port，https 同时打开 TLS
    schemes: Mapping[str, int] = field(default_factory=dict)

    def needs(self) -> tuple[Need, ...]:
        if self.required is True:
            return (Need(When(), self.missing),)
        if self.required is False:
            return ()
        return self.required

    def choice(self, value: Any) -> Choice | None:
        return next((choice for choice in self.choices if choice.value == value), None)


@dataclass(frozen=True, slots=True)
class PortRule:
    default: int
    #: 第一条成立的生效：hive http → 10001；trino 无 TLS → 8080
    by: tuple[tuple[When, int], ...] = ()


@dataclass(frozen=True, slots=True)
class SqlTraits:
    #: 守卫与核心解析用的 sqlglot 方言名；ES 按风味
    sqlglot_dialect: str | Callable[[Mapping[str, Any]], str]
    identifier_quote: str | Callable[[Mapping[str, Any]], str]
    #: 知识核心 ``RelationIdentifier`` 拼名字时按哪种方言加引号
    core_identifier_dialect: str | Callable[[Mapping[str, Any]], str]
    #: 核心范围检查的结构：hive = 两段名、无 catalog；名称规则由 identifier_case 独立声明。
    scope_provider: Literal["sqlite", "oracle", "trino", "hive"]
    case_insensitive_names: bool
    #: SQL token case rule; mysql-server reads the actual lower_case_table_names.
    identifier_case: Literal["insensitive", "exact", "lower", "upper", "mysql-server"]
    #: 非 ASCII 名必须加引号（中文列名不加反引号就是语法错误）
    ascii_bare_identifiers: bool
    limit_style: Literal["limit", "fetch_first"]
    join: bool = True
    cte: bool = True
    union: bool = True
    window: bool = True
    subquery_in_from: bool = True
    #: ``IN (SELECT …)``；xpack 不支持，opendistro / nlpcn 能跑但不开放
    subquery_in_where: bool = True
    #: OFFSET；xpack 没有
    offset: bool = True
    #: SELECT 列表里的标量函数；nlpcn 静默忽略或回 NULL
    select_functions: bool = True
    #: ORDER BY / HAVING 里写聚合表达式；nlpcn 只认别名
    order_by_agg_expr: bool = True
    #: ``LIKE … ESCAPE``；opendistro / nlpcn 报语法错
    like_escape: bool = True
    #: 没 LIMIT 必须注入（nlpcn 静默只回 1000 行 / 组，opendistro 200 行）
    limit_required: bool = False
    #: LIMIT 上限；None = 不限（ES 风味由适配器限到 10000，并报告实际范围）
    max_limit: int | None = None
    #: 能否不设上限流式导出；可按连接算（opendistro 取决于集群开关，探测时写进连接）
    cursor_paging: bool | Callable[[Mapping[str, Any]], bool] = True
    #: 能否 ``SELECT COUNT(*) FROM (<sql>)`` 求截断总数
    count_wrap: bool = True
    #: 只问编译器、不执行的执行计划前缀；None = 没有只读的计划语句（Oracle 的 EXPLAIN PLAN 要写 PLAN_TABLE）
    explain_prefix: str | None = "EXPLAIN "
    #: 支持 ``EXTRACT(YEAR FROM …)``；SQLite 没有，起步问题改写成 STRFTIME 并在提示里说日期写法
    extract: bool = True
    #: 方言须知（给模型的英文提示），按连接生成
    prompt_notes: Callable[[Mapping[str, Any]], tuple[str, ...]] = lambda _connection: ()
    #: 按连接细分的特性（ES 按 SQL 风味各一份）；给了就由 :meth:`for_connection` 换成它返回的那份
    variant: Callable[[Mapping[str, Any]], SqlTraits] | None = None

    def for_connection(self, connection: Mapping[str, Any]) -> SqlTraits:
        """这条连接实际生效的特性：能力位随风味变的类型（ES）在这里换成那个风味的一份。"""
        return self.variant(connection) if self.variant is not None else self


@dataclass(frozen=True, slots=True)
class Capabilities:
    #: 0 = 无 schema（伪 schema）；1 = schema.table；2 = catalog.schema.table（trino）
    schema_levels: Literal[0, 1, 2]
    #: ``schema_levels == 0`` 时的固定 schema 名
    pseudo_schema: str | None = None
    #: 会话中间表（今天只有 sqlite）
    temp_tables: bool = False
    sample: Literal["tablesample", "sample_clause", "limit", "traits"] = "limit"
    #: 有可读的库内统计（pg_stats / SHOW STATS / DESCRIBE FORMATTED…）
    statistics: bool = False
    #: 逐表读结构可并发
    parallel_detail: bool = False
    #: 反射前把名字 casefold
    reflection_casefold: bool = False
    #: 有发现机制（hive ZooKeeper）
    discovery: bool = False
    #: 连接器自己按步骤建连；否则是黑盒驱动，失败后按错误文本猜步骤
    real_steps: bool = False
    pause: Literal["cursor_cancel", "kill_query", "query_id", "close_socket"] = "cursor_cancel"
    change_signals: bool = False
    #: 能生成字段画像（web profileCapable）
    profile: bool = True


@dataclass(frozen=True, slots=True)
class AllowlistStyle:
    #: 0：每行一个名字或模式（ES）；1：schema.table / schema table
    levels: Literal[0, 1]
    case_sensitive: bool
    #: ``levels == 0`` 时一行允许的字符（正则字符类片段）
    name_chars: str = ""
    #: 加双引号 = 模式本身当一张表名，不展开
    quoted_literal: bool = False
    #: 以它开头的隐藏表只在规则也以它开头时匹配
    hidden_prefix: str | None = None
    #: 「必须填写表范围」时给的例子
    example: str = "public.orders 或 public.bmsql_*"
    #: 一行指的是什么（错误与建议里的说法）：表、索引
    noun: str = "表"
    #: 一段写法里一行可以带、解析与保存时去掉的前缀（ES：伪 schema 加点 ``es.``，与 SQL 里的写法一致）；双引号里的字面名不去
    prefix: str = ""

    def normalize(self, line: str) -> str:
        """一行规则的规整形式：去掉首尾空白与 ``prefix``（大小写按 ``case_sensitive``）。保存与解析都用它。"""
        text = line.strip()
        if self.levels != 0 or not self.prefix or len(text) <= len(self.prefix):
            return text
        head = text[: len(self.prefix)]
        same = head == self.prefix if self.case_sensitive else head.casefold() == self.prefix.casefold()
        return text[len(self.prefix):] if same else text

    def hint(self) -> str:
        """「允许查询的表」写错时给的建议；两段写法与改前的固定文案逐字相同。"""
        if self.levels == 1:
            return "每行写成 库名.表名，可以用 * 匹配任意多个字符、? 匹配一个字符，例如 shop.*。"
        literal = f"，加双引号表示按字面当一个{self.noun}名" if self.quoted_literal else ""
        prefix = f"，开头的 {self.prefix} 可写可不写" if self.prefix else ""
        return f"每行写一个{self.noun}名或模式，可以用 * 匹配任意多个字符、? 匹配一个字符{literal}{prefix}，例如 {self.example}。"


@dataclass(frozen=True, slots=True, kw_only=True)
class KindDef:
    kind: str
    label: str
    family: Literal["relational", "bigdata", "file"]
    remote: bool
    fields: tuple[FieldDef, ...]
    dimensions: tuple[Dimension, ...] = ()
    port: PortRule | None = None
    sql: SqlTraits
    caps: Capabilities
    allowlist: AllowlistStyle | None
    #: 本类型测试会出现的步骤键，顺序即展示顺序
    steps: tuple[str, ...]
    #: 任一成立 → 用到 Kerberos（登记票据、受管 krb5.conf）
    kerberos_when: tuple[When, ...] = ()
    #: 「走不走 TLS」的唯一判定；None = 没有 TLS
    tls_when: When | None = None
    #: 允许的证书校验档；空 = 没有 tls_verify 字段
    tls_verify_modes: tuple[TlsVerifyMode, ...] = ()
    #: 跨字段检查：(生效值) → 中文错误或 None
    checks: tuple[Callable[[Mapping[str, Any]], str | None], ...] = ()
    #: 脱敏的「连到哪」一句：(生效值, 端口, 是否 TLS)
    target: Callable[[Mapping[str, Any], int | None, bool], str]
    default_name: Callable[[Mapping[str, Any]], str]
    #: step 或 step:error_code → 本类型的补充建议；具体错误优先于通用步骤
    diagnostics: Mapping[str, str] = field(default_factory=dict)

    def get_field(self, key: str) -> FieldDef | None:
        return next((f for f in self.fields if f.key == key), None)

    def get_dimension(self, key: str) -> Dimension | None:
        return next((d for d in self.dimensions if d.key == key), None)

    def keys(self) -> tuple[str, ...]:
        return tuple(d.key for d in self.dimensions) + tuple(f.key for f in self.fields)
