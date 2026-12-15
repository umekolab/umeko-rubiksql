"""Dashboard v1 wire contract, shared with apps/web/src/lib/contracts/dashboard.ts.

Snapshots are passed by the web, which owns persistence and version history.
Queries always describe source-local SQL; cross-source joins consume result frames.
"""

from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_serializer, model_validator

BlockType = Literal[
    "kpi", "line", "area", "bar", "hbar", "pie", "ring", "funnel", "sankey",
    "treemap", "sunburst", "scatter", "boxplot", "heatmap", "radar", "gauge",
    "candlestick", "waterfall", "pareto", "table", "text",
]
Cell = str | int | float | bool | None


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Position(Contract):
    x: int = Field(default=0, ge=0, le=11)
    y: int = Field(default=0, ge=0)
    w: int = Field(default=12, ge=1, le=12)
    h: int = Field(default=280, ge=40)

    @model_validator(mode="after")
    def fits_grid(self):
        if self.x + self.w > 12:
            raise ValueError("layout exceeds the twelve-column grid")
        return self


class Layout(Contract):
    desktop: Position = Field(default_factory=Position)
    phone: Position = Field(default_factory=Position)


class Metric(Contract):
    field: str
    label: str = ""
    unit: str = ""
    scale: float = 1
    decimals: int = Field(default=2, ge=0, le=12)
    role: Literal["value", "comparison", "share", "target", "contribution"] = "value"
    missing_value: Literal["zero", "null"] = Field(
        default="null",
        description="由模型按指标含义声明缺失期间或查询 NULL 的处理；zero 表示业务上确实为零，null 表示无值；未声明时保留无值，不根据名称、单位或角色猜测",
    )


class Encoding(Contract):
    dimensions: list[str] = Field(default_factory=list)
    dimension_labels: dict[str, str] = Field(default_factory=dict, description="维度真实结果字段到中文业务显示名的映射；显示名不改变字段绑定或原始值")
    metrics: list[Metric] = Field(default_factory=list)
    x: str | None = None
    y: list[str] = Field(default_factory=list)
    series: str | None = None
    value: str | None = None
    source: str | None = None
    target: str | None = None
    parent: str | None = None
    order: list[str] = Field(default_factory=list)
    orientation: Literal["vertical", "horizontal"] = "vertical"
    stacked: bool = False
    long_format: bool = False


def referenced_fields(encoding: Encoding) -> list[str]:
    """Exact result-column names, including explicitly supplied empty names.

    The web adapter resolves names with indexOf, without case folding,
    trimming or treating an empty string as null. Keep both publication
    checks on that same contract; only None means an omitted field.

    Module-level rather than a method: compiled to a cyfunction, a plain method
    in a Pydantic model body is taken for an unannotated field.
    """
    return list(dict.fromkeys([
        *encoding.dimensions, *encoding.y, *encoding.order, *(metric.field for metric in encoding.metrics),
        *(field for field in (encoding.x, encoding.series, encoding.value, encoding.source, encoding.target, encoding.parent)
          if field is not None),
    ]))


class ValueHandling(Contract):
    zero: Literal["keep", "fill_periods"] = Field(
        default="keep", description="fill_periods 仅补齐期间行；各指标的值由 encoding.metrics[].missing_value 决定",
    )
    null: Literal["keep", "zero", "gap", "exclude"] = Field(
        default="keep", description="保留旧看板契约；exclude 省略含 NULL 的行，缺值是否为零由各指标的 missing_value 声明，块级 zero 不再将所有指标填零",
    )
    period_field: str | None = None
    period_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    start: str | None = None
    end: str | None = None


class DataNoteClaim(Contract):
    kind: Literal["complete", "summarized", "truncated"] = "complete"
    text: str = ""
    displayed_rows: int = Field(default=0, ge=0)
    total_rows: int | None = Field(default=None, ge=0)
    totals: dict[str, Cell] = Field(default_factory=dict)


class DataNote(DataNoteClaim):
    source_incomplete: bool = False
    unverified: list[str] = Field(default_factory=list)
    model_text: str = ""


class Query(Contract):
    source_id: str
    sql: str
    frame_id: str | None = None


class BlockData(Contract):
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Cell]] = Field(default_factory=list)

    @model_validator(mode="after")
    def rectangular(self):
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("result column names must be unique")
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("result rows must match the columns")
        return self


class Interval(Contract):
    """A highlighted stretch of the x axis, such as an anomaly period drawn beside a baseline.

    start/end are actual values of the block's x column (checked once the result exists).
    """

    start: str = Field(min_length=1)
    end: str = Field(min_length=1)
    label: str = ""


class Trend(Contract):
    """Planner request for the small trend line inside a KPI card.

    The block run executes it as its own read-only SQL over the same metric definition.
    """

    period_grain: Literal["day", "week", "month", "quarter", "year"]
    definition: str = ""


class TrendOutput(Contract):
    """Block-model reference to the executed trend SQL result and its time/value columns."""

    frame_id: str = Field(min_length=1)
    x: str = Field(min_length=1)
    y: str = Field(min_length=1)
    period_grain: Literal["day", "week", "month", "quarter", "year"] | None = None


class TrendSeries(Contract):
    """Stored trend result: the replayable query plus the complete rows it returned."""

    x: str
    y: str
    query: Query
    data: BlockData = Field(default_factory=BlockData)

class BlockStyle(Contract):
    color: str | None = None
    title_size: int | None = None
    title_font: Literal["sans", "serif"] = "sans"
    padding: int = Field(default=16, ge=0)
    show_insight: bool = True


class KnowledgeReceipt(Contract):
    """Identities whose stored text was inserted into this run's real context."""

    source_id: str
    tool: Literal["get_rules"] = "get_rules"
    virtual_ids: list[str] = Field(default_factory=list)
    titles: list[str] = Field(default_factory=list)
    in_context: bool = False
    notice: str | None = None

    @model_serializer(mode="wrap")
    def omit_absent_notice(self, handler):
        data = handler(self)
        if self.notice is None:
            data.pop("notice", None)
        return data


class MetricInput(Contract):
    """A source reference the planner considers necessary for this metric."""

    source_id: str
    table: str | None = None
    field: str | None = None
    rule: str | None = None


class SeriesPeriod(Contract):
    """Actual calendar scope for one long-format comparison series."""

    series: str = Field(min_length=1)
    start: str = Field(min_length=1)
    end: str = Field(min_length=1)
    period_fields: list[str] = Field(default_factory=list)
    alignment_fields: list[str] = Field(default_factory=list)


class BlockPlan(Contract):
    id: str = Field(min_length=1)
    type: BlockType
    title: str
    metric_definition: str = Field(min_length=1)
    source_ids: list[str] = Field(default_factory=list)
    ambiguity: str | None = None
    metric_inputs: list[MetricInput] = Field(default_factory=list)
    encoding: Encoding = Field(default_factory=Encoding)
    value_handling: ValueHandling = Field(default_factory=ValueHandling)
    series_periods: list[SeriesPeriod] = Field(default_factory=list)
    intervals: list[Interval] = Field(default_factory=list, max_length=4)
    trend: Trend | None = None
    layout: Layout = Field(default_factory=Layout)


class DashboardBlock(BlockPlan):
    queries: list[Query] = Field(default_factory=list)
    data: BlockData = Field(default_factory=BlockData)
    data_note: DataNote = Field(default_factory=DataNote)
    insight: str = ""
    insight_checked: bool = False
    text: str = ""
    style: BlockStyle = Field(default_factory=BlockStyle)
    frame_ids: list[str] = Field(default_factory=list)
    run_id: str | None = None
    python_code: str | None = None
    python_inputs: list[Query] = Field(default_factory=list)
    python_output_name: str | None = None
    input_read_ids: list[str] = Field(default_factory=list)
    knowledge_receipts: list[KnowledgeReceipt] = Field(default_factory=list)
    trend_series: TrendSeries | None = None
    advisories: list[str] = Field(default_factory=list)
    display_as_table: bool = False
    status: Literal["ready", "error"] = "ready"
    error: str | None = None
    error_code: str | None = None

    @model_validator(mode="before")
    @classmethod
    def separate_error(cls, value):
        from ..utils.error_reason import split_error_reason

        if isinstance(value, dict):
            value = dict(value)
            if value.get("error") is None or isinstance(value["error"], str):
                value["error_code"], value["error"] = split_error_reason(value.get("error"), value.get("error_code"))
        return value

    @model_validator(mode="after")
    def valid_bindings(self):
        if self.status == "error":
            return self
        available = set(self.data.columns)
        fields = referenced_fields(self.encoding)
        if not self.display_as_table and any(field not in available for field in fields):
            raise ValueError("chart field is absent from the result")
        if any(q.source_id not in self.source_ids for q in self.queries):
            raise ValueError("query source is absent from block sources")
        if self.trend_series is not None and self.trend_series.query.source_id not in self.source_ids:
            raise ValueError("trend query source is absent from block sources")
        return self


class BlockOutput(Contract):
    """Model-side finish payload; all data still comes from native frames."""

    frame_id: str = Field(min_length=1)
    encoding: Encoding
    title: str | None = None
    insight: str = ""
    text: str = ""
    data_note: DataNoteClaim | None = None
    value_handling: ValueHandling | None = None
    series_periods: list[SeriesPeriod] | None = None
    intervals: list[Interval] | None = None
    trend: TrendOutput | None = None


class DataRange(Contract):
    description: str = ""
    start: str | None = None
    end: str | None = None
    filters: list[str] = Field(default_factory=list)


class ModelObservation(Contract):
    id: str = ""
    gateway_request_id: str | None = None
    timeout_kind: str | None = None
    model: str | None = None
    requested_model: str | None = None
    model_reported: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    elapsed_seconds: float | None = None
    slot_wait_seconds: float | None = None
    completed: bool = False
    parameter_compatibility: dict = Field(default_factory=dict)


class DashboardPlanHeader(Contract):
    schema_version: Literal["1.0"] = "1.0"
    id: str
    title: str
    business_goal: str
    data_range: DataRange = Field(default_factory=DataRange)
    source_ids: list[str]
    metric_definitions: list[str] = Field(default_factory=list)
    chart_approach: str
    theme: Literal["light", "dark"] = "light"
    template_id: str | None = None
    requires_confirmation: bool = False
    confirmation_reasons: list[str] = Field(default_factory=list)
    model_observations: list[ModelObservation] = Field(default_factory=list)
    knowledge_receipts: list[KnowledgeReceipt] = Field(default_factory=list)


def duplicate_block_issues(blocks):
    counts = Counter(block.id for block in blocks)
    return [dict(type="value_error", loc=("blocks", index, "id"), input=block.id,
                 ctx={"error": ValueError("plan requires blocks with unique IDs")})
            for index, block in enumerate(blocks) if counts[block.id] > 1]


class DashboardPlan(DashboardPlanHeader):
    blocks: list[BlockPlan] = Field(min_length=1)
    unprepared_parts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_blocks(self):
        issues = duplicate_block_issues(self.blocks)
        issues.extend(dict(type="value_error", loc=("blocks", index, "source_ids", source_index), input=source,
                           ctx={"error": ValueError("block source is absent from dashboard sources")})
                      for index, block in enumerate(self.blocks) for source_index, source in enumerate(block.source_ids)
                      if source not in self.source_ids)
        if issues:
            raise ValidationError.from_exception_data("DashboardPlan", issues)
        return self


class Dashboard(Contract):
    schema_version: Literal["1.0"] = "1.0"
    id: str
    title: str
    data_range: DataRange = Field(default_factory=DataRange)
    source_ids: list[str]
    theme: Literal["light", "dark"] = "light"
    template_id: str | None = None
    version: int = Field(default=1, ge=1)
    blocks: list[DashboardBlock]

    @model_validator(mode="after")
    def valid_blocks(self):
        if len({b.id for b in self.blocks}) != len(self.blocks):
            raise ValueError("dashboard block IDs must be unique")
        if any(s not in self.source_ids for b in self.blocks for s in b.source_ids):
            raise ValueError("block source is absent from dashboard sources")
        return self


class DashboardTemplate(Contract):
    id: str
    name: str
    scenario: str
    approach: str
    structure: list[str]
    theme: Literal["light", "dark"] = "light"
    example: Dashboard


class PositionChange(Contract):
    x: int | None = Field(default=None, ge=0, le=11)
    y: int | None = Field(default=None, ge=0)
    w: int | None = Field(default=None, ge=1, le=12)
    h: int | None = Field(default=None, ge=40)


class LayoutChange(Contract):
    desktop: PositionChange | None = None
    phone: PositionChange | None = None


class BlockChange(Contract):
    """Model-side partial patch; omitted fields retain their existing values."""

    id: str
    type: BlockType | None = None
    title: str | None = None
    metric_definition: str | None = None
    source_ids: list[str] | None = None
    ambiguity: str | None = None
    encoding: Encoding | None = None
    value_handling: ValueHandling | None = None
    layout: LayoutChange | None = None
    intervals: list[Interval] | None = None
    trend: Trend | None = None
    style: BlockStyle | None = None
    insight: str | None = None
    text: str | None = None
    refresh_data: bool = False


class EditPatch(Contract):
    title: str | None = None
    theme: Literal["light", "dark"] | None = None
    layouts: dict[str, LayoutChange] = Field(default_factory=dict)
    blocks: list[BlockChange] = Field(default_factory=list)
    add_blocks: list[BlockPlan] = Field(default_factory=list)
    remove_block_ids: list[str] = Field(default_factory=list)
