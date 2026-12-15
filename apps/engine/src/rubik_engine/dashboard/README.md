# 结构化看板 v1

[models.py](models.py) 中的 Pydantic 模型定义 v1 契约（`schema_version="1.0"`）；
对应前端类型为 [dashboard.ts](../../../../web/src/lib/contracts/dashboard.ts)。
HTTP 请求模型和路由见 [routes_dashboard.py](../api/routes_dashboard.py)，流程见 [service.py](service.py)。
普通问答不经过本目录。看板和版本的持久化由 web 管理，请求携带当前 snapshot。

所有接口继承引擎 Bearer 鉴权，前缀 `/v1/dashboards`：

| 接口 | 输入 | 结果 |
|---|---|---|
| GET `/templates` | 无 | 五套模板及完整示例 snapshot |
| POST `/plan` | question、source_ids、可选 template_id | 四项需求摘要与 BlockPlan |
| POST `/generate` | plan 或 question；confirmed | 每块完成立即发 SSE，最后完整 snapshot |
| POST `/edit` | dashboard、instruction、selected_block_ids、scope | 仅选中块或明确整页修改，version + 1 |
| POST `/refresh` | dashboard、block_id | 重新检查权限并执行保存查询，version + 1 |

共同请求字段：`project_id?`、`source_ids`、`chat_model_id?`、`table_policy?`、`owner_key?`。
`source_ids` 必须非空。选模板、使用两个及以上数据源、或任一区块的 `ambiguity` 非空时，
生成先发布规划并等待 `confirmed=true`；客户端直接提交 plan 也会执行此判断。

最小使用流程：

1. 可选调用 `GET /v1/dashboards/templates` 选择模板：`overview`（经营总览）、
   `trend`（趋势与同比环比）、`rank`（维度对比与排行）、`funnel`（转化漏斗）、`attr`（异动归因）。
2. `POST /v1/dashboards/plan`，请求体包含 `question`、已授权的 `source_ids`，以及可选的
   `template_id`。展示返回的 `business_goal`、`data_range`、`metric_definitions`、
   `chart_approach` 和 `confirmation_reasons`，由用户确认需确认的规划。
3. 将同一数据源上下文和完整返回的 `plan` 发送到 `POST /v1/dashboards/generate`；
   用户已确认时传 `confirmed: true`。也可用 `question` 直接生成，由接口先产生规划。
   web 逐块消费 SSE，并在 `dashboard.complete` 时保存 `payload.dashboard` 完整 snapshot。
4. 修改时发送最新 `dashboard`、`instruction` 和 `selected_block_ids`，默认 `scope: "selected"`；
   明确修改整页时用 `scope: "page"`。`selected` 模式下选中范围不能为空，所有选中 ID 必须属于当前 snapshot；
   整页编辑才可新增块或修改整页标题、主题及整页布局。刷新时向 `/refresh` 发送最新
   `dashboard` 与一个 `block_id`。web 保存新 snapshot 及版本历史，并在下一次请求传回最新版本。

块上的两个可选标注：

- `intervals: [{start,end,label}]`：横轴上需要突出的一段区间（如异动期）。规划可给出，块生成时由模型按实际结果确认；
  `start`/`end` 必须是本块横轴列的实际取值（`data_rules.validate_intervals`），网页按预览的方式画成阴影区间。
- `trend: {period_grain, definition}`：只用于 KPI 块，表示卡片内的小趋势线。块生成时另执行一条只读 SQL，
  完整结果保存在 `trend_series: {x, y, query, data}`，刷新时重放这条 SQL；没有 `trend_series` 时网页不画趋势线。

SSE 事件沿用引擎 `{seq,type,payload}` 包装：
`dashboard.plan`、`dashboard.awaiting_confirmation`、`dashboard.block.started`、
`dashboard.block.ready`、`dashboard.block.error`、`dashboard.complete`、`dashboard.error`。

区块错误的 `error` 只保存给用户看的原因，`error_code` 独立保存程序错误代码，随区块和事件一起传递。
读取旧快照时，按“小写英文字母或下划线 + 全角或半角冒号”的格式拆分旧 `error`，不按具体报错文字匹配。
生成、服务层失败和刷新共用运行时错误出口；刷新或手工 SQL 成功后同时清空原因与错误代码。
`dashboard.model` 与 `dashboard.block_usage` 提供安全的模型/用量元数据，不含请求正文。
`dashboard.knowledge` 保留本次实际传入上下文的规则身份、来源和标题，不含规则正文；
规划与各区块独立使用原生 `get_rules` 默认设置检索，把保存的完整规则字段传入实际上下文。
session-local 规则编号不能用于另一区块。规划通过一次 `dashboard_plan` 原生函数调用返回，
编辑通过一次 `dashboard_edit_patch` 返回字段补丁，二者均使用本模块的实际 JSON Schema。
`dashboard.complete.payload.dashboard` 可直接存为版本 snapshot。失败块仍占据原计划位置。

编码字段绑定完整保存的真实结果，不使用 SQL 预览行。显示值为 `raw * metric.scale`；
每个指标独立声明单位和精度。长表通过 `series` 和 `long_format` 分组。桌面与手机布局
各自使用十二栏坐标。汇总或截断说明含实际总体；未知总体为 null。

块的数字解读只检查本块证据：编码指标以显示值、单位和精度为准，数值维度只作原样标签；
保留已定义的单位换算，不推导未返回的比例、合计或排名，不支持时替换为首行结果模板句。
这不证明业务口径正确，也不作用于普通问答。Python 输入读取记录证明代码取得了真实
DataFrame，不证明每列对输出都有因果贡献；跨源还必须核对业务定义和独立结果。

编辑省略的嵌套样式、编码与布局字段保留原值，未选中块保留原描述；统计定义、来源、
数值策略或排序变化会重新生成所选数据。刷新复用保存的 SQL 和 Python 合并代码，
重新走权限检查，不重新要求模型编写 SQL。最终结果的绑定、周期或数值校验失败会回到
同一原生运行继续处理，沿用配置的步数预算；不额外启动一次修复模型运行。
显示粒度检查见 [data_rules.py](data_rules.py)：维度角色或周期粒度含混时反馈给原运行，
不自动替模型选择维度、汇总行或改写 SQL；此检查只用于看板，不拦截普通问答。

并行度继承 `max_concurrent_runs` 与原生模型、SQL、Python 配置。连接断开不会中断已发出
的模型流；当前工作继续收尾并释放资源。服务关闭等待这些任务完成。
