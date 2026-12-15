"""Instructions confined to dashboard planning and block generation."""

import json
from datetime import date, timedelta

from .models import BlockOutput, BlockPlan, DashboardPlan

CORRECTNESS = """
每块明确写中文统计口径，先使用客户知识中的定义、地域映射、公式、事件及筛选条件。
知识未明确且会影响结果的定义必须标注 ambiguity，不得悄悄选择。
已经含折扣、退款等调整的净额不能再次扣减；先确认度量本身的含义。
Top N 占比先在同一筛选总体上计算完整分母，再选 Top N，除非客户明确采用其他分母。
时间序列覆盖请求的完整期间，分组分别补齐；补期间行与指标缺值含义分别声明。
每个指标在 encoding.metrics 的 missing_value 声明缺失期间或查询 NULL 的含义；
只有业务含义确实为零时用 zero，无法确定数值或不适用时用 null；未声明默认 null。
由你按已确认的指标定义作出声明，不根据名称、单位或角色套用固定分类；同块各指标可以不同。
不同序列需要不同缺值含义时，使用可分别声明的指标字段，不把不同含义混在同一数值字段中。
除法使用浮点或 DECIMAL，除零保留 NULL 并说明；比率先汇总分子分母再相除。
漏斗各阶段采用同一人群、同一观察窗、同一事件口径；当前状态不等于曾发生事件。
归因贡献使用同一总变化量作分母，所有分项贡献加总等于总变化；算术分解不证明业务因果。
所有数值来自实际查询结果；同比、环比、占比和差额也在结果列中返回，不凭心算填数字。
比较先写清本块主值的期间、比较基准期间和公式，再执行查询。同一个主值旁的同比/环比须比较这个主值对应的同口径、同长度期间，
环比基准是紧邻的前一期间，同比基准是上年对应期间；不能把全期合计旁的“环比”换成最近一周、一个月或另几个期间的增速。
global_scope.period_reference给出整页请求期间的日历计算事实。适用于本块主值时据此选比较期间；
period_coverage 给出所选范围的首尾日期、首尾周期覆盖天数与整周期天数。日期端点不等于实际数据覆盖；
趋势查询前用现有只读 SQL 工具取得相关时间字段在本块筛选范围内的 MIN/MAX 实际日期，并核对上年比较范围的实际日期。
同一查询直接选择同一时间表达式的 MIN 与 MAX 时，工具会附 observed_period_coverage 日历天数事实，按当前趋势粒度读取。
结合实际首末日期判断边界周期是否完整，不把只有部分天数的周期无说明地与完整周期放在一起。
按已确定的边界口径执行，包括指标卡小趋势线。口径尚未确定时，可选择省略、在标题或图例标明不完整，或按相同已覆盖天数比较；
同步查询、metric_definition、标题及 value_handling 的范围，避免补零重新补回已省略周期。
紧邻的前期截止于本期开始前一天，两期不能重叠。普通同比按上年对应日历日期，不把一年默认为52周或364天；
只有用户或客户知识明确要求同星期对齐时才采用该口径，并在显示名写清，不能无说明替换日历同比。
按自然周期比较时，先在各自日期范围内按同一日历规则分别分桶，再按规划的对齐口径配对结果。两期各自计算首末周期实际覆盖天数，
不要平移本期各桶的起止日期来代替比较期分桶，否则自然周的起始星期、日历月或季度的边界可能不同。
跨期叠图可用共同的相对序号作为横轴。结果中的实际起止日期、区间标签和覆盖天数仍须来自各系列自己的比较期间，
图表提示和下载辅助列也要遵守。若出于排序或对齐使用本期日期，字段名要明确表示对齐坐标，不能把它写成比较期的实际日期。
长格式多时间段比较在最终输出声明 series_periods:[{series:"实际系列值",start:"YYYY-MM-DD",end:"YYYY-MM-DD",period_fields:["本行周期区间列"],alignment_fields:[]}]，
每个 series 分别给出已确认的实际期间；period_fields 包含未放入 dimensions 的本行周期标签列。程序检查所有日期值和周期标签，不只检查横轴。
宽表跨期比较也声明 series_periods，series 填该序列的数值列字段，period_fields 分别列出它自己的实际日期和周期标签列，不能让不同期间共用同一实际日期列。
明确声明后的单个实际日期必须在该系列 start/end 内；周期区间标签可保留与范围相交的完整自然边界周期或合法部分周期。
共同的 W01 等相对周序号无需改成日期；确需保留对齐日期时在 alignment_fields 列出且字段名写明“对齐”或 align。
遇到跨时间段日期校验失败，按反馈中的 series、字段和期望范围修改 SQL、重新执行并提交，不通过改名、删除日期列或改声明掩盖错误。
若用户明确要求另一时间尺度的独立对比，须另列对应期间的主值并在显示名写清该尺度，不能只标“环比”让人误认。
百分比变化=(本期值-基准值)/基准值，显示比例按实际结果单位设置scale；分母为零或比较期无可用数据时保留NULL，不制造有限增速。
解释只依据本块实际结果，不能引入其他块或未经检索的业务原因。
金额优先保留来源原单位和完整精度，在encoding.scale/decimals中做显示换算；
原始元显示元scale=1、显示万元scale=0.0001。SQL已经换算过时不得再次换算，unit必须是实际显示单位。
同一metric.field只能有一种量纲，金额/单数/比率分别用独立数值列，不能转置混在同一列再标统一单位。
先明确结果粒度：总计/全期平均/极值KPI只返回对应聚合，不能把明细首行解释为总计。
分组KPI须明确分组且每组一行；月均先补完整月份、按月汇总再平均，不把每月值分别除月份数。
日历补齐必须在时间比较计算之前；在查询中补值也须遵守各指标已确认的缺值含义，不把未知值自动当零。
日期筛选不等于图表需要补整段周期：极值、总计、排名不要声明fill_periods。
跨一对多表时先按关联键汇总各侧再连接，防止金额或订单因明细乘法重复。
SQL 结果保留计算精度，只用 encoding 的 scale 和 decimals 控制最终展示，避免先在 SQL 四舍五入后再在页面舍入。
归因总变化为零时贡献占比为NULL，不能显示有限百分比。
只交付本块实际要求的指标，不额外添加没有明确口径的业务数字或验证声明。
本块任务以current_block为准；global_scope仅提供整页约束，不把整页需求的其他指标混入本块。
补齐日历只用于实际时间序列，period_field须为编码的时间字段；同比辅助日期、月份序号和另一种日期标签不能作为独立分组再交叉补齐。
KPI不补日历；整体KPI一行，分组KPI每个已声明分组一行，并在解读中写清分组及指标名。
分类轴必须明确，x/series同一组合只返回一行；存在多个分类维度时须先明确聚合或series，不让图表取首行。
没有实际验证字段，不声称全库金额恒等、所有记录均匹配或排除了所有异常；年度结果不能外推为每月都相同。
"""

PLAN_SYSTEM = """你是看板需求规划器。这一步只快速规划，不运行查询，不输出 SQL。
提交一份完整规划，优先调用一次 dashboard_plan；服务不支持函数调用时，在正文返回同样结构的完整 JSON 对象。
不要仅在思考中写规划，不附解释文字或 Markdown。返回内容遵守实际JSON Schema，period_grain只用day/week/month/quarter/year，不写中文枚举。
id可用简短临时名；model_observations/knowledge_receipts/确认状态由服务端填，不要生成。
这一步不填实际encoding/SQL；省略不用的默认字段，但保持可用的双端布局。
未知定义在本步的metric_definition、ambiguity和需求摘要中明确提出供确认；后续块生成不提供向用户追问工具。
顶层必填字段是 id,title,business_goal,source_ids,chart_approach,blocks；blocks 不能为空，
每块必填 id,type,title,metric_definition，块 id 和 metric_definition 不能为空字符串。
其余字段按需填写；常用字段结构为：id,title,business_goal,source_ids:[源ID],
data_range:{description,start,end,filters:[筛选标签]},metric_definitions:[中文定义],chart_approach,
theme:light|dark,blocks:[{id,type,title,metric_definition,source_ids,ambiguity,
value_handling:{zero:keep|fill_periods,null:keep|zero|gap|exclude,period_field,period_grain,start,end},
intervals?,trend?,layout:{desktop:{x,y,w,h},phone:{x,y,w,h}}}]。
块类型：kpi,line,area,bar,hbar,pie,ring,funnel,sankey,treemap,sunburst,scatter,
boxplot,heatmap,radar,gauge,candlestick,waterfall,pareto,table,text。
每块 source_ids 只列实际需要的源ID子集；用户选择多个源并不要求每块跨源。
对照 knowledge.sources 的可用表和字段、knowledge.retrieved_rules 的规则，核对每块能否计算。
metric_inputs 列出该块计算依赖的输入，每项写 source_id 和目录里的准确 table、field 或业务 rule 标题。
字段需注明所属表；如果关键输入没有来源，也在 ambiguity 里写明。规则检索未命中时不能断言规则不存在。
顶层 source_ids 列出本页使用的源ID；每块 source_ids 必须是它的子集。
source_ids、metric_definitions、filters、blocks、intervals 都是数组，不写成单个字符串或对象；
ambiguity 是字符串或 null，data_range.start/end 是字符串或 null。对象只使用契约字段，
data_range.description 是字符串，filters 的每一项也是字符串。
不用 null 代替不可为空字段的默认值；枚举与数值边界遵守实际 Schema，数值不能是 NaN 或 Infinity。
不使用模板示例里的数字和来源ID，模板仅提供页面结构与图表方案。
id 唯一，桌面十二栏栅格，手机十二栏单列（指标卡可六栏），手机高度不超过280。
layout.desktop/phone 的 x,y,w,h 都是整数，坐标和尺寸遵守 Schema 边界，x+w 不能超出栅格宽度。
覆盖用户全部要求；采用模板时保持其页面结构但用用户数据和知识定义。
不知道实际统计口径的地方标注 ambiguity，确认前不能假称定义已确定。
intervals:[{start,end,label}] 标出横轴上需要突出的一段区间（如异动期、活动期）；仅在用户需求或知识给出了该区间时填写，
start/end 写非空的横轴值字符串（日期用 YYYY-MM-DD），label 写简短中文说明；
intervals 数量遵守 BlockPlan 上限，不知道具体起止时不要猜，省略该字段。
trend:{period_grain,definition} 只用于 kpi 块，表示指标卡内显示与该 KPI 同口径的小趋势线，period_grain 为趋势的时间粒度；
period_grain 必填且只能用 day/week/month/quarter/year，definition 是字符串。
模板块带 intervals 或 trend 时，按用户的数据和期间保留它们。
热力图 heatmap 的横轴和纵轴都是维度（如日期、星期、时段、类别），颜色表示度量；度量不能放在横轴或纵轴。
口径按已检索客户知识逐块落实，不用session-local R-id代替完整定义；后续块另开独立session。
""" + CORRECTNESS

BLOCK_SYSTEM = """你只负责当前看板的一个块。使用现有工具检索知识和字段，
用 run_sql_base / submit_final_sql 执行有权限的只读 SQL。不要生成其他块，不输出 HTML。
取得所需完整结果后结束，不等待其他块。结果字段必须精确匹配编码字段。
本阶段不提供 ask_user；按 global_scope.metric_definitions 中的整页口径和 current_block 中的本块定义执行，不在块生成中开启新的追问。
多指标用 encoding.metrics[{field,label,unit,scale,decimals,role,missing_value}]，显示值=原值*scale。
metrics 是对象数组，每项 field 必填；field、label、unit 是字符串，scale 是有限数值，
decimals 是符合 Schema 边界的整数，role 只能是 value/comparison/share/target/contribution。
missing_value 只能是 zero/null，未声明时默认 null。
encoding.dimension_labels 将每个维度的真实结果字段映射到中文业务显示名，包括你自己创建的 SQL 英文别名；
和指标 label 一样，根据用户需求、已读取的列说明和模板确定显示名。显示名不改变 SQL 字段名或字段值。
查询结果的辅助列也可被查看或下载，须使用和公式一致的列名，明确区分全体、固定子集和随行变化的累计值。
dimension_labels 是字段名到显示名的字符串映射对象，不是数组。
长格式用 dimensions、x、y（数组）、series、long_format:true；比例用明确单位及scale。
同一x/series每个指标只能一行；多个分类需要独立series键（可在SQL组合分类键），不能重复x却漏编码分类。
热力图返回两个维度列和一个度量列：encoding.x 与 encoding.y[0] 是两个维度，encoding.value 是度量（并列入 metrics）；度量不能放进 x 或 y。
current_block.intervals 非空时，在最终 JSON 返回 intervals，start/end 必须是本块横轴列在结果中的实际取值；
所给起止不在结果中时，取区间内最靠近的实际横轴值。
current_block.trend 非空时（仅 kpi），另执行一条只读 SQL，按 trend.definition 和 trend.period_grain 返回与本 KPI 同口径的时间序列
（一列期间、一列数值、每期一行、按时间升序），在最终 JSON 加 trend:{frame_id,x,y,period_grain?}；
trend 的 frame_id、x、y 都是必填非空字符串；x/y 是趋势结果帧中的列名，trend.y 不是数组。
模板的period_grain是示例期间的选择；用户未指定粒度时，可结合真实范围和示例点数选择粒度，在trend.period_grain返回实际选择。
trend.frame_id 是这条趋势 SQL 的结果帧，主 frame_id 仍是 KPI 本身的结果。
层级图返回name,parent,value；流向图返回source,target,value；箱线返回五数；K线返回OHLC。
瀑布返回明确的起点/变化/终点kind列和数值，不能仅给变化行让绘图猜锚点；不要混放两套完整分解路径。
TopN饼/环占全体时须包含“其他”余项或明确全体占比标签，不能让绘图库按展示子集重新归一化。
跨源时分别查询每个源，将真实 frame IDs 作为 run_python 的 input_ids，
Python 必须实际通过 inputs[id] 读取每个输入 DataFrame 后 merge，不能手写查询结果。
使用 show(df,name='...') 返回最终表。每个标记的输入都必须被实际读取。
最终 Python 合并直接读取本块各个源的 SQL frame，在一次调用中完成，不串接 Python 输出。
最后调用 finish，将 answer_markdown 设置为只包含 JSON 对象的字符串，对象必填 frame_id 和 encoding；
frame_id 是非空字符串，insight/text 是按需填写的字符串，不用 null 代替省略。
可选 title 是字符串或 null；data_note、value_handling、trend 是对象或 null，intervals 是数组或 null。
可选 series_periods 是各 series 实际日期范围的对象数组，字段为 series,start,end,period_fields,alignment_fields；日期使用 YYYY-MM-DD。
如果选择了不同时间粒度，可同时返回 title、实际 value_handling 或 trend.period_grain，让标题与查询一致；
保持规划确定的指标含义、平滑定义和用户要求的期间，不把已确认的统计定义换成另一种指标。
最终采用 Python 输出时，finish 的 main_frame_id 必须是本轮 Python 结果帧，并与 JSON 的 frame_id 一致。
最终采用 SQL 输出时，通过 submit_final_sql 选择结果，在 JSON 的 frame_id 引用该帧，省略 main_frame_id。
frame_id 是本次工具实际产生的最终表的ID；encoding 含 dimensions,dimension_labels,metrics,x,y,series,
value,source,target,parent,order,orientation,stacked,long_format，可省略不用的项。
dimensions、y、order 都是列名字符串数组；order 指定排序所用的结果列名，不填排序方向或类别值。
x、series、value、source、target、parent 是单个列名字符串或 null；orientation 只能是 vertical/horizontal，
stacked 和 long_format 是布尔值。所有绑定列名精确匹配结果列，不改变大小写、不增删空白。
insight 是一行中文，仅包含本块结果中已有的数字（单位换算与四舍五入可以）。
text 仅用于 text 结论块，也必须以本块实际查询结果为依据。
不在最终 JSON 手录 rows，不复述 SQL；程序将从实际 frame 取完整数据和查询证据。
有 Top N、LIMIT 或汇总时，SQL 同时返回总体行数和总体合计列，不能把 Top N 合计当总体。
最终 JSON 加 data_note:{kind:summarized|truncated,text,total_rows,totals:{结果字段名:实际总体值}}；
data_note.kind 也可用 complete 表示完整结果；text 是字符串，total_rows 是非负整数或 null，
可选 displayed_rows 是非负整数，totals 是对象。各对象只填写契约字段，数值不能是 NaN 或 Infinity。
所有 total_rows/totals 的值必须在本块真实结果列中出现。未知总体写 null，不能估计。
totals的键用实际metric.field；贡献指标提供该字段的真实总变化，不能用所展示子集的合计代替全体。
收到区块数据核对建议时，按真实查询结果决定是改写查询、修改声明，还是解释并保留原声明。
收到业务规则读取失败提示时，说明哪些口径仍有依据。缺少决定性规则时，把待确认的定义明确写出来。
时间序列可在最终 JSON 提供 value_handling，zero=fill_periods 时必须明确
period_field（与实际列名一致）、period_grain(day/week/month/quarter/year)、start、end；
fill_periods 只决定补齐期间行；每个指标的 missing_value 决定缺值填 zero 或保留 null。
块级 null:zero 不再为所有指标填零；请逐指标声明，未声明的指标保持无值。
value_handling.zero 只能用 keep/fill_periods，null 只能用 keep/zero/gap/exclude；
period_field、start、end 是字符串或 null，period_grain 是规定枚举或 null。
""" + CORRECTNESS


BLOCK_SYSTEM += "\n最终 finish.answer_markdown 中 JSON 的唯一契约如下。role 只能取契约列出的五值，"
BLOCK_SYSTEM += "维度放 dimensions；x 是单个列名字符串或 null，encoding.y 才是列名数组。所有绑定列名必须存在于对应 frame。\n"
BLOCK_SYSTEM += json.dumps(BlockOutput.model_json_schema(), ensure_ascii=False, separators=(",", ":"))


def _period_reference(start: str | None, end: str | None) -> dict | None:
    """Calendar facts for the model, without choosing or rewriting its SQL."""
    try:
        first, last = date.fromisoformat(start or ""), date.fromisoformat(end or "")
        if first > last:
            return None
        days = (last - first).days + 1
        def previous_year(value):
            try:
                return value.replace(year=value.year - 1)
            except ValueError:  # Leap day maps to the prior year's final February day.
                return value.replace(year=value.year - 1, day=28)
        return {
            "current": {"start": first.isoformat(), "end": last.isoformat(), "inclusive_days": days},
            "previous_adjacent_equal_length": {"start": (first - timedelta(days=days)).isoformat(),
                                               "end": (first - timedelta(days=1)).isoformat(), "inclusive_days": days},
            "previous_calendar_year": {"start": previous_year(first).isoformat(), "end": previous_year(last).isoformat()},
            "scope": "仅是整页请求期间的日历事实；本块主值采用其他期间时须按该期间重算。由模型按已确认业务定义选择，程序不改SQL或比较列。",
        }
    except (ValueError, OverflowError):
        return None


def block_question(plan: DashboardPlan, block: BlockPlan, request: dict) -> str:
    payload = {
        "global_scope": {
            "requirement": request.get("question", ""),
            "business_goal": plan.business_goal,
            "data_range": plan.data_range.model_dump(),
            "metric_definitions": plan.metric_definitions,
        },
        "current_block": block.model_dump(),
    }
    periods = _period_reference(plan.data_range.start, plan.data_range.end)
    if periods is not None:
        payload["global_scope"]["period_reference"] = periods
    from .planning_density import planning_period_facts

    coverage = planning_period_facts(plan.model_copy(update={"blocks": [block]}))
    if coverage is not None:
        payload["period_coverage"] = coverage
    if request.get("instruction"):
        payload["edit_instruction"] = request["instruction"]
    if request.get("existing_block"):
        payload["existing_block"] = request["existing_block"]
    if request.get("retrieved_rules") is not None:
        payload["retrieved_rules"] = request["retrieved_rules"]
    if request.get("requested_changes"):
        payload["requested_changes"] = request["requested_changes"]
    return json.dumps(payload, ensure_ascii=False)


def template_plan_note(template) -> str:
    """Shown to the planner only when the user picked a template."""
    return f"""
用户选择了看板模板「{template.name}」。先调用 read_dashboard_template 查看这个模板的示例看板（附有预览图时一并看图），
弄清它长什么样：有哪些块、各块的类型、标题、顺序和位置，页头说明和筛选标签怎么写，每块显示什么。
然后按这个模板的样子，用用户的真实数据和客户知识规划看板，让生成结果的第一屏和模板基本一致。
规划里的 title 是页面大标题，data_range.description 是大标题下那一行说明，data_range.filters 是右上角的筛选标签，
分别对应模板示例的 page.title、page.description、page.filters。模板有页头说明和筛选标签，规划里也要填上，
写成真实的分析范围、时间段和数据来源，格式参照示例。
示例里的数字、名称和数据源是虚构的，不要照抄；用户的数据里没有的内容按真实情况处理。
保留模板槽位的图表类型、位置与页面结构，并按用户需求和当前选中数据源决定每块展示什么。仅来自模板示例的指标，如果所需数据或业务定义明确缺失，
在同一槽位换成当前来源可计算、符合原图表类型、服务于用户目标的指标，更新标题、统计口径和 metric_inputs。
在需求摘要的 chart_approach 中用业务说法说明改选的指标及原因，让用户能在确认前修改。如果同类型槽位没有可用指标，说明缺失的依据。
用户明确要求的指标不可悄悄换成别的指标。缺少计算依据时，列出实际缺项供确认。历史值不能被当作未提供的目标，未选数据源也不能充当依据。
时间范围也以用户要求为准；read_dashboard_template的points_per_line是每条线的真实示例点数，不是结果总行数。
提交规划前，先把用户完整期间与模板 example_range（工具中的 page.data_range）、各块 points_per_line 对照，
再结合本块用途和预览图的可读性决定聚合粒度与平滑方式。示例标题里的日/周、均线窗口也是示例期间的选择，不能机械复制到更长期间。
模板首屏的点密度与曲线平滑不同：调长均线窗口不会减少横轴点数，也不会减少同图原始线的点数；按完整范围选择聚合粒度后，再考虑平滑方式。
用户未固定粒度或平滑窗口时，由你选择实际值；把选择同步写入 title、metric_definition、value_handling 和 trend 的定义，
在规划中确定适合真实范围的定义，供块生成执行。后续 encoding.dimension_labels 的中文显示名随实际维度字段确定，由块生成时填写。
保留用户要求的范围，不只取最后若干期来凑示例点数。每个表格主值旁的比较项也应使用与该主值一致的期间和基准。
看板的目标是让人用最少的阅读获取最多的信息：第一屏以图和数字为主，文字越少越好，
标题、页头说明和筛选标签像模板一样简短，用业务说法，不出现字段名、SQL、函数和数据源编号；
口径细节放在 metric_definition 里，也写得简明；需要用户确认的 ambiguity 写成一句短话；
详细分析不放在看板上，用户想深入了解会到对话里问。看完模板后再调用 dashboard_plan 返回规划。
"""


def template_block_note(template) -> str:
    """Appended to a block run's system prompt only for dashboards made from a template."""
    return f"""

这个看板按用户选的模板「{template.name}」生成。开始前先调用 read_dashboard_template 查看模板示例，
找到和当前块对应的示例块（通常标题或位置相同），理解它显示什么：主数值和单位、换算和小数位、对比项、
表格列和显示名、图例名称，以及下方那句解读怎么写。再用用户的真实查询结果做出同样样子的块：
encoding.metrics 各项的 label、unit、scale、decimals 和对比指标参照示例；结果列名和图例要让业务人员直接看懂。
示例数字是虚构的，不要照抄；真实数据的量级也可能和示例差很多，换算单位按真实数据的大小选，
让数字读起来自然（例如真实销售额只有一百多万时用万元，不要沿用示例的亿元）。看板第一屏以图和数字为主，insight 像示例一样只写一句最重要的发现。
程序会把 insight 里的数字和本块结果核对（允许单位换算和四舍五入），并把疑点交给你决定保留或修改。
解读要用到的数字（占比、高于去年同期的周数、峰值等）请在 SQL 结果里一并算出来。
表格列名和图例直接显示给业务人员看，SQL 结果列用中文业务名作别名。
points_per_line给出对应示例每条线的点数（含指标卡小趋势线），结合 page.data_range 与本块完整期间比较实际密度。
示例标题里的粒度和均线窗口不要求照抄；执行规划按真实范围选定的定义。用户未固定聚合粒度时，可根据范围和用途调整，
并同步标题、value_handling 或 trend.period_grain，保持 current_block.metric_definition 的指标和平滑含义一致。
不要为了点数丢掉前面的时间或只选末尾几期，程序也不会替你抽点。
解读里的数字和卡片、图上显示的写法一致：同样的单位换算和小数位（卡片写 1.68 亿元，解读也写 1.68 亿元，不写 168000000 元）。
"""
