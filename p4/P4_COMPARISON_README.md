# P4：接入 P2/P3 冻结预测

## 这次完成什么

新增 `p4_compare_predictions.py`，读取队友预测与已经生成的 P4 固定日型/漂移结果，完成回顾性误差关联。没有训练或更新预测模型、PCA、聚类、阈值；没有修改共享 features.py 或队友预测文件。

原有 `p4_daytypes.py` 继续负责独立日型分析；新增脚本负责两份队友预测的严格校验及联合分析。新结果单独保存到 `p4_comparison_outputs/`，不会覆盖原有 `p4_outputs/`。原独立分析摘要中的 pending 是旧可选导入流程的状态；本次对接状态以新目录的 `comparison_run_summary.json` 为准。

## 怎么运行

把 `p4_compare_predictions.py` 放在 `p4_daytypes.py` 同一目录。以下文件应已在该项目根目录：

- `p2_frozen_predictions.parquet`
- `p3_frozen_predictions.parquet`
- `data/nem_weather_halfhourly_2010_2026.csv`
- `p4_outputs/tables/daily_daytypes_and_drift.parquet`
- `p4_outputs/artifacts/detector_config.json`

使用项目原来的 Python 3.11 虚拟环境，在 PyCharm 中右键新脚本选择 Run 即可。终端方式为 `python p4_compare_predictions.py`。不需要重新训练队友模型。

若从其他位置执行，可传 `--project 项目根目录`、`--output 输出目录`。报警前后窗口默认各七日，可用 `--alarm-window-days` 指定；不同窗口应作为明确声明的敏感性分析，不能挑最有利的结果作结论。

如果更换了原始数据或日型分析方法，先重新运行 `p4_daytypes.py` 更新 P4 基础结果，再运行本脚本。

## 这两份文件已经核验

- 每份四个模型/基线；需求与价格的同名模型按 task 区分。
- 每模型有 2014 年验证区间 17520 条，另有 2015-01-01 至 2026-10-31 模拟区间 207456 条（4322 日），每市场日 48 点。
- 2014 验证结果单独保留，不混入 2015 以后的漂移分析。
- timestamp 均为发布 CSV 的实际区间末时间；次日 00:00 归前一市场日。
- 活动目标列的真值全部匹配发布数据；另一任务的全空列被忽略。
- 两条基线与权威 harness 定义一致。
- 价格标签使用权威 `Series.mean()` 日均与严格大于规则。避免直接用 `GroupBy.mean()` 替代日均：一个精确价格相等案例可能受浮点求和差异影响。
- parquet 没有记录模型拟合截止日；数据接口验证通过不等于独立证明了训练过程的冻结性，训练时点仍需 P2/P3 的说明确认。

## 输出表

| tables/ 文件 | 用途 |
|---|---|
| prediction_validation.csv | 每任务、模型的覆盖与真值/基线核对结果 |
| validation_and_frozen_metrics.csv | 分开报告2014验证和冻结模拟；需求MAPE/MAE、价格accuracy/balanced accuracy |
| frozen_monthly_errors_and_input_drift.csv | 142个月×8组模型，关联输入统计、日型占比、超阈日比例、报警数与误差 |
| frozen_yearly_metrics.csv | 冻结预测逐年指标 |
| frozen_errors_by_daytype.csv | 两个日型下的样本数、需求误差、价格accuracy/BA/两类recall |
| frozen_yearly_errors_by_daytype.csv | 按年和日型分层，检查整体组间差异是否混有年代组成变化 |
| monthly_descriptive_associations.csv | 原始相关、按日历月份去均值后的相关；同时比较相对昨日基线的误差差值 |
| input_alarm_error_windows.csv | 每次报警前7日与后7日的冻结误差对照；排除报警日D，后窗口从D+1开始 |
| input_alarm_error_summary.csv | 仅用完整窗口的汇总；62次报警中首个缺少完整前7日，因此每模型61组 |
| frozen_predictions_with_daytypes.parquet | 完整模拟区间的逐半小时预测、回顾性日型、距离、信号及可用时点 |

`error_percent` 对需求是 MAPE，对价格是 100−accuracy；越大越差。`excess_error_pp` 是模型误差减去同区间昨日基线误差；负值表示优于基线。`after_minus_before_error_pp` 为后窗口减前窗口，正值表示后窗口误差更高。

## 输出图（PNG 和 SVG）

- 10_demand_monthly_and_input_drift：需求月度误差、输入统计与日型占比。
- 11_price_monthly_and_input_drift：价格月度accuracy、输入统计与日型占比。
- 12_frozen_errors_by_daytype：不同日型下四个模型/基线的表现。
- 13_error_changes_around_input_alarms：完整报警窗口的误差变化点图；黑线为中位数。

## 解释边界

- 同日真实日型只用于回顾性分组，不能用作当天日前预测特征。
- 组间日型比较混有季节、年代、天气和类别组成差异，不能作为日型的因果影响。
- 日历月份去均值只减去重复月份的平均差异，不消除年代趋势或天气混杂。
- 月度相关、前后窗口只做描述，不提供独立样本检验或因果结论。61个完整窗口中18个与其他报警窗口重叠。
- 输入漂移不一定增加模型误差；输入/误差信号单独均不证明P(Y|X)改变。
- 62个输入信号仍须服从每task/model/strategy最多六次部署替换的重训预算。
- CI、误差检测器、适应策略和重训结果仍由P5负责。本次未生成报告正文或全组结论。

## 核验记录

已用官方 harness 的指标函数检查全部八组模型的模拟指标；在四个日期核对真实 harness 的两条基线（包含跨年和最后一天）。同时检查了精确价格相等边界、2014与模拟期隔离、同名模型分任务，以及分钟错位、缺一条记录、重复、错误真值、错误基线和错误split的拒绝行为。11项检查全部通过，记录见 `p4_comparison_outputs/verification_summary.json`。
