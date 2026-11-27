# P3 Price direction：完成清单 + 结果笔记

> ⚠️ **这份是笔记，不是报告正文。** Spec 规定报告必须由组员自己写，不能用 AI 生成或改写的文字。下面的数字、图和要点都可以用，但报告里的句子要你自己组织。
>
> 所有数字来自 `outputs/` 里的文件，重跑脚本就能复现（Python 3.11 + `requirements.txt` 版本，seed 0）。

---

## 1. 对照 rubric：P3 要交付什么，做到哪了

| 要求（spec Table 2 / 你们的 rubric） | 状态 | 证据（`outputs/` 里） | 你还要做的 |
|---|---|---|---|
| ≥2 个不同 family 的分类模型 | ✅ Logistic Regression（linear）+ LightGBM（tree boosting） | `stage1_validation.csv` | 写**为什么选这两个**（见 §3） |
| 有理由的 feature engineering | ✅ 37 个特征，全部无 leakage | `feature_importance.png`，§4 表 | 每组特征用一句话说理由 |
| Temporal validation（按时间切分） | ✅ 2010-2013 训练 / 2014 验证 / 2015-2026 模拟 | `stage1_grid.csv` | 写清楚切分方式 |
| Hyper-parameter tuning 说明 | ✅ 网格 + 按 2014 balanced accuracy 选 | `stage1_grid.csv` | 一个小表或一句话 |
| 系统对比两个 baseline | ✅ 按年 | `frozen_by_year.png/.csv` | 按月对比 + CI 由 P5 做 |
| 分析性能差异和退化 | ✅ | `recall_by_year.png`, `balacc_by_period.png`, `class1_share_by_period_era.png`, `input_shift_by_year.png` | 选 2-3 张放正文 |
| **Class balance + 类别比例变化**（分类独有） | ✅ | `class_share_by_year.png`, `class_weight_frozen.csv`, `share_vs_gain_monthly.png`, `post_spike_days.csv`, `acc_vs_balacc_by_year.csv` | 这是分类部分拿分的关键，要写透 |
| Subsampling（如有） | 不需要：全量数据 LightGBM fit 只要约 3 秒 | — | 一句话说明没用及原因 |
| 预测 vs 真实值随时间的图 | ✅ | `week_valid_2014.png`, `week_worst_2025.png` | 放 1 张进正文 |
| Feature importance（你们 rubric 里有） | ✅ | `feature_importance.png` | 解释前 3 个 |
| 价格暴涨效应（spec 点名） | ✅ | `spike_example.png`, `post_spike_days.csv` | 写进 class balance 部分 |
| Stage 3 最终模型选择 | ✅ LightGBM，最近 3 年窗口 | `window_choice.png/.csv` | 和 P5 的 adaptation 结论对齐 |
| Live eval（5 分）可运行的包 | ✅ 官方 `check_submission` 14 天全部通过，可复现 | `package_demo/` | 交给 P1 合并 demand |
| Live-week forecast（price 部分） | ✅ 区间已算 | `liveweek_forecast.csv`, `liveweek_gain_hist.png` | 写推理过程（§6） |

---

## 2. 主要发现（带数字）

### 2.1 Stage 1：模型能打败 baseline
- 2014 验证集 balanced accuracy：baseline 昨天 **74.0%**，上周 74.3%；LogReg **79.8%**；LightGBM **81.9%**（比 baseline 高约 8 个点）。
- 选出的超参数：LightGBM `n_estimators=500, num_leaves=63, learning_rate=0.03, min_child_samples=200, class_weight=balanced`；LogReg `C=0.01`, 不加 class_weight。
- 网格里各设置之间差别都很小（LightGBM 81.2–81.9%），说明结果对超参数不敏感。

### 2.2 为什么 baseline 很难打败（Methodology 也会用到）
- Feature importance 第一名是 `z_lag1`（昨天这个时刻相对昨天均价的位置），占约 22% 的 gain。模型本质上是"在 baseline 上做修正"。
- 电价的日内形状每天都很像：晚高峰贵、凌晨/中午便宜，所以"照抄昨天"已经能对 74% 左右。

### 2.3 Frozen 模型的退化
- 2015-2026 总体：LightGBM 75.8%，LogReg 75.0%，baseline 昨天 73.4%。
- 按年看：2015 年 LightGBM 领先 6.5 个点，**2023-2025 年输给 baseline**（2025：76.6 vs 79.4）。LogReg 在 2025 年掉到 **70.6%**。
- 按月看：142 个月里有 **41 个月** LightGBM 输给 baseline。

### 2.4 退化的原因（重点，和 P4/P5 的 drift 分析相连）
1. **目标的日内形状变了 = concept drift 的直接证据**（`class1_share_by_period_era.png`）。"这个半小时价格高于昨天均价"的比例：

   | 时段 | 2010-2014（训练） | 2023-2026 |
   |---|---|---|
   | 凌晨 4:00 | 1.2% | 45.7% |
   | 中午 12:00 | 56.5% | 9.8% |
   | 晚上 18:00 | 77.7% | 87.7% |

   以前中午贵、夜里便宜，现在中午因为屋顶太阳能变得很便宜。frozen 模型学到的是"凌晨 = 低于均价"，现在这条规则错了，所以它在凌晨 2-5 点的 balanced accuracy 只有约 63-64%（`balacc_by_period.png`）。
2. **输入出现了训练期没见过的值 = covariate shift**（`input_shift_by_year.png`）：
   - 前一天负电价半小时的占比：2010-2014 年几乎是 0，2025 年 **13.1%**。
   - 中午 demand / 全天平均：从 1.09 降到 0.82（rooftop solar）。
3. **为什么 LogReg 比 LightGBM 退化得快**：线性模型对没见过的大数值会线性外推。已核实：`neg_share_prev` 按训练期 scaler 标准化后，2014 年平均是 -0.06，**2025 年是 71.5**（离训练期平均值 71 个标准差）。仅这一个特征就让 LogReg 的 logit 平均增加 **+2.87**，比其他所有特征的变化加起来还大。结果 LogReg 把 62% 的半小时预测成 1（真实是 46%），class 0 的 recall 掉到 57%（`recall_by_year.png`）。树模型对超出训练范围的值只会落进最边上的分支，相当于"封顶"，不会外推。
4. **Frozen LightGBM 越来越偏向猜 0**：2016 年以后它只把约 30% 的半小时预测成 1（真实 39-46%），class 1 的 recall 掉到约 60%，class 0 的 recall 一直在 90% 左右。

### 2.5 Class balance 和类别比例变化（分类部分的核心）
- 每年 class 1 比例在 **38.7%（2020）到 51.9%（2026）** 之间，只是轻度不平衡（`class_share_by_year.png`）。
- `class_weight="balanced"` 的作用：2014 年影响很小且方向不一致（整个网格里加不加权重相差 -0.23 到 +0.21 个点；选中的 LightGBM 设置是 81.86 vs 81.70，差 0.16 个点；LogReg 加权重反而低 0.10-0.14 个点）；在 2015-2026 的 frozen 模拟里，LightGBM 75.25 → **75.84**，LogReg 74.95 → 75.31。作用来自提高 class 1 的 recall（60.7 → 62.9）。
- 按月看，类别比例和 gain 的相关性很弱（r = **-0.18**），所以**类别比例变化不是退化的主因**，日内形状的变化（2.4 第 1 点）才是。
- **Accuracy 和 balanced accuracy 的差别**：class 1 比例低的年份（如 2016、2020），accuracy 比 balanced accuracy 高约 3 个点，因为多猜 0 就能"白拿"accuracy。这就是 spec 和 live eval 用 balanced accuracy 的原因。
- **价格暴涨效应**（`spike_example.png`, `post_spike_days.csv`）：
  - 例子：2024-05-08 日均价 3554，中位数只有 262，第二天 **0%** 的半小时是 class 1。
  - 2015-2026 年有 125 天属于"前一天是暴涨日"（前一天不到 15% 的半小时高于均价）。这些天 class 1 只占 10%，accuracy 看着很高（LightGBM 90.9%），但 balanced accuracy 只有 **59.3%**，比 baseline（63.5%）还低。原因是 class 1 太少，每错一个影响很大。

### 2.6 Stage 3：最终窗口选择（`window_choice.png`）
所有候选都只用 2025-06-30 之前的数据训练，在 2025-07 到 2026-10 上测试（baseline 75.8%）：

| 窗口 | LightGBM | LogReg |
|---|---|---|
| 最近 1 年 | 80.65 | 80.00 |
| 最近 2 年 | 81.11 | 79.97 |
| **最近 3 年** | **81.30** | 80.02 |
| 最近 5 年 | 80.66 | 79.74 |
| 全部（2010-） | 80.58 | 78.63 |
| 全部 + 半衰期 1 年 | 81.22 | 79.98 |
| 全部 + 半衰期 2 年 | 81.28 | 79.82 |

- 选 **LightGBM + 最近 3 年**。注意：前几名之间只差约 0.1-0.2 个点，比随机波动还小，所以要说"选择不敏感"，不要说"3 年明显最好"。
- 用全部数据的 LogReg 最差（78.6），再次说明线性模型更容易被旧规律拖累。
- 用来选窗口的这段 holdout 也就不再是无偏估计了，live week 才是真正没见过的数据（spec Stage 3 的要求）。
- 最终包训练期：**2023-11-01 至 2026-10-31**（52,608 个半小时）。

---

## 3. 为什么选这两个模型（写 justification 用的要点）
- **Logistic Regression**：线性 family，简单、可解释、训练快，是有学习能力的模型里最好的下限对照。代价是只能学线性关系（`period` 用 one-hot 处理），而且会对超出训练范围的输入外推。
- **LightGBM**：tree boosting family，能学交互（例如"同样是凌晨，周末和工作日不一样"），对特征缩放不敏感，能直接处理 NaN；全量数据训练约 3 秒，不需要 subsample。代价是可解释性差，可能过拟合（所以设了 `min_child_samples=200`）。

---

## 4. 特征说明（37 个，全部只用第 D 天及以前的市场数据 + D+1 的天气和日历）

| 组 | 特征 | 为什么和"明天贵不贵"有关 |
|---|---|---|
| 昨天/上周同一时刻的位置 | `z_lag1`, `z_lag7`, `up_lag1`, `up_lag7`, `rank_lag1` | 日内形状每天相似；用"相对昨天均价的位置"而不是绝对价格，对价格水平漂移更稳 |
| 近 7 天的日内规律 | `up_share_7d`, `rank_mean_7d` | 比只看昨天更稳，单日异常的影响小 |
| 昨天是否异常（暴涨效应） | `skew_prev`, `share_above_prev`, `max_over_mean_prev`, `level_vs_typical`, `neg_share_prev` | 昨天有暴涨 → 阈值被拉高 → 明天大多是 0 |
| 邻州 | `vic_z_lag1`, `qld_z_lag1` | 三个州电网相连，价格经常一起动 |
| 需求形状 | `demand_rel_lag1` | 中午需求下降反映太阳能发电量 |
| 天气 D+1 及变化 | `{syd,mel,bne}_temp`, `_dtemp`, `_dsolar`, `_dtempmax`, `syd_solar`, `syd_cloud` | 明天比今天热 → 空调用电多 → 更可能高于今天均价；太阳大 → 中午便宜 |
| 日历 | `period`, `per_sin`, `per_cos`, `dow`, `weekend_or_hol`, `prev_weekend_or_hol`, `doy_sin`, `doy_cos` | 周末和节假日价格低；周一是拿来和周日的均价比，所以周一的 class 1 特别多（已核实：周一 64%，其他工作日 42-46%，周六 34%） |

**防 leakage（Methodology 也要用）**：`check_no_leakage()` 把 D+1 的市场数据隐藏后，特征完全不变；`predict_day()` 用 harness 的 `make_inputs` 得到的结果和训练时完全一致。

---

## 5. 要交接给组员的

| 给谁 | 什么 |
|---|---|
| **P5** | `p3_frozen_predictions.parquet`（已发）；`fit(..., halflife_days=...)` 新增了近期加权选项；**2.4 第 1 点的"日内形状翻转"是 concept drift 的证据**，可以放进 drift 部分 |
| **P4** | `class1_share_by_period_era.png` 和 `input_shift_by_year.png` 里的中午 demand 下降，可以和 day-type 的变化互相印证 |
| **P1** | `package_demo/`：price 部分可以直接用，demand 目前是 baseline 占位。注意：package 里多了一个 `price_features.py`，官方 harness 能 import 它（会把 package 文件夹加进 `sys.path`），但 spec 只列了 `model.py`、`train.py` 和 `artifacts/`。**请 P1 在 forum 确认可以带额外的 .py 文件**；不行的话就把 `price_features.py` 的内容贴进 `model.py`。 |
| **P2** | 把 demand 模型接进 `package_demo/model.py` 的占位部分 |

---

## 6. Live-week forecast（price 部分）

**做法（报告里要写清楚推理过程）：** 最终模型在 10-31 训练完，12-07 到 12-13 才被评估，中间隔了约 5 周。为了模拟这种情况：2023-01 到 2026-10 的每个月，都用"那个月开始前 5 周为止"的最近 3 年数据重新训练，然后按周（周一到周日）打分，一共 161 周。单周 balanced accuracy 和单周 gain 的分布，就是对"一周"的预测区间。

| | 全部 161 周 | 2025-2026（76 周） | 11-1 月（36 周） | 夏季 12-2 月（38 周） |
|---|---|---|---|---|
| Balanced acc. 中位数 | 81.7% | 81.2% | 83.1% | 80.7% |
| 95% 区间 | 66.3 – 93.6 | 66.2 – 95.9 | 69.4 – 89.5 | 69.7 – 88.7 |
| Gain 中位数（pp） | 4.3 | 3.9 | 5.4 | 5.6 |
| Gain 95% 区间 | -3.1 – 15.5 | -3.4 – 15.3 | -3.4 – 17.4 | -3.3 – 13.4 |
| P(gain > 0) | 84% | 80% | 81% | 79% |
| 期望 live 分数（满分 5） | 2.7 | 2.6 | 2.8 | 2.9 |

**可以写的预测：** 中位数约 81%，95% 区间大约 66–94%；比 baseline 高约 4-5 个点，但大约 1/5 的概率输给 baseline。

**可能让预测出错的原因（要写进报告）：**
- 单周只有 7 天，波动本来就大，区间很宽是正常的。
- 12 月是夏天：热浪会带来价格暴涨，暴涨后第二天几乎全是 class 0，这类日子 balanced accuracy 很低（2.5 节）。
- 窗口选择用了 2025-2026 的 holdout，所以这个估计略偏乐观。
- 天气在评估时用的是真实再分析数据（spec 说明的理想化设定），和真实部署相比偏乐观。
- 新的结构变化（比如电池储能大量上线，压低晚高峰电价）可能让日内形状再变一次。
- 这个区间只来自 2023-2026 的周，默认未来和最近几年相似。

---

## 7. 你接下来要做的（按顺序）

1. **11/8-11/9**：按顺序跑一遍 `01`→`07`（约 8 分钟），对着本文件把每个数字找到出处。
2. **11/10**：把 `package_demo/` 交给 P1，提醒 extra .py 的问题；问 P2 demand 什么时候能接上。**11/12 的 practice run** 可以先用这个 demo 包测试流程。
3. **11/11-11/14**：写报告的 Classification 部分（建议正文放 3-4 张图：`frozen_by_year`、`recall_by_year` 或 `class1_share_by_period_era`、`week_worst_2025`、`window_choice`；其他放附录）。
4. **11/15-11/17**：和 P5 对齐 adaptation 的结论。如果 P5 的结果显示"drift 触发重训"或"半衰期加权"更好，最终策略以团队结论为准，改 `package_demo/train.py` 里的窗口就行。
5. **11/18-11/19**：写 live-week forecast 的 price 部分（§6）；practice run 2 用最终包。
6. 有任何改动，重跑 `04_export_for_p5.py` 并通知 P5。

---

## 8. Exam 可能会问（用大白话准备）

- **为什么用 balanced accuracy 不用 accuracy？** 类别不平衡时，多猜多数类就能拿高 accuracy；balanced accuracy 是两类 recall 的平均，"全猜 0"只能得 50%。
- **为什么不能 random shuffle 切分？** 会用到未来的数据来预测过去（leakage），而且测不出模型随时间退化。
- **Covariate shift 和 concept drift 的区别？** 前者是输入 X 的分布变了（比如负电价变多），后者是 X 到 Y 的关系变了（同样是凌晨 4 点，以前几乎从不高于均价，现在接近一半会高于）。
- **为什么树模型比线性模型退化得慢？** 线性模型对超出训练范围的输入会一直外推；树模型只会落在最边缘的叶子，相当于封顶。
- **class_weight="balanced" 做了什么？** 让少数类样本在训练时权重更大，模型更不愿意漏判少数类，代价是多数类的 recall 稍微下降。
- **为什么最终用最近 3 年而不是全部数据？** 市场规律变了，太旧的数据教给模型的是过时的规则；但 1 年又太少、噪声大。3 年和 2 年的差别其实很小。

---

## 9. 11/18 更新：排序 bug 和报告改动

**排序 bug（price 结果在不同电脑上有细微差别的原因）**
- `price_features.py` 里的 `_rank_within_day()` 用默认 `argsort` 计算一天内的价格排名。数据里 6148 天中有 3352 天存在价格完全相同的半小时；遇到并列时，默认排序的先后顺序取决于 CPU（AVX-512 和其他 CPU 不同），所以 `rank_lag1`、`rank_mean_7d` 在不同电脑上会有细微差别。
- 影响：P1 最终包里 price 模型重训后不能逐字节复现；P5 的 frozen price BA 是 75.89%，本文件是 75.84%。
- 处理方式：
  - **分析代码（p3/）不改**，以便复现报告里的数字。测试过：改成稳定排序后，大部分数字变化在 0.1 个点以内，但 Stage 1 里前两名超参数原本只差 0.01 个点，第一名会换人（500 树/63 叶 → 200 树/31 叶），按年的 frozen 结论也会跟着变。
  - **最终提交包（p1/features.py）改成 `argsort(kind="stable")` 并重新训练 artifacts**，已通过 check_submission，在任何电脑上都能完全复现。
- Exam 可能问到：这说明 Stage 1 里几个最好的超参数之间差距小于随机噪声，"选哪一个"并不重要；选择结果对数据的细微变化不稳健。

**报告改动（为了压缩篇幅）**
- VI.A 里原来的合并图 Fig. 12 只保留 (b)（`p3_class1_by_period.pdf`）。(a) 的按年 frozen 结果和 P5 的 Fig. 8、Table 3 重复，删掉后正文直接用数字说明。
