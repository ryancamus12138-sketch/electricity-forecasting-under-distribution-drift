# P2 Demand regression：完成清单 + 结果笔记

所有数字来自 `outputs/` 里的文件，按 `README_P2.md` 的顺序重跑脚本就能复现（Python 3.11 + `requirements.txt` 版本，seed 0）。

---

## 1. 对照 rubric：P2 要交付什么，做到哪了

| 要求（spec Table 2） | 状态 | 证据（`outputs/` 里） |
|---|---|---|
| ≥2 个不同 family 的回归模型 | ✅ Ridge（linear）+ LightGBM（tree boosting） | `stage1_validation.csv` |
| 有理由的 feature engineering（含 lag 和天气） | ✅ 29 个特征，无 leakage；消融实验证明每组都有用 | `ablation.csv`, `feature_importance.png` |
| Temporal validation | ✅ 2010-2013 训练 / 2014 验证 / 2015-2026 模拟 | `stage1_grid.csv` |
| 系统对比两个 baseline | ✅ 按年、按月 | `frozen_by_year.png`, `frozen_monthly.png`（CI 由 P5 做） |
| 预测 vs 真实值随时间的图 | ✅ | `week_valid_2014.png`, `week_worst_2025.png` |
| 分析性能差异和退化 | ✅ | `error_by_period_era.png`, `frozen_by_year_full.csv` |
| Stage 3 最终模型选择 | ✅ LightGBM，最近 2 年 | `window_choice.png/.csv`, `final_config.json` |
| Live-week forecast（demand 部分） | ✅ | `liveweek_forecast.csv`, `liveweek_I_hist.png` |
| 给 P5 的接口和 frozen 预测 | ✅ | `p2_api.py`, `p2_frozen_predictions.parquet`, `HANDOFF_P5.md` |

---

## 2. 主要发现（带数字）

### 2.1 Stage 1：模型能打败 baseline
- 2014 验证集 MAPE：baseline 昨天 **4.94%**，上周 4.93%；Ridge **3.22%**；LightGBM **1.99%**（误差比 baseline 少 60%）。MAE：394 / 401 / 251 / 160 MW。
- 选出的超参数：LightGBM `n_estimators=1000, num_leaves=63, learning_rate=0.05, min_child_samples=100`；Ridge `alpha=100`。
- Ridge 的 alpha 从 0.1 到 1000，MAPE 都在 3.22-3.24%：约 7 万行训练数据，正则化强度影响很小。
- LightGBM 网格里 2.00-2.13%，对超参数不敏感。

### 2.2 为什么 baseline 很难打败
- 用电量每天的形状和水平都很稳定，"照抄昨天"已经包含了当前的用电水平和日内形状。
- Feature importance（gain）：`lag7` 46%，`lag1` 26%，`mean7_slot` 13%。模型本质上是"在 baseline 上做修正"。
- `lag7`（上周同一天）单独当 baseline 并不比昨天好，但在模型里最重要：它带来**同一个星期几**的作息模式，`lag1` 再修正最近的水平，天气和日历修正剩下的部分。
- baseline 出错的地方正是模型赢的地方：工作日和周末切换、节假日、天气突变。

### 2.3 特征消融（2014 MAPE，全部特征时 LightGBM 1.99%，Ridge 3.22%）

| 去掉 | LightGBM | Ridge |
|---|---|---|
| lag 用电量 | 6.41（+4.42） | 7.92（+4.70） |
| 日历 | 3.42（+1.43） | 3.93（+0.71） |
| 天气（D+1） | 2.70（+0.71） | 3.32（+0.10） |
| 只去掉节假日 | 2.21（+0.22） | 3.37（+0.15） |

天气对 Ridge 帮助很小，对 LightGBM 帮助大：温度和用电量是 U 形关系，树模型能自动学到，线性模型只能靠手工的 heat/cool degree 特征。

### 2.4 Frozen 模型的退化
- 2015-2026 总体 MAPE：LightGBM 4.12%，Ridge 5.20%，baseline 昨天 6.15%，上周 7.42%。
- LightGBM：2015 年 2.05% → 2025 年 7.42%；对 baseline 的领先从 3.3 个点缩到 0.65 个点。
- Ridge：2023 年起和 baseline 差不多，2024、2025 年比 baseline 还差（7.32 vs 7.30，8.12 vs 8.07）。
- 按月：142 个月里 frozen LightGBM 有 13 个月输给 baseline 昨天，集中在最近几年。
- **系统性高估**：LightGBM 的平均误差（预测 − 真实）从 2015 年 +72 MW 涨到 2025 年 +225 MW；baseline 一直接近 0（它每天都用最新数据）。

### 2.5 退化的原因：中午的屋顶光伏
- Frozen LightGBM 在 11:00-14:30：2015-2016 年 MAPE 2.9%、平均高估 126 MW；**2024-2026 年 MAPE 19.0%、平均高估 817 MW**（`error_by_period_era.png`）。夜间误差几乎没变。
- 屋顶光伏发的电不经过电网，所以中午的 operational demand 下降。2010-2014 年没有这个现象，模型学到的是"中午用电高"。
- 这是 **concept drift** 的证据：同样的天气和日历（X），中午的用电量（Y）变低了，P(Y|X) 变了。
- **树模型不能外推**：`week_worst_2025.png`（2025-12-29 那一周，LightGBM MAPE 21%）里 LightGBM 中午的预测停在约 6000 MW 下不去，真实值低到约 3000 MW。树模型的预测是训练样本叶子的平均值，不会低于训练期见过的范围。Ridge 能外推，但它的系数也是 2010-2014 年的关系，所以同样不准。

### 2.6 Stage 3：最终窗口选择（`window_choice.png`）
所有候选都只用 2025-06-30 之前的数据训练，在 2025-07 至 2026-10 上测试（baseline 7.62%）：

| 窗口 | LightGBM | Ridge |
|---|---|---|
| frozen（2010-2014） | 7.29 | 7.93 |
| 最近 1 年 | 3.69 | 5.01 |
| **最近 2 年** | **3.53** | 5.06 |
| 最近 3 年 | 3.58 | 5.18 |
| 最近 5 年 | 3.62 | 5.37 |
| 全部（2010-） | 3.75 | 6.18 |
| 全部，半衰期 1 年 | 3.66 | 5.14 |

- 只要用了最近的数据，MAPE 就减半；窗口长度之间差别不大（3.53-3.75）。
- 选 2 年：最好，而且包含两个完整的夏天。
- 注意：这个选择用了 2025-2026 的结果，所以这些数字不再是对未来的无偏估计（spec Stage 3 的要求，报告里要说明）。

---

## 3. Live-week 预测（报告第 5 节，demand 部分）

方法（`05_final_model_and_liveweek.py`）：最终模型训练到 10 月 31 日，在 12 月 7-13 日评估，中间隔了约 5 周。用 rolling origin 模拟同样的情况：2023-01 至 2026-10 每个月，用这个月开始前 5 周为止的最近 2 年数据训练，再按周（周一到周日）评估。共 161 周。

| | 所有周 | 11-1 月的周 |
|---|---|---|
| 周 MAPE 中位数 | 3.38% | 4.24% |
| 周 MAPE 95% 范围 | 2.08-5.93% | 2.89-10.29% |
| I 中位数 | 51.3 | 47.7 |
| I 95% 范围 | 15.1-66.7 | 15.9-63.6 |
| I ≥ 40（5 分）的比例 | 82.6% | 77.8% |
| 平均 live 分 | 4.65 / 5 | 4.58 / 5 |

和 live week 最像的周（12 月第二周）：2023-12-11 MAPE 4.60%（I 45），2024-12-09 4.38%（I 36），2025-12-08 4.23%（I 49）。

**建议写的预测**：MAPE 约 4-5%，95% 区间约 3-10%；I 约 45，大概率 ≥ 40。

**可能让预测不准的原因**：
- 天气用的是再分析数据（相当于完美的天气预报），真实部署时只有预报，误差会更大；
- 热浪：12 月可能出现极端高温，用电突然升高；
- 一周只有 336 个半小时，而且同一天内的误差高度相关，运气成分大；
- 圣诞周的误差明显更大（2024-12-23 I 只有 8，2025-12-22 为 25），live week 在圣诞前，影响较小；
- 2026-11 以后如果屋顶光伏或电池继续快速增长，用电模式会继续漂移。

---

## 4. 还可以做的（时间够再做）
- LightGBM 最好的 `n_estimators=1000` 在网格边缘，可以试 1500 / 2000（网格里 300→1000 只提升了 0.07 个点，预计提升很小）。
- 把预测目标改成 `y(D+1,t) - y(D,t)`（相对昨天的变化），检查对 drift 是否更稳。
