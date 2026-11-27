# P3 (price direction) → P5 交接说明

状态：**可运行版本**（Stage 1 已选好超参数，后续如果改动会通知你）。
所有代码在 Python 3.11 + `requirements.txt` 指定版本下测试通过。

---

## 1. 训练和预测接口（`p3_api.py`）

```python
from p3_api import load_csv, fit, predict

df = load_csv("nem_weather_halfhourly_2010_2026.csv")    # 和 harness/dayahead.load_dataset 一样

# 训练：传入原始 CSV 的行（任意时间段）
model = fit(df.loc[:"2015-01-01 00:00"], model_name="lgbm")   # 2010-2014 → frozen 模型

# 预测：start..end 每一天的 48 个半小时（df 需要包含到 end 为止的数据，多了也没关系）
out = predict(model, df, start="2015-01-01", end="2026-10-31")
# out 列: timestamp, model, y_true, y_pred, c_true, c_pred, c_prob   （按 timestamp 排序）
```

| 函数 | 说明 |
|---|---|
| `fit(train_df, model_name="lgbm", params=None, seed=0, train_start=None, halflife_days=None)` | `model_name`: `"lgbm"`（**selected model**）或 `"logreg"`。`params=None` 用 2014 年选出的超参数。`halflife_days` 可选，用于近期加权（例如 730 = 两年前的数据权重减半）。返回的对象里包含所有要拟合的东西（scaler、one-hot、模型），**调用一次 fit = 一次 retraining**。 |
| `predict(model, df, start, end, label=None)` | 每天的特征只用前几天的市场数据 + 当天天气和日历，不会泄漏。`label` 可以改 `model` 列的名字（例如 `"lgbm_window3y"`）。 |
| `predict_day(model, history, weather_next)` | 给 P1 的 `Forecaster.predict` 用，输入格式和 harness 一样。 |

**重训示例（3 年 sliding window，在 2022-12-31 结束时重训，从 2023-01-01 开始生效）：**

```python
# 多带 10 天历史，让窗口第一天也有完整的 lag 特征
window = df.loc["2019-12-22":"2023-01-01 00:00"]
m = fit(window, "lgbm", train_start="2020-01-01")
out = predict(m, df, "2023-01-01", "2023-12-31", label="lgbm_window3y")   # 2023 balanced acc 80.85%
```

- 在第 D 天结束时重训，只能用到 D 天为止的数据：`df.loc[:"<D+1> 00:00"]`（00:00 那一行属于第 D 天）。
- 按日期切片多带进来的不完整天会被自动丢掉，不用手动处理。
- 运行时间（2 CPU）：LightGBM 在 5 年数据上 fit 约 3 秒，logreg 约 0.4 秒；预测 12 年约 20 秒。

## 2. 运行依赖

- 需要的文件：`price_features.py`（特征）、`p3_models.py`（模型定义和超参数）、`p3_api.py`（接口）。三个文件放在同一个文件夹。
- 用到的包：`numpy`, `pandas`, `scikit-learn`, `lightgbm`, `holidays`（版本都按 `requirements.txt`）。
- **不依赖 P1 的 `features.py`**，P3 有自己的特征函数 `price_features.build_table()`。P1 统一 pipeline 时可以直接 import 它。
- 特征（37 个，全部用第 D 天及之前的市场数据 + D+1 天的天气和日历）：
  - 第 D 天和 D-6 天同一半小时的价格相对阈值的位置：`z_lag1`, `z_lag7`, `up_lag1`（= baseline 1）, `up_lag7`（= baseline 2）, `rank_lag1`
  - 过去 7 天每个半小时在当天的位置：`up_share_7d`, `rank_mean_7d`
  - 第 D 天是否异常（价格暴涨效应）：`skew_prev`, `share_above_prev`, `max_over_mean_prev`, `level_vs_typical`, `neg_share_prev`
  - 邻州和需求：`vic_z_lag1`, `qld_z_lag1`, `demand_rel_lag1`
  - D+1 的天气和相对 D 的变化：`{syd,mel,bne}_temp`, `_dtemp`, `_dsolar`, `_dtempmax`, `syd_solar`, `syd_cloud`
  - 日历：`period`, `per_sin`, `per_cos`, `dow`, `weekend_or_hol`, `prev_weekend_or_hol`, `doy_sin`, `doy_cos`（NSW 节假日来自 `holidays` 包）

## 3. Frozen 模型预测结果

文件：`outputs/p3_frozen_predictions.parquet`

| 列 | 说明 |
|---|---|
| `timestamp` | 半小时区间的**结束时刻**（和 harness 一致，AEST 无夏令时） |
| `model` | `lgbm`, `logreg`, `baseline_yesterday`, `baseline_lastweek` |
| `y_true`, `y_pred` | NaN（demand 是 P2 的任务） |
| `c_true`, `c_pred` | 0/1，target 定义和 `harness/dayahead.targets` 一致（已逐日核对） |
| `c_prob` | 模型预测为 1 的概率（baseline 为 NaN），想画 ROC 或调阈值时可以用 |
| `split` | `valid`：2014 年，模型只用 2010-2013 训练；`simulation`：2015-01-01 至 2026-10-31，模型用 2010-2014 重新拟合（frozen） |

按 `timestamp, model` 排序。每个模型 valid 17,520 行，simulation 207,456 行（4,322 天 × 48）。

结果核对（balanced accuracy %）：

| | 2014 valid | 2015-2026 simulation |
|---|---|---|
| baseline_yesterday | 73.99 | 73.42 |
| baseline_lastweek | 74.28 | 70.42 |
| logreg | 79.78 | 74.95 |
| **lgbm** | **81.86** | **75.84** |

按年份看（`outputs/frozen_by_year.csv`），frozen lgbm 在 2023-2025 年输给了 baseline_yesterday，2025 年 logreg 掉到 70.6%，可以作为 degradation 的证据。

## 4. 实验设置

| 项目 | 设置 |
|---|---|
| Target | `c = 1[P(D+1,t) > 第 D 天 NSW 均价]` |
| Stage 1 训练期 | 2010-01-09 至 2013-12-31（前 8 天 lag 特征不完整，丢掉） |
| Stage 1 验证期 | 2014-01-01 至 2014-12-31，用 **balanced accuracy** 选超参数 |
| Frozen 模型 | 用选好的超参数在 2010-01-09 至 2014-12-31 上重新拟合 |
| 模拟期 | 2015-01-01 至 2026-10-31，不更新 |
| LightGBM 超参数 | `n_estimators=500, num_leaves=63, learning_rate=0.03, min_child_samples=200, class_weight="balanced", subsample=0.8 (subsample_freq=1), colsample_bytree=0.8` |
| LogReg 超参数 | `C=0.01, class_weight=None, max_iter=2000`；数值特征 `StandardScaler`，`period` 和 `dow` 做 one-hot |
| 分类阈值 | 概率 ≥ 0.5 → 1 |
| 随机种子 | LightGBM `random_state=0`（`fit(seed=...)` 可以改），同一种子两次结果完全一致（已验证）；logreg 是确定性的 |
| 调参网格 | logreg: C ∈ {0.01, 0.1, 1} × class_weight ∈ {None, balanced}；lgbm: n_estimators ∈ {200, 500, 1000} × num_leaves ∈ {15, 31, 63} × class_weight ∈ {None, balanced}（全部结果在 `outputs/stage1_grid.csv`） |
| 缺失值 | 数据集本身没有缺失值。只有前 8-9 天因为 lag 特征不完整而缺失，训练时直接丢掉这些行。LightGBM 原生支持 NaN；logreg 预测时用 0 填充作保险（实际上 2010 年 1 月之后不会触发）。 |
| Leakage 检查 | `price_features.check_no_leakage()`：把 D+1 天的市场数据藏起来后特征不变（已在多个日期验证）；`predict_day` 用 harness 的 `make_inputs` 得到的结果和批量预测完全一致 |
