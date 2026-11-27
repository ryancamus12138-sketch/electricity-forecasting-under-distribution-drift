# P2 (demand) → P5 / P1 交接说明

状态：**完成版**（Stage 1、frozen 预测、Stage 3 窗口选择、live-week 预测都已完成）。接口和 P3 的 `p3_api.py` 完全同一个形状，可以用同一套代码跑两个任务。
所有代码在 Python 3.11 + `requirements.txt` 指定版本下运行。

---

## 1. 训练和预测接口（`p2_api.py`）

```python
from p2_api import load_csv, fit, predict

df = load_csv("nem_weather_halfhourly_2010_2026.csv")    # 和 harness/dayahead.load_dataset 一样

# 训练：传入原始 CSV 的行（任意时间段）
model = fit(df.loc[:"2015-01-01 00:00"], model_name="lgbm")   # 2010-2014 → frozen 模型

# 预测：start..end 每一天的 48 个半小时
out = predict(model, df, start="2015-01-01", end="2026-10-31")
# out 列: timestamp, model, y_true, y_pred, c_true, c_pred, c_prob   （c_* 为 NaN，按 timestamp 排序）
```

| 函数 | 说明 |
|---|---|
| `fit(train_df, model_name="lgbm", params=None, seed=0, train_start=None, halflife_days=None)` | `model_name`: `"lgbm"`（**selected model**）或 `"ridge"`。`params=None` 用 2014 年选出的超参数（`outputs/best_params.json`）。`halflife_days` 可选，近期加权。scaler、one-hot、模型都在返回的对象里，**调用一次 fit = 一次 retraining**。 |
| `predict(model, df, start, end, label=None)` | 每天的特征只用前几天的市场数据 + 当天天气和日历，不会泄漏。`label` 可以改 `model` 列的名字（例如 `"lgbm_window2y"`）。 |
| `predict_day(model, history, weather_next)` | 给 P1 的 `Forecaster.predict` 用，返回 48 个 demand 值（MW），输入格式和 harness 一样。 |

**重训示例（在 2022-12-31 结束时重训，用最近 3 年，从 2023-01-01 开始生效）：**

```python
window = df.loc["2019-12-22":"2023-01-01 00:00"]       # 多带 10 天历史，让窗口第一天也有完整的 lag 特征
m = fit(window, "lgbm", train_start="2020-01-01")
out = predict(m, df, "2023-01-01", "2023-12-31", label="lgbm_window3y")
```

- 在第 D 天结束时重训，只能用到 D 天为止的数据：`df.loc[:"<D+1> 00:00"]`（00:00 那一行属于第 D 天）。
- 运行时间：LightGBM 在 3 年数据上 fit 几秒到十几秒；Ridge 不到 1 秒。

## 2. 运行依赖

- 需要的文件：`demand_features.py`（特征）、`p2_models.py`（模型和超参数）、`p2_api.py`（接口），以及 `outputs/best_params.json`。放在同一个文件夹。
- 用到的包：`numpy`, `pandas`, `scikit-learn`, `lightgbm`, `holidays`（版本按 `requirements.txt`）。Mac 上 LightGBM 需要 `conda install -c conda-forge llvm-openmp`。
- **不依赖 P1 的 `features.py`**，P2 有自己的 `demand_features.build_table()`，"一天"的切法和 P3、harness 完全一致（时间戳减 30 分钟归日）。
- 特征 29 个，见 `README_P2.md`。

## 3. Frozen 模型预测结果

文件：`outputs/p2_frozen_predictions.parquet`

| 列 | 说明 |
|---|---|
| `timestamp` | 半小时区间的**结束时刻**（和 harness 一致） |
| `model` | `lgbm`, `ridge`, `baseline_yesterday`, `baseline_lastweek` |
| `y_true`, `y_pred` | NSW demand（MW） |
| `c_true`, `c_pred`, `c_prob` | NaN（price 是 P3 的任务） |
| `split` | `valid`：2014 年，模型只用 2010-2013 训练；`simulation`：2015-01-01 至 2026-10-31，模型用 2010-2014 重新拟合（frozen） |

按 `timestamp, model` 排序。每个模型 valid 17,520 行，simulation 207,456 行（4,322 天 × 48），和 P3 的行一一对应。

结果核对（MAPE %）：

| | 2014 valid | 2015-2026 simulation |
|---|---|---|
| baseline_yesterday | 4.935 | 6.15 |
| baseline_lastweek | 4.934 | 7.42 |
| ridge | 3.216 | 5.20 |
| **lgbm** | **1.989** | **4.12** |

按年份（`outputs/frozen_by_year.csv`）：frozen lgbm 从 2015 年 2.05% 涨到 2025 年 7.42%；ridge 从 2023 年起和 baseline_yesterday 差不多，2025 年更差（8.12 vs 8.07）。可以作为 degradation 的证据。

## 4. 实验设置

| 项目 | 设置 |
|---|---|
| Target | `y = NSW demand of D+1, half-hour t`（MW） |
| Stage 1 训练期 | 2010-01-08 至 2013-12-31（前 7 天 lag 特征不完整，丢掉） |
| Stage 1 验证期 | 2014-01-01 至 2014-12-31，用 **MAPE** 选超参数 |
| Frozen 模型 | 选好的超参数在 2010-2014 上重新拟合 |
| 模拟期 | 2015-01-01 至 2026-10-31，不更新 |
| LightGBM 超参数 | `n_estimators=1000, num_leaves=63, learning_rate=0.05, min_child_samples=100, subsample=0.8 (subsample_freq=1), colsample_bytree=0.8` |
| Ridge 超参数 | `alpha=100`；数值特征 `StandardScaler`，`period` 和 `dow` 做 one-hot |
| 随机种子 | LightGBM `random_state=0`（`fit(seed=...)` 可以改）；Ridge 是确定性的 |
| 调参网格 | ridge: alpha ∈ {0.1, 1, 10, 100, 1000, 3000, 10000}；lgbm: n_estimators ∈ {300, 600, 1000} × num_leaves ∈ {31, 63, 127}（全部结果在 `outputs/stage1_grid.csv`） |
| 缺失值 | 数据集本身没有缺失值。只有最开头约 7 天因为 lag 特征不完整而缺失，训练时直接丢掉这些行。LightGBM 原生支持 NaN；Ridge 预测时用列均值填充作保险（实际上 2010 年 1 月之后不会触发）。 |
| Leakage 检查 | `demand_features.check_no_leakage()`：把 D+1 天的市场数据藏起来后特征不变（2014-06-02、2020-12-25、2026-10-31 已验证）；两个 baseline 和 `harness/dayahead.baseline` 逐值一致 |

## 5. 给 P1：最终 demand 模型

**最终设置：LightGBM，最近 2 年（2024-11-01 至 2026-10-31），超参数同上，seed 0**，见 `outputs/final_config.json`。
窗口来自 `03_recent_window_check.py`：都用到 2025-06-30 为止的数据训练，在 2025-07 至 2026-10 上测试（baseline MAPE 7.62%）：
frozen 7.29% → 1 年 3.69% / **2 年 3.53%** / 3 年 3.58% / 5 年 3.62% / 全部 3.75%。

在 `train.py` 里：用 `p2_api.fit(...)` 按 `final_config.json` 训练到 2026-10-31，`joblib.dump` 保存；
在 `model.py` 里：`p2_api.predict_day(model, history, weather_next)` 得到 48 个 demand 值。
建议加一个保险：任何非有限值或不在 (0, 20000) 之间的值，换成昨天同一半小时的值（spec 里一天输出无效就算失败）。

## 6. 给 P5：adaptation 可以参考的结果

- 只用最近数据重训就能大幅改善：frozen 在 2025-07 至 2026-10 是 7.29%，用到 2025-06-30 的最近 2 年重训后是 3.53%（`outputs/window_choice.csv`）。
- 近期加权（`halflife_days=365`）在全部数据上 3.66%，和 1-2 年窗口差不多，可以作为一种 adaptation 策略。
- frozen 模型的退化主要在中午：2024-2026 年 11:00-14:30 平均高估 817 MW（2015-2016 年 126 MW），见 `outputs/error_by_period_era.png`。error-based detector 可以和这个对照。
