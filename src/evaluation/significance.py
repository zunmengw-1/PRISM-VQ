"""Phase 5 统计显著性检验工具：Moving Block Bootstrap (10K) 与 Newey-West HAC 检验。

金融统计学说明：
- 本文预测目标为 5 日远期收益（t+1 至 t+5），相邻交易日的每日 RankIC 序列存在天然的
  4–5 阶移动平均重叠自相关（MA(4) 相关性）；
- 若直接使用普通独立同分布 t 检验或普通 Bootstrap，会严重低估标准误、虚高显著性；
- 因此我们严格对齐论文 Table 1 口径，采用块长 block_len=5 交易日、10,000 次重采样的
  Moving Block Bootstrap 检验每日 RankIC 差值序列 d_t = RankIC_A(t) - RankIC_B(t)，
  并同时提供 Newey-West HAC（Heteroskedasticity and Autocorrelation Consistent）t 检验
  作为参数化交叉验证。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def moving_block_bootstrap_test(
    series_a: np.ndarray,
    series_b: np.ndarray,
    block_len: int = 5,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float | str]:
    """执行 Moving Block Bootstrap 检验 H0: E[RankIC_A - RankIC_B] = 0。

    参数：
        series_a   : 主模型（如 PRISM-VQ）逐日 RankIC 序列，形状 (T,)
        series_b   : 对比模型（Baseline 或消融变体）逐日 RankIC 序列，形状 (T,)
        block_len  : 连续时间块长度（默认 5 交易日，覆盖 5 日重叠收益自相关）
        n_resamples: 重采样次数（默认 10,000，与论文 Table 1 保持一致）
        seed       : 固定随机种子，确保 p 值 100% 可复现
    返回：
        含均值差、Bootstrap 标准误、95% 置信区间、单侧/双侧 p 值与显著性星标的字典
    """
    a = np.asarray(series_a, dtype=np.float64)
    b = np.asarray(series_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"两条序列长度必须一致，收到 {a.shape} vs {b.shape}")

    # 计算逐日差值序列并过滤可能存在的 NaN
    diff = a - b
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    if n < block_len * 2:
        raise ValueError(f"有效交易日数 ({n}) 过短，无法执行块长 {block_len} 的 Block Bootstrap")

    obs_mean = float(np.mean(diff))
    # 中心化差值序列，使其精确满足零假设 H0: E[d*] = 0
    centered = diff - obs_mean

    # 构造全部长度为 block_len 的连续重叠块索引矩阵（共 n - block_len + 1 个候选块）
    n_blocks_avail = n - block_len + 1
    n_blocks_draw = int(np.ceil(n / block_len))
    offsets = np.arange(block_len, dtype=np.int64)[None, :]  # (1, L)

    rng = np.random.default_rng(seed)
    # 分批向量化采样（每批 2,000 次），兼顾极速与低内存占用
    boot_null_means = np.empty(n_resamples, dtype=np.float64)
    boot_raw_means = np.empty(n_resamples, dtype=np.float64)
    batch_sz = 2000
    for start in range(0, n_resamples, batch_sz):
        end = min(start + batch_sz, n_resamples)
        cur = end - start
        # 随机抽取每条重采样路径的块起始索引，形状 (cur, n_blocks_draw)
        starts = rng.integers(0, n_blocks_avail, size=(cur, n_blocks_draw))
        # 展开每个块内部连续 block_len 个位置，截取至原序列长度 n
        idx = (starts[:, :, None] + offsets[None, :, :]).reshape(cur, -1)[:, :n]
        boot_null_means[start:end] = centered[idx].mean(axis=1)
        boot_raw_means[start:end] = diff[idx].mean(axis=1)

    # 双侧 p 值：零假设分布下 |mean*| >= |obs_mean| 的比例（加 1 避免精确 0）
    p_two_sided = float((np.sum(np.abs(boot_null_means) >= abs(obs_mean)) + 1) / (n_resamples + 1))
    # 单侧 p 值（检验 A > B）：零假设分布下 mean* >= obs_mean 的比例
    p_one_sided = float((np.sum(boot_null_means >= obs_mean) + 1) / (n_resamples + 1))

    ci_low, ci_high = np.percentile(boot_raw_means, [2.5, 97.5])
    # 显著性星标按双侧检验标注（与顶会论文规范一致）
    if obs_mean > 0 and p_two_sided < 0.001:
        stars = "***"
    elif obs_mean > 0 and p_two_sided < 0.01:
        stars = "**"
    elif obs_mean > 0 and p_two_sided < 0.05:
        stars = "*"
    else:
        stars = ""

    return {
        "n_days": int(n),
        "block_len": int(block_len),
        "n_resamples": int(n_resamples),
        "mean_a": float(np.mean(a[np.isfinite(a - b)])),
        "mean_b": float(np.mean(b[np.isfinite(a - b)])),
        "mean_diff": obs_mean,
        "boot_se": float(np.std(boot_raw_means, ddof=1)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value_two_sided": p_two_sided,
        "p_value_one_sided_a_gt_b": p_one_sided,
        "stars": stars,
    }


def newey_west_t_test(series_a: np.ndarray, series_b: np.ndarray, maxlags: int = 5) -> dict[str, float]:
    """Newey-West HAC 异方差自相关稳健 t 检验（与 Block Bootstrap 相互印证）。"""
    diff = np.asarray(series_a, dtype=np.float64) - np.asarray(series_b, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    # 对常数项做 OLS 回归并使用 HAC 协方差估计标准误
    ones = np.ones((len(diff), 1), dtype=np.float64)
    res = sm.OLS(diff, ones).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {
        "nw_mean_diff": float(res.params[0]),
        "nw_se": float(res.bse[0]),
        "nw_t_stat": float(res.tvalues[0]),
        "nw_p_value_two_sided": float(res.pvalues[0]),
    }


def compare_daily_ic_files(
    daily_csv_a: str | pd.DataFrame,
    daily_csv_b: str | pd.DataFrame,
    metric_col: str = "RankIC",
    block_len: int = 5,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """按日期精确内连接两个模型的逐日 IC 文件并执行双口径显著性检验。"""
    df_a = pd.read_csv(daily_csv_a) if not isinstance(daily_csv_a, pd.DataFrame) else daily_csv_a
    df_b = pd.read_csv(daily_csv_b) if not isinstance(daily_csv_b, pd.DataFrame) else daily_csv_b
    merged = pd.merge(
        df_a[["date", metric_col]],
        df_b[["date", metric_col]],
        on="date",
        suffixes=("_a", "_b"),
    ).sort_values("date")
    if len(merged) == 0:
        raise ValueError("两个逐日指标文件没有共同交易日！")
    xa = merged[f"{metric_col}_a"].to_numpy(dtype=np.float64)
    xb = merged[f"{metric_col}_b"].to_numpy(dtype=np.float64)
    res = moving_block_bootstrap_test(xa, xb, block_len=block_len, n_resamples=n_resamples, seed=seed)
    res.update(newey_west_t_test(xa, xb, maxlags=block_len))
    return res
