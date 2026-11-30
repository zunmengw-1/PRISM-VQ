"""统计学显著性检验与十分位分层归因单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.backtest import compute_decile_analysis  # noqa: E402
from src.evaluation.significance import moving_block_bootstrap_test, newey_west_t_test  # noqa: E402


def test_moving_block_bootstrap_detects_true_alpha_and_rejects_noise():
    """验证 10K Block Bootstrap 对强正向 alpha 给出极小 p 值，对零均值自相关噪声不误报。"""
    rng = np.random.default_rng(2026)
    n = 720
    # 构造具 5 日滑动平均自相关的基准日频 RankIC 噪声
    eps = rng.normal(0.0, 0.05, size=n + 5)
    ma5 = np.convolve(eps, np.ones(5) / 5.0, mode="valid")[:n]

    # 情形 1：零差值噪声 -> 应无法拒绝零假设 (p > 0.05)
    null_res = moving_block_bootstrap_test(ma5, np.zeros(n), block_len=5, n_resamples=2000, seed=42)
    assert null_res["p_value_two_sided"] > 0.05
    assert null_res["stars"] == ""

    # 情形 2：真实正向超额 +0.025 -> 双侧 p 值应高度显著 (< 0.001, '***')
    sig_res = moving_block_bootstrap_test(ma5 + 0.025, np.zeros(n), block_len=5, n_resamples=2000, seed=42)
    assert sig_res["p_value_two_sided"] < 0.001
    assert sig_res["stars"] == "***"
    nw = newey_west_t_test(ma5 + 0.025, np.zeros(n), maxlags=5)
    assert nw["nw_t_stat"] > 4.0 and nw["nw_p_value_two_sided"] < 0.001


def test_decile_analysis_monotonicity_on_linear_signal():
    """验证十分位分层检验在完美单调信号上给出 Spearman=1.0 与正向多空收益。"""
    rows = []
    for d in ["2024-01-02", "2024-01-03", "2024-01-04"]:
        scores = np.linspace(-1.0, 1.0, 100)
        rets = 0.05 * scores
        for i in range(100):
            rows.append({"date": d, "instrument": f"S{i:03d}", "score": scores[i], "raw_return": rets[i]})
    res = compute_decile_analysis(pd.DataFrame(rows), n_groups=10)
    assert res["monotonicity_spearman"] > 0.999
    assert res["top_minus_bottom_mean_5d"] > 0.08
