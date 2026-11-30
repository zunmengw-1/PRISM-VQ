"""Phase 5 Qlib 实盘化组合回测、多档敏感性、费率压力测试与十分位分层检验引擎。

严格遵循 A 股真实交易规则与论文第 5.1 & 5.4 节组合构建协议：
1. 执行撮合：Qlib TopkDropoutStrategy(topk=K, n_drop=N, risk_degree=0.95)，
   严格内置 1 日滞后（shift=1，t 日收盘信号于 t+1 日收盘成交，0 日内偷价）；
2. 市场微观摩擦：100 股整数手限制、±9.5% 涨跌停无法成交过滤、默认买 5bps / 卖 15bps；
3. 全面风险收益归因：
   - 绝对指标：年化收益（几何/对数双口径）、年化波动率、最大回撤（MDD）、夏普比率（SR）、
     索提诺比率（Sortino）、卡玛比率（Calmar）、日均双边换手率；
   - 超额归因（对标沪深 300 基准 SH000300）：年化超额收益、信息比率（IR）、超额最大回撤；
4. 稳健性压力测试：
   - 持仓宽度敏感性：K ∈ {30, 40, 50}（对标论文 Table 3）；
   - 交易成本压力测试：1×（5/15 bps）、2×（10/30 bps）、3×（15/45 bps）；
5. 因子十分位分层测试（Decile Monotonicity）：每日按预测得分将 300 只成分股均分为 10 组，
   检验第 10 组（最高分）至第 1 组（最低分）远期收益的单调性与多空收益差。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import qlib
from qlib.contrib.evaluate import backtest_daily
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
from qlib.data import D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.models.config import resolve_qlib_provider  # noqa: E402

DEFAULT_PROVIDER = resolve_qlib_provider()
INITIAL_CASH = 100_000_000.0  # 1 亿人民币初始资金（与 Qlib 标准基准一致）


def init_qlib_once(provider_uri: Path = DEFAULT_PROVIDER) -> None:
    """初始化本地 Qlib 只读数据引擎（单线程安全模式）。"""
    qlib.init(
        provider_uri=str(provider_uri.resolve()),
        region="cn",
        kernels=1,
        joblib_backend="threading",
        dataset_cache=None,
        expression_cache=None,
    )


def compute_decile_analysis(pred_df: pd.DataFrame, n_groups: int = 10) -> dict:
    """每日横截面 10 分位分组检验（评估因子排序单调性与多空价差）。"""
    df = pred_df[["date", "instrument", "score", "raw_return"]].dropna(subset=["raw_return"]).copy()
    # 每日按 score 升序分箱为 0..9（9 为最高预测组，0 为最低预测组）
    df["group"] = (
        df.groupby("date")["score"]
        .transform(lambda s: pd.qcut(s.rank(method="first"), q=n_groups, labels=False))
        .astype(int)
    )
    # 计算每个交易日各组的等权平均 5 日远期收益
    daily_grp = df.groupby(["date", "group"])["raw_return"].mean().unstack("group").sort_index()
    group_means = {f"G{g + 1}": float(daily_grp[g].mean()) for g in range(n_groups)}
    ls_daily = daily_grp[n_groups - 1] - daily_grp[0]

    # 计算组号 1..10 与各组平均收益的 Spearman 等级相关系数（衡量严格单调性）
    from scipy.stats import spearmanr

    mono_rho = float(spearmanr(np.arange(1, n_groups + 1), [group_means[f"G{g+1}"] for g in range(n_groups)]).statistic)
    return {
        "n_groups": n_groups,
        "group_mean_5d_return": group_means,
        "top_minus_bottom_mean_5d": float(ls_daily.mean()),
        "top_minus_bottom_ir": float(ls_daily.mean() / ls_daily.std(ddof=0)) if ls_daily.std(ddof=0) > 0 else 0.0,
        "monotonicity_spearman": mono_rho,
    }


def run_qlib_topk_backtest(
    pred_csv: Path,
    topk: int = 30,
    n_drop: int = 5,
    buy_fee: float = 0.0005,
    sell_fee: float = 0.0015,
    benchmark: str = "SH000300",
    risk_degree: float = 0.95,
) -> tuple[dict, pd.DataFrame]:
    """在已初始化的 Qlib 环境中执行单次 TopkDropoutStrategy 实盘化回测。"""
    df = pd.read_csv(pred_csv, usecols=["date", "instrument", "score"], parse_dates=["date"])
    if df.empty or not np.isfinite(df["score"].to_numpy()).all():
        raise ValueError(f"预测文件为空或包含非有限值: {pred_csv}")

    score = (
        df.rename(columns={"date": "datetime"})
        .set_index(["datetime", "instrument"])["score"]
        .sort_index()
    )
    if not score.index.is_unique:
        raise ValueError(f"预测文件存在重复 (date, instrument): {pred_csv}")

    # 校验信号日历连续并推算次日撮合执行区间（严格 shift=1 防未来泄露）
    calendar = pd.DatetimeIndex(D.calendar(freq="day"))
    signal_days = score.index.unique("datetime").sort_values()
    locs = calendar.get_indexer(signal_days)
    if (locs < 0).any() or np.any(np.diff(locs) != 1):
        raise ValueError("预测信号必须覆盖连续的 Qlib 交易日")
    if locs[-1] + 1 >= len(calendar):
        raise ValueError(f"最后一个信号日 {signal_days[-1].date()} 之后缺少次日执行行情")

    exec_days = calendar[locs + 1]
    symbols = list(score.index.unique("instrument"))
    start_exec, end_exec = exec_days[0], exec_days[-1]

    # TopkDropoutStrategy 内部默认对 signal 取 shift=1，因此直接喂入原始信号日期
    strategy = TopkDropoutStrategy(
        signal=score, topk=topk, n_drop=n_drop, risk_degree=risk_degree
    )
    report, positions = backtest_daily(
        start_time=start_exec,
        end_time=end_exec,
        strategy=strategy,
        account=INITIAL_CASH,
        benchmark=benchmark,
        exchange_kwargs=dict(
            codes=symbols,
            deal_price="close",
            limit_threshold=0.095,
            open_cost=buy_fee,
            close_cost=sell_fee,
            min_cost=0.0,
        ),
    )

    report.index = pd.DatetimeIndex(report.index)
    if not report.index.equals(exec_days):
        raise RuntimeError("Qlib 回测报告日期与严格次日执行日历不匹配！")

    # 核对净值自洽恒等式：(1 + (return - cost)).cumprod() == account / INITIAL_CASH
    report["signal_date"] = signal_days
    report["holdings"] = [len(positions[d].get_stock_list()) for d in report.index]
    report["net_return"] = report["return"] - report["cost"]
    report["net_nav"] = report["account"] / INITIAL_CASH
    np.testing.assert_allclose((1.0 + report["net_return"]).cumprod(), report["net_nav"], rtol=1e-7)

    # 计算基准净值与逐日超额收益（策略净收益 - 沪深 300 基准收益）
    report["bench_nav"] = (1.0 + report["bench"]).cumprod()
    report["excess_return"] = report["net_return"] - report["bench"]
    report["excess_nav"] = (1.0 + report["excess_return"]).cumprod()

    # 按对数收益口径（对齐官方 utils/metric.py）与几何复利口径双双汇报
    r_net = report["net_return"].to_numpy(dtype=np.float64)
    g_log = np.log1p(r_net)
    nav_curve = np.r_[1.0, report["net_nav"].to_numpy(dtype=np.float64)]
    drawdown = 1.0 - nav_curve / np.maximum.accumulate(nav_curve)
    mdd = float(drawdown.max())

    # 对数口径年化收益/波动/夏普/索提诺/卡玛（与官方 metric.py 对齐）
    ar_log = float(g_log.mean() * 252.0)
    ar_geom = float(np.expm1(ar_log))
    ann_std = float(g_log.std(ddof=1) * np.sqrt(252.0))
    sharpe = float(ar_log / ann_std) if ann_std > 0 else 0.0
    downside = g_log[g_log < 0.0]
    down_std = float(downside.std(ddof=1) * np.sqrt(252.0)) if len(downside) > 1 else 0.0
    sortino = float(ar_log / down_std) if down_std > 0 else 0.0
    calmar = float(ar_geom / mdd) if mdd > 0 else 0.0

    # 相对基准超额绩效指标
    r_exc = report["excess_return"].to_numpy(dtype=np.float64)
    g_exc = np.log1p(r_exc)
    exc_nav_curve = np.r_[1.0, report["excess_nav"].to_numpy(dtype=np.float64)]
    exc_mdd = float((1.0 - exc_nav_curve / np.maximum.accumulate(exc_nav_curve)).max())
    exc_ar_geom = float(np.expm1(g_exc.mean() * 252.0))
    exc_vol = float(g_exc.std(ddof=1) * np.sqrt(252.0))
    info_ratio = float((g_exc.mean() * 252.0) / exc_vol) if exc_vol > 0 else 0.0

    # 基准自身表现（用于直观展示大盘熊/震荡市背景下的绝对与超额价值）
    g_bench = np.log1p(report["bench"].to_numpy(dtype=np.float64))
    bench_nav_curve = np.r_[1.0, report["bench_nav"].to_numpy(dtype=np.float64)]
    bench_ar_geom = float(np.expm1(g_bench.mean() * 252.0))
    bench_mdd = float((1.0 - bench_nav_curve / np.maximum.accumulate(bench_nav_curve)).max())

    # 日均换手率（Qlib report['turnover'] 为当日单边成交额 / 上日总资产）
    mean_daily_turnover = float(report["turnover"].mean())

    try:
        pred_label = str(pred_csv.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        pred_label = pred_csv.name

    summary = {
        "pred_file": pred_label,
        "signal_dates": [str(signal_days[0].date()), str(signal_days[-1].date())],
        "execution_dates": [str(start_exec.date()), str(end_exec.date())],
        "trading_days": int(len(r_net)),
        "topk": int(topk),
        "n_drop": int(n_drop),
        "buy_fee_bps": round(buy_fee * 10000, 1),
        "sell_fee_bps": round(sell_fee * 10000, 1),
        "net_total_return": float(nav_curve[-1] - 1.0),
        "AR_geom": ar_geom,
        "AR_log": ar_log,
        "Ann_Std": ann_std,
        "MDD": mdd,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Calmar": calmar,
        "mean_daily_turnover": mean_daily_turnover,
        "total_cost_ratio": float(report["total_cost"].iloc[-1] / INITIAL_CASH),
        "bench_total_return": float(bench_nav_curve[-1] - 1.0),
        "bench_AR_geom": bench_ar_geom,
        "bench_MDD": bench_mdd,
        "excess_total_return": float(exc_nav_curve[-1] - 1.0),
        "excess_AR_geom": exc_ar_geom,
        "excess_MDD": exc_mdd,
        "information_ratio": info_ratio,
    }
    report.index.name = "execution_date"
    return summary, report


def run_phase5_full_evaluation(
    results_root: Path,
    out_dir: Path,
    provider_uri: Path = DEFAULT_PROVIDER,
) -> dict:
    """自动扫描已完成的全部模型（Stage 2 变体 + Phase 4 基线 + FactorVQVAE），执行完整 Phase 5 评估。"""
    from src.evaluation.significance import compare_daily_ic_files

    init_qlib_once(provider_uri)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 收集所有待评估模型的预测目录映射（同时记录 Seed 0 严格同口径单种子与 Ensemble 多随机种子路径）
    model_registry: dict[str, dict[str, Path]] = {}

    # 1. Stage 2 主模型与全部消融/去混淆对照
    s2_root = results_root / "phase3b_stage2"
    if s2_root.exists():
        for d in sorted(s2_root.iterdir()):
            if d.is_dir() and (d / "ensemble_test_paper_preds.csv").exists():
                model_registry[f"prism_{d.name}"] = {
                    "test_paper": d / "ensemble_test_paper_preds.csv",
                    "test_2025": d / "ensemble_test_2025_preds.csv",
                    "daily_test_paper": d / "ensemble_test_paper_daily_ic.csv",
                    "daily_test_2025": d / "ensemble_test_2025_daily_ic.csv",
                    "seed0_test_paper": d / "seed_0_test_paper_preds.csv",
                    "seed0_test_2025": d / "seed_0_test_2025_preds.csv",
                    "seed0_daily_test_paper": d / "seed_0_test_paper_daily_ic.csv",
                    "seed0_daily_test_2025": d / "seed_0_test_2025_daily_ic.csv",
                    "summary": d / "variant_summary.json",
                }

    # 2. Phase 4 强基线（LightGBM / XGBoost / GRU / Transformer）
    bl_root = results_root / "phase4_baselines"
    if bl_root.exists():
        for d in sorted(bl_root.iterdir()):
            if d.is_dir() and (d / "ensemble_test_paper_preds.csv").exists():
                model_registry[f"baseline_{d.name}"] = {
                    "test_paper": d / "ensemble_test_paper_preds.csv",
                    "test_2025": d / "ensemble_test_2025_preds.csv",
                    "daily_test_paper": d / "ensemble_test_paper_daily_ic.csv",
                    "daily_test_2025": d / "ensemble_test_2025_daily_ic.csv",
                    "seed0_test_paper": d / "seed_0_test_paper_preds.csv",
                    "seed0_test_2025": d / "seed_0_test_2025_preds.csv",
                    "seed0_daily_test_paper": d / "seed_0_test_paper_daily_ic.csv",
                    "seed0_daily_test_2025": d / "seed_0_test_2025_daily_ic.csv",
                    "summary": d / "variant_summary.json",
                }

    # 3. Stage 1 单阶段 FactorVQVAE 独立基线（天然单种子）
    s1_root = results_root / "phase3a_stage1"
    if (s1_root / "standalone_vqvae_test_paper_preds.csv").exists():
        model_registry["baseline_factor_vqvae"] = {
            "test_paper": s1_root / "standalone_vqvae_test_paper_preds.csv",
            "test_2025": s1_root / "standalone_vqvae_test_2025_preds.csv",
            "daily_test_paper": s1_root / "standalone_vqvae_test_paper_daily_ic.csv",
            "daily_test_2025": s1_root / "standalone_vqvae_test_2025_daily_ic.csv",
            "seed0_test_paper": s1_root / "standalone_vqvae_test_paper_preds.csv",
            "seed0_test_2025": s1_root / "standalone_vqvae_test_2025_preds.csv",
            "seed0_daily_test_paper": s1_root / "standalone_vqvae_test_paper_daily_ic.csv",
            "seed0_daily_test_2025": s1_root / "standalone_vqvae_test_2025_daily_ic.csv",
            "summary": s1_root / "stage1_vqvae_summary.json",
        }

    report: dict = {
        "models_evaluated": list(model_registry.keys()),
        "backtest_k30_n5": {"test_paper": {}, "test_2025": {}},
        "seed0_backtest_k30_n5": {"test_paper": {}, "test_2025": {}},
        "decile_analysis": {"test_paper": {}, "test_2025": {}},
        "significance_vs_prism_full": {"test_paper": {}, "test_2025": {}},
        "seed0_significance_vs_prism_full": {"test_paper": {}, "test_2025": {}},
        "sensitivity_prism_full_topk": {},
        "stress_test_prism_full_fees": {},
    }

    # A. 全模型基准回测（K=30, N=5, 买 5bps / 卖 15bps）+ 十分位分层检验
    #    同时提供 Ensemble 口径与严格单种子 Seed 0 同口径（避免单种子与多种子集成不公平对比）
    for name, paths in model_registry.items():
        for split in ["test_paper", "test_2025"]:
            pred_csv = paths[split]
            if not pred_csv.exists():
                continue
            print(f"[Phase 5 Backtest] {name} (ensemble) | {split} | K=30, N=5 ...", flush=True)
            bt_sum, bt_daily = run_qlib_topk_backtest(pred_csv, topk=30, n_drop=5)
            bt_daily.to_csv(out_dir / f"bt_k30_{name}_{split}_daily.csv")
            report["backtest_k30_n5"][split][name] = bt_sum

            # 严格单种子 Seed 0 同口径回测（若该模型本身只有 1 种子则直接复用，零重复计算）
            s0_csv = paths[f"seed0_{split}"]
            if s0_csv.exists():
                is_single_seed = False
                if paths["summary"].exists() and name != "baseline_factor_vqvae":
                    meta = json.loads(paths["summary"].read_text(encoding="utf-8"))
                    is_single_seed = int(meta.get("num_seeds", 1)) == 1
                if s0_csv == pred_csv or is_single_seed:
                    report["seed0_backtest_k30_n5"][split][name] = bt_sum
                    bt_daily.to_csv(out_dir / f"bt_k30_seed0_{name}_{split}_daily.csv")
                else:
                    print(f"[Phase 5 Backtest] {name} (seed_0) | {split} | K=30, N=5 ...", flush=True)
                    bt_s0_sum, bt_s0_daily = run_qlib_topk_backtest(s0_csv, topk=30, n_drop=5)
                    bt_s0_daily.to_csv(out_dir / f"bt_k30_seed0_{name}_{split}_daily.csv")
                    report["seed0_backtest_k30_n5"][split][name] = bt_s0_sum

            # 十分位单调性检验
            df_pred = pd.read_csv(pred_csv)
            report["decile_analysis"][split][name] = compute_decile_analysis(df_pred, n_groups=10)

    # B. 若主模型 prism_full 存在，执行 10K Block Bootstrap 显著性检验（双口径）+ K=40/50 敏感性 + 费率压力测试
    if "prism_full" in model_registry:
        full_paths = model_registry["prism_full"]
        for split in ["test_paper", "test_2025"]:
            for other_name, other_paths in model_registry.items():
                if other_name == "prism_full":
                    continue
                sig = compare_daily_ic_files(
                    full_paths[f"daily_{split}"],
                    other_paths[f"daily_{split}"],
                    metric_col="RankIC",
                    block_len=5,
                    n_resamples=10_000,
                    seed=42,
                )
                report["significance_vs_prism_full"][split][other_name] = sig

                # 严格 Seed 0 vs Seed 0 的 10K Block Bootstrap 显著性检验（消除集成人数差异混淆）
                if other_paths[f"seed0_daily_{split}"].exists() and full_paths[f"seed0_daily_{split}"].exists():
                    sig_s0 = compare_daily_ic_files(
                        full_paths[f"seed0_daily_{split}"],
                        other_paths[f"seed0_daily_{split}"],
                        metric_col="RankIC",
                        block_len=5,
                        n_resamples=10_000,
                        seed=42,
                    )
                    report["seed0_significance_vs_prism_full"][split][other_name] = sig_s0

        # K=30 / 40 / 50 持仓宽度敏感性（对应论文 Table 3）
        for split in ["test_paper", "test_2025"]:
            report["sensitivity_prism_full_topk"][split] = {}
            for k_val in [30, 40, 50]:
                s_k, _ = run_qlib_topk_backtest(full_paths[split], topk=k_val, n_drop=5)
                report["sensitivity_prism_full_topk"][split][f"K={k_val}"] = s_k

        # 交易成本压力测试：1x (5/15bps), 2x (10/30bps), 3x (15/45bps)
        for split in ["test_paper", "test_2025"]:
            report["stress_test_prism_full_fees"][split] = {}
            for mult in [1, 2, 3]:
                s_f, _ = run_qlib_topk_backtest(
                    full_paths[split],
                    topk=30,
                    n_drop=5,
                    buy_fee=0.0005 * mult,
                    sell_fee=0.0015 * mult,
                )
                report["stress_test_prism_full_fees"][split][f"{mult}x_fee"] = s_f

    (out_dir / "phase5_evaluation_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Phase 5] 全量回测与统计检验完成，结果已保存至 {out_dir / 'phase5_evaluation_summary.json'}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/phase5_evaluation")
    parser.add_argument("--provider", type=Path, default=DEFAULT_PROVIDER)
    args = parser.parse_args()
    run_phase5_full_evaluation(args.results_root, args.out_dir, args.provider)


if __name__ == "__main__":
    main()
