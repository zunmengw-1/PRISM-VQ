"""实验结果高清图表绘制脚本（6 张核心量化研究图，DPI=300）。

图表清单（输出至 figures/，DPI=300）：
1. fig1_stage1_codebook.png     : Stage 1 VQ-VAE 收敛曲线与码本活跃度/Perplexity 演进
2. fig2_rankic_comparison.png   : 主实验与消融/基线 RankIC 对比（2022–2024 & 2025 双窗口 + 误差棒）
3. fig3_portfolio_nav.png       : Qlib 实盘摩擦回测累计净值、相对沪深 300 超额净值与水下回撤曲线
4. fig4_decile_and_stress.png   : 十分位分层单调性 + Top-K 敏感性 + 1x/2x/3x 交易成本压力测试
5. fig5_rq4_tsne_jkp.png        : RQ4 Top-10 高频离散码 t-SNE 聚类与 13 个 JKP 主题暴露热力图
6. fig6_rq5_moe_decomp.png      : RQ5 MoE 专家激活尖峰叠加沪深 300 走势 + 动态因子收益三项拆解归因
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# 全局科研绘图配色与字体配置（兼容 macOS 中文字体与英文学术排版）
plt.rcParams.update(
    {
        "font.sans-serif": ["DejaVu Sans", "Arial Unicode MS", "PingFang SC", "SimHei"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

DISPLAY_NAMES = {
    "prism_full": "PRISM-VQ (Full)",
    "prism_continuous_ae": "Continuous-AE (w/o VQ)",
    "prism_wo_moe": "w/o MoE",
    "prism_wo_prior": "w/o Prior",
    "prism_autoregressive": "Autoregressive",
    "prism_wo_stage1": "w/o Stage 1",
    "baseline_lightgbm": "LightGBM",
    "baseline_xgboost": "XGBoost",
    "baseline_gru": "GRU",
    "baseline_transformer": "Transformer",
    "baseline_factor_vqvae": "FactorVQVAE (S1)",
}


def plot_fig1_stage1_codebook(results_root: Path, fig_dir: Path) -> None:
    """绘制图 1：Stage 1 VQ-VAE 收敛曲线与码本活跃度/Perplexity（证明零坍缩）。"""
    hist_path = results_root / "phase3a_stage1/stage1_vqvae_history.json"
    if not hist_path.exists():
        return
    df = pd.DataFrame(json.loads(hist_path.read_text(encoding="utf-8")))
    best_idx = int(df["val_total_loss"].idxmin())
    best_ep = int(df.loc[best_idx, "epoch"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    # 左图：训练/验证总损失与重构损失
    ax1.plot(df["epoch"], df["train_total_loss"], label="Train Total Loss", color="#1f77b4", lw=2)
    ax1.plot(df["epoch"], df["val_total_loss"], label="Valid Total Loss", color="#d62728", lw=2.2)
    ax1.plot(df["epoch"], df["val_recon_loss"], label="Valid Recon Loss", color="#ff7f0e", ls="--", lw=1.8)
    ax1.axvline(best_ep, color="#2ca02c", ls=":", lw=1.6, label=f"Best Epoch = {best_ep}")
    ax1.set_title("Stage 1 VQ-VAE Training & Validation Loss", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(frameon=True, fontsize=8.5)

    # 右图：码本活跃码字数（左轴）与日均 Perplexity（右轴）
    ax2.plot(df["epoch"], df["val_active_codes"], color="#2ca02c", lw=2.2, label="Valid Active Codes (max 512)")
    ax2.axhline(512, color="gray", ls=":", lw=1.2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Active Codes (out of 512)", color="#2ca02c")
    ax2.set_ylim(280, 530)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(df["epoch"], df["val_perplexity"], color="#9467bd", lw=2.2, ls="-.", label="Valid Mean Daily Perplexity")
    ax2_r.set_ylabel("Mean Daily Perplexity", color="#9467bd")
    ax2.set_title("Codebook Health: Active Utilization & Perplexity", fontsize=11.5, fontweight="bold")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_stage1_codebook.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_rankic_comparison(results_root: Path, fig_dir: Path) -> None:
    """绘制图 2：全部模型在 test_paper (2022–2024) 与 test_2025 (2025 OOS) 的严格 Seed 0 同口径 RankIC 对比。"""
    p5_path = results_root / "phase5_evaluation/phase5_evaluation_summary.json"
    if not p5_path.exists():
        return
    p5 = json.loads(p5_path.read_text(encoding="utf-8"))
    # 优先使用严格 Seed 0 vs Seed 0 的 10K Block Bootstrap 显著性检验星号
    sig_tp = p5.get("seed0_significance_vs_prism_full", {}).get("test_paper", {}) or p5.get(
        "significance_vs_prism_full", {}
    ).get("test_paper", {})

    rows = []
    # 读取 Stage 2 变体与 Phase 4 基线的 Seed 0 严格同口径指标（并附多种子均值供对照）
    for prefix, folder in [("prism_", "phase3b_stage2"), ("baseline_", "phase4_baselines")]:
        sub_root = results_root / folder
        if not sub_root.exists():
            continue
        for d in sorted(sub_root.iterdir()):
            sf = d / "variant_summary.json"
            s0f = d / "seed_0_summary.json"
            if sf.exists() and s0f.exists():
                s = json.loads(sf.read_text(encoding="utf-8"))
                s0 = json.loads(s0f.read_text(encoding="utf-8"))
                key = f"{prefix}{d.name}"
                n_seeds = int(s.get("num_seeds", 1))
                rows.append(
                    {
                        "key": key,
                        "label": DISPLAY_NAMES.get(key, key),
                        "tp_s0": float(s0["metrics"]["test_paper"]["RankIC"]),
                        "t25_s0": float(s0["metrics"]["test_2025"]["RankIC"]),
                        "tp_mean": float(s["per_seed_mean_std"]["test_paper"]["RankIC"]["mean"]),
                        "tp_std": float(s["per_seed_mean_std"]["test_paper"]["RankIC"]["std"]),
                        "n_seeds": n_seeds,
                        "stars": sig_tp.get(key, {}).get("stars", ""),
                    }
                )

    # 加入 Stage 1 FactorVQVAE 单阶段基线
    s1_sum = results_root / "phase3a_stage1/stage1_vqvae_summary.json"
    if s1_sum.exists():
        s1 = json.loads(s1_sum.read_text(encoding="utf-8"))["export_report"]["splits"]
        rows.append(
            {
                "key": "baseline_factor_vqvae",
                "label": DISPLAY_NAMES["baseline_factor_vqvae"],
                "tp_s0": float(s1["test_paper"]["standalone_aux_metrics"]["RankIC"]),
                "t25_s0": float(s1["test_2025"]["standalone_aux_metrics"]["RankIC"]),
                "tp_mean": float(s1["test_paper"]["standalone_aux_metrics"]["RankIC"]),
                "tp_std": 0.0,
                "n_seeds": 1,
                "stars": sig_tp.get("baseline_factor_vqvae", {}).get("stars", ""),
            }
        )

    if not rows:
        return
    df = pd.DataFrame(rows).sort_values("tp_s0", ascending=True)

    y = np.arange(len(df))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.0, max(5.0, 0.54 * len(df) + 1.3)), dpi=300)
    colors_tp = ["#d62728" if k == "prism_full" else "#1f77b4" for k in df["key"]]
    colors_25 = ["#ff9896" if k == "prism_full" else "#9ecae1" for k in df["key"]]

    ax.barh(y + h / 2, df["tp_s0"], height=h, color=colors_tp, label="Test Paper 2022–2024 (Seed 0)")
    ax.barh(y - h / 2, df["t25_s0"], height=h, color=colors_25, label="Post-Paper OOS 2025 (Seed 0)")

    # 对已完成多种子的模型在 2022–2024 柱上叠加多种子均值菱形标记与 ±1 Std 误差线
    multi = df[df["n_seeds"] > 1]
    if not multi.empty:
        multi_y = [df.index.get_loc(idx) + h / 2 for idx in multi.index]
        ax.errorbar(
            multi["tp_mean"],
            multi_y,
            xerr=multi["tp_std"],
            fmt="D",
            color="#222222",
            markersize=4.5,
            elinewidth=1.2,
            capsize=2.5,
            label="Multi-Seed Mean ± Std (n=4–5, 22–24)",
            zorder=5,
        )

    # 留出右侧标注空间避免数字裁切
    max_x = max(float((df["tp_s0"]).max()), float((df["tp_mean"] + df["tp_std"]).max()))
    ax.set_xlim(0.0, max_x * 1.24)

    for i, row in enumerate(df.itertuples()):
        star_txt = f" ({row.stars})" if row.stars and row.stars != "n.s." else ""
        x_txt = max(row.tp_s0, row.tp_mean + row.tp_std if row.n_seeds > 1 else row.tp_s0) + 0.0012
        ax.text(x_txt, i + h / 2, f"{row.tp_s0:.4f}{star_txt}", va="center", fontsize=8.2, fontweight="bold" if row.key == "prism_full" else "normal")
        ax.text(max(0.0, row.t25_s0) + 0.0012, i - h / 2, f"{row.t25_s0:.4f}", va="center", fontsize=7.6, color="#444444")

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=9.5)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Cross-Sectional Daily RankIC (Apples-to-Apples Seed 0; Stars = 10K Block Bootstrap vs. Full)")
    ax.set_title("CSI 300 Out-of-Sample RankIC: Paper Window (2022–2024) vs. Post-Paper (2025)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_rankic_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_portfolio_nav(results_root: Path, fig_dir: Path) -> None:
    """绘制图 3：Qlib 实盘摩擦回测累计净值（严格 Seed 0 同口径，拼接 2022–2024 与 2025）及水下回撤曲线。"""
    p5_dir = results_root / "phase5_evaluation"
    candidates = [
        ("prism_full", "#d62728", 2.4, "-"),
        ("prism_continuous_ae", "#9467bd", 1.8, "--"),
        ("prism_wo_prior", "#ff7f0e", 1.6, ":"),
        ("baseline_lightgbm", "#1f77b4", 1.8, "-."),
        ("baseline_gru", "#2ca02c", 1.6, "--"),
        ("baseline_transformer", "#8c564b", 1.4, ":"),
    ]
    loaded = {}
    for key, col, lw, ls in candidates:
        # 优先加载严格单种子 Seed 0 同口径回测曲线，避免单种子与多种子集成不公平对比
        f_tp = p5_dir / f"bt_k30_seed0_{key}_test_paper_daily.csv"
        f_25 = p5_dir / f"bt_k30_seed0_{key}_test_2025_daily.csv"
        if not f_tp.exists():
            f_tp = p5_dir / f"bt_k30_{key}_test_paper_daily.csv"
            f_25 = p5_dir / f"bt_k30_{key}_test_2025_daily.csv"
        if f_tp.exists():
            d1 = pd.read_csv(f_tp, parse_dates=["execution_date"]).set_index("execution_date")
            if f_25.exists():
                d2 = pd.read_csv(f_25, parse_dates=["execution_date"]).set_index("execution_date")
                d_all = pd.concat([d1[["net_return", "bench"]], d2[["net_return", "bench"]]], axis=0)
            else:
                d_all = d1[["net_return", "bench"]]
            d_all["nav"] = (1.0 + d_all["net_return"]).cumprod()
            d_all["bench_nav"] = (1.0 + d_all["bench"]).cumprod()
            d_all["exc_nav"] = (1.0 + (d_all["net_return"] - d_all["bench"])).cumprod()
            d_all["dd"] = d_all["nav"] / d_all["nav"].cummax() - 1.0
            loaded[key] = (d_all, col, lw, ls)

    if not loaded:
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 7.6), dpi=300, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    # 绘制沪深 300 基准曲线
    first_df = next(iter(loaded.values()))[0]
    ax1.plot(first_df.index, first_df["bench_nav"], color="black", lw=1.6, ls="--", alpha=0.75, label="CSI 300 Benchmark (SH000300)")

    for key, (d_all, col, lw, ls) in loaded.items():
        ax1.plot(d_all.index, d_all["nav"], color=col, lw=lw, ls=ls, label=DISPLAY_NAMES.get(key, key))
        if key in {"prism_full", "baseline_lightgbm", "baseline_gru"}:
            ax2.plot(d_all.index, d_all["dd"] * 100.0, color=col, lw=1.6, ls=ls, label=DISPLAY_NAMES.get(key, key))

    # 高亮 2025 论文发表后全新样本外测试区（顶部额外留白 8%，避免标注文字与净值峰值重叠）
    ymin, ymax = ax1.get_ylim()
    ax1.set_ylim(ymin, ymax * 1.07)
    split_dt = pd.Timestamp("2025-01-01")
    if first_df.index.max() > split_dt:
        for ax in (ax1, ax2):
            ax.axvline(split_dt, color="#555555", ls=":", lw=1.3)
            ax.axvspan(split_dt, first_df.index.max(), color="#FFF3CD", alpha=0.35)
        ax1.text(split_dt + pd.Timedelta(days=12), ymax * 1.025, "Post-Paper OOS (2025)", fontsize=9, fontweight="bold", color="#856404")

    ax1.set_ylabel("Cumulative Net NAV (After 5/15 bps Fees)")
    ax1.set_title("Qlib TopK-DropN (K=30, N=5) Out-of-Sample Cumulative Returns & Drawdown", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.5)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Execution Date")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_portfolio_nav.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_decile_and_stress(results_root: Path, fig_dir: Path) -> None:
    """绘制图 4：十分位单调性 + Top-K 持仓宽度敏感性 + 费率压力测试三联图。"""
    p5_path = results_root / "phase5_evaluation/phase5_evaluation_summary.json"
    if not p5_path.exists():
        return
    p5 = json.loads(p5_path.read_text(encoding="utf-8"))
    if "prism_full" not in p5["decile_analysis"]["test_paper"]:
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=300)

    # 子图 1：10 分位平均 5 日远期收益单调性（2022–2024）
    dec = p5["decile_analysis"]["test_paper"]["prism_full"]
    groups = [f"G{i}" for i in range(1, 11)]
    vals = [dec["group_mean_5d_return"][g] * 100.0 for g in groups]
    cols = ["#d62728" if v > 0 else "#1f77b4" for v in vals]
    ax1.bar(groups, vals, color=cols, alpha=0.85)
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_title(f"Decile Monotonicity (Spearman ρ={dec['monotonicity_spearman']:.2f})", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Mean 5-Day Forward Return (%)")

    # 子图 2：Top-K 敏感性（K=30/40/50）年化收益与夏普比率
    sens = p5["sensitivity_prism_full_topk"]["test_paper"]
    ks = ["K=30", "K=40", "K=50"]
    ars = [sens[k]["AR_geom"] * 100.0 for k in ks]
    srs = [sens[k]["Sharpe"] for k in ks]
    x = np.arange(len(ks))
    b2 = ax2.bar(x - 0.18, ars, width=0.35, color="#1f77b4", label="Annualized Return (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ks)
    ax2.set_ylabel("Annualized Return (%)", color="#1f77b4")
    ax2.set_ylim(0.0, max(ars) * 1.24)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l2 = ax2_r.plot(x + 0.18, srs, color="#d62728", marker="o", lw=2.2, label="Sharpe Ratio")
    ax2_r.set_ylim(min(srs) * 0.96, max(srs) * 1.04)
    ax2_r.set_ylabel("Sharpe Ratio", color="#d62728")
    ax2.set_title("Portfolio Size Sensitivity (2022–2024)", fontsize=10.5, fontweight="bold")
    ax2.legend([b2, l2[0]], ["Annualized Return (%)", "Sharpe Ratio"], loc="upper left", fontsize=8, frameon=True)

    # 子图 3：交易成本压力测试（1x / 2x / 3x）
    stress = p5["stress_test_prism_full_fees"]["test_paper"]
    fees = ["1x_fee", "2x_fee", "3x_fee"]
    fee_labels = ["1× (5/15 bps)", "2× (10/30 bps)", "3× (15/45 bps)"]
    f_ars = [stress[f]["AR_geom"] * 100.0 for f in fees]
    f_srs = [stress[f]["Sharpe"] for f in fees]
    b3 = ax3.bar(np.arange(3) - 0.18, f_ars, width=0.35, color="#2ca02c", label="AR (%)")
    ax3.set_xticks(np.arange(3))
    ax3.set_xticklabels(fee_labels, fontsize=8.5)
    ax3.set_ylabel("Annualized Return (%)", color="#2ca02c")
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    l3 = ax3_r.plot(np.arange(3) + 0.18, f_srs, color="#ff7f0e", marker="s", lw=2.2, label="Sharpe")
    ax3_r.set_ylabel("Sharpe Ratio", color="#ff7f0e")
    ax3.set_title("Transaction Cost Stress Test (K=30)", fontsize=10.5, fontweight="bold")
    ax3.legend([b3, l3[0]], ["Annualized Return (%)", "Sharpe Ratio"], loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_decile_and_stress.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_rq4_tsne_jkp(results_root: Path, fig_dir: Path) -> None:
    """绘制图 5：RQ4 Top-10 离散码 t-SNE 分布与 13 个 JKP 因子相关性暴露热力图。"""
    p6_dir = results_root / "phase6_interpretability"
    tsne_csv = p6_dir / "rq4_tsne_coords_test_paper.csv"
    exp_csv = p6_dir / "rq4_code_jkp_exposure_test_paper.csv"
    if not (tsne_csv.exists() and exp_csv.exists()):
        return

    tsne_df = pd.read_csv(tsne_csv)
    exp_df = pd.read_csv(exp_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # 左图：Top-10 高频离散码 t-SNE 散点图
    codes = sorted(tsne_df["code"].unique().tolist())
    cmap = plt.get_cmap("tab10")
    for idx, cid in enumerate(codes):
        sub = tsne_df[tsne_df["code"] == cid]
        ax1.scatter(sub["tsne_x"], sub["tsne_y"], s=10, alpha=0.65, color=cmap(idx % 10), label=f"Code {cid}")
    ax1.set_title("RQ4: t-SNE of Top-10 Frequent VQ Codes (CSI 300)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("t-SNE Dim 1")
    ax1.set_ylabel("t-SNE Dim 2")
    ax1.legend(ncol=2, fontsize=7.5, markerscale=1.8, frameon=True)

    # 右图：Top-10 码字 × 13 JKP 主题因子 Spearman 相关性热力图
    rho_cols = [c for c in exp_df.columns if c.startswith("rho_")]
    mat = exp_df[rho_cols].to_numpy(dtype=np.float64)
    fac_labels = [c.replace("rho_", "").replace("_", " ").title() for c in rho_cols]
    code_labels = [f"Code {int(c)}" for c in exp_df["code_id"]]
    vmax = max(0.15, float(np.nanmax(np.abs(mat))))
    im = ax2.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax2.set_xticks(np.arange(len(fac_labels)))
    ax2.set_xticklabels(fac_labels, rotation=40, ha="right", fontsize=8)
    ax2.set_yticks(np.arange(len(code_labels)))
    ax2.set_yticklabels(code_labels, fontsize=8.5)
    ax2.set_title("RQ4: Code-Level Return Spearman Exposure to 13 JKP Themes", fontsize=11, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, shrink=0.85)
    cbar.set_label("Spearman ρ")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_rq4_tsne_jkp.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_rq5_moe_decomp(results_root: Path, fig_dir: Path) -> None:
    """绘制图 6：RQ5 MoE 专家激活尖峰时序 + 动态因子三项拆解独立 RankIC 与方差贡献。"""
    p6_dir = results_root / "phase6_interpretability"
    p6_json = p6_dir / "phase6_interpretability_summary.json"
    moe_csv = p6_dir / "rq5_moe_daily_spikes_test_paper.csv"
    if not (p6_json.exists() and moe_csv.exists()):
        return

    p6 = json.loads(p6_json.read_text(encoding="utf-8"))
    moe_df = pd.read_csv(moe_csv, parse_dates=["date"]).set_index("date")
    gate_cols = [c for c in moe_df.columns if c.endswith("_mean_gate")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})

    # 左图：专家周平滑平均激活率曲线与尖峰散点
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
    for i, col in enumerate(gate_cols):
        weekly = moe_df[col].rolling(5, min_periods=1).mean()
        ax1.plot(weekly.index, weekly * 100.0, color=colors[i % len(colors)], lw=1.8, label=f"Expert {i} (5D MA)")
        sp_col = f"expert_{i}_spike"
        if sp_col in moe_df.columns:
            sp_pts = moe_df[moe_df[sp_col] == 1]
            ax1.scatter(sp_pts.index, sp_pts[col] * 100.0, color=colors[i % len(colors)], s=18, alpha=0.8)
    ax1.set_title("RQ5: MoE Expert Activation Dynamics & Regime Spikes (2022–2024)", fontsize=10.8, fontweight="bold")
    ax1.set_ylabel("Mean Cross-Sectional Gate Weight (%)")
    ax1.set_xlabel("Date")
    ax1.legend(frameon=True, fontsize=8.5)

    # 右图：动态因子收益三项拆解（独立 RankIC 与方差贡献占比）
    decomp = p6["factor_decomposition"]["test_paper"]["overall"]
    comps = ["alpha", "prior_contrib", "latent_contrib"]
    comp_labels = [r"Idiosyncratic $\alpha$", r"Prior $\beta_p^\top f_p$", r"Discrete Latent $\beta_\ell^\top f_\ell$"]
    rics = [decomp["component_standalone_metrics"][c]["RankIC"] for c in comps]
    vshares = [decomp["variance_contribution_share"][c] * 100.0 for c in comps]

    x = np.arange(len(comps))
    b_ric = ax2.bar(x - 0.18, rics, width=0.35, color="#1f77b4", label="Standalone RankIC")
    ax2.set_xticks(x)
    ax2.set_xticklabels(comp_labels, fontsize=9.0)
    ax2.set_ylabel("Standalone Daily RankIC", color="#1f77b4")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    b_var = ax2_r.bar(x + 0.18, vshares, width=0.35, color="#ff7f0e", alpha=0.85, label="Variance Share (%)")
    ax2_r.set_ylabel("Score Variance Contribution (%)", color="#ff7f0e")
    ax2.set_title(r"Dynamic Factor Decomposition ($y = \alpha + \beta_p^\top f_p + \beta_\ell^\top f_\ell$)", fontsize=10.5, fontweight="bold")
    ax2.legend([b_ric, b_var], ["Standalone RankIC", "Variance Share (%)"], loc="upper left", fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_rq5_moe_decomp.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_stage1_codebook(args.results_root, args.fig_dir)
    plot_fig2_rankic_comparison(args.results_root, args.fig_dir)
    plot_fig3_portfolio_nav(args.results_root, args.fig_dir)
    plot_fig4_decile_and_stress(args.results_root, args.fig_dir)
    plot_fig5_rq4_tsne_jkp(args.results_root, args.fig_dir)
    plot_fig6_rq5_moe_decomp(args.results_root, args.fig_dir)
    print(f"[Plot] 图表已输出至 {args.fig_dir}: {[p.name for p in sorted(args.fig_dir.glob('*.png'))]}")


if __name__ == "__main__":
    main()
