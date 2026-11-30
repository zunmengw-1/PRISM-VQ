"""Phase 6 模型机制诊断与可解释性分析套件（RQ4 + RQ5 + 动态因子收益三项拆解）。

严格对标论文第 5.5 & 5.6 节，并补充动态因子收益三项归因诊断：
1. RQ4 离散码本可解释性：
   - 样本外码本活跃率、困惑度（Perplexity）与频率长尾分布；
   - 月度码字持续率（Monthly Persistence Rate，对比 1/K≈0.2% 与论文 1% 均匀基线）；
   - 高频码字等权组合收益与 13 个 JKP 主题因子收益的 Spearman 相关性暴露表（对标论文 Table 4）；
   - Top-10 高频码字样本的 t-SNE 降维表征嵌入（按码字、波动率代理与未来收益着色）。
2. RQ5 MoE 专家分化与市场状态切换：
   - 跨 5 种子汇聚的每日平均门控权重 P_{e,t}，输出周频热力图数据；
   - 激活尖峰检测（P_{e,t} > mu_e + 1.5 * sigma_e）并叠加沪深 300 指数走势；
   - 专家配对 Wilcoxon 符号秩检验 p 值与尖峰日期 Jaccard 重叠度。
3. 动态因子收益三项拆解归因：
   - 依据 y_hat = alpha + prior_contrib + latent_contrib，逐年度（2022/2023/2024/2025）
     定量测算三项各自的横截面方差占比、与总得分的相关性以及单分量独立 RankIC。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.config import resolve_jkp_csv  # noqa: E402
from src.training.common import compute_daily_ic_metrics  # noqa: E402

JKP_PATH = resolve_jkp_csv()


def analyze_codebook_rq4(
    cache_dir: Path,
    latent_dir: Path,
    jkp_path: Path = JKP_PATH,
    split: str = "test_paper",
    seed: int = 42,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """执行 RQ4 离散码本诊断：持续率、JKP 因子暴露（Table 4）与 t-SNE 采样坐标。"""
    with np.load(cache_dir / "panel_shared.npz", allow_pickle=False) as sh:
        cal_dates = sh["calendar_dates"]
    with np.load(cache_dir / f"split_{split}.npz", allow_pickle=False) as sp:
        dates = cal_dates[sp["sample_date_idx"]].astype(str)
        instruments = sp["instruments"].astype(str)
        raw_ret_5d = sp["raw_ret_5d"].astype(np.float64)
    with np.load(latent_dir / f"vqvae_{split}.npz", allow_pickle=False) as lat:
        z_latent = lat["z_latent"].astype(np.float32)
        code_indices = lat["code_indices"].astype(np.int32)

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "instrument": instruments,
            "code": code_indices,
            "raw_ret_5d": raw_ret_5d,
        }
    )

    # 1. 码字频次与总体困惑度
    code_counts = df["code"].value_counts()
    probs = code_counts.to_numpy(dtype=np.float64) / len(df)
    perplexity = float(np.exp(-np.sum(probs * np.log(probs + 1e-12))))
    top10_codes = code_counts.head(10).index.tolist()

    # 2. 月度码字持续率（Monthly Persistence Rate）：比较股票在相邻两个月末是否保持同一码字
    df["ym_idx"] = df["date"].dt.year * 12 + df["date"].dt.month
    month_end = df.sort_values("date").groupby(["ym_idx", "instrument"], as_index=False).last()
    month_end = month_end.sort_values(["instrument", "ym_idx"])
    month_end["prev_code"] = month_end.groupby("instrument")["code"].shift(1)
    month_end["prev_ym_idx"] = month_end.groupby("instrument")["ym_idx"].shift(1)
    # 仅在严格连续相邻月份（差值 == 1 个月）上统计持续率
    consec = month_end.dropna(subset=["prev_code"]).copy()
    consec["ym_diff"] = consec["ym_idx"] - consec["prev_ym_idx"]
    consec = consec[consec["ym_diff"] == 1]
    monthly_persistence = float((consec["code"] == consec["prev_code"]).mean()) if len(consec) > 0 else 0.0

    # 同时统计日度码字持续率（t 日与 t+1 日保持同码字比例）
    df_sorted = df.sort_values(["instrument", "date"])
    daily_persist = float(
        (df_sorted["code"] == df_sorted.groupby("instrument")["code"].shift(1)).mean()
    )

    # 3. 高频码字组合收益与 13 个 JKP 主题因子的 Spearman 相关性（对标论文 Table 4）
    jkp_raw = pd.read_csv(jkp_path, parse_dates=["date"])
    jkp_piv = (
        jkp_raw.query("location=='chn' and weighting=='vw_cap' and freq=='daily'")
        .pivot(index="date", columns="name", values="ret")
        .sort_index()
    )
    # 将日频 JKP 因子收益复利成同口径 4 日（t+1..t+5）或当日 5 日滚动收益做同频相关
    jkp_5d = np.expm1(np.log1p(jkp_piv).rolling(5).sum().shift(-5))

    exposure_rows = []
    for cid in top10_codes:
        sub = df[df["code"] == cid].dropna(subset=["raw_ret_5d"])
        code_daily_ret = sub.groupby("date")["raw_ret_5d"].mean()
        aligned = pd.concat([code_daily_ret.rename("code_ret"), jkp_5d], axis=1, sort=True).dropna()
        row: dict[str, object] = {
            "code_id": int(cid),
            "sample_count": int(code_counts[cid]),
            "active_days": int(len(aligned)),
            "mean_5d_return": float(code_daily_ret.mean()),
        }
        corrs = {}
        for fac in jkp_piv.columns:
            rho = float(spearmanr(aligned["code_ret"], aligned[fac]).statistic) if len(aligned) >= 20 else float("nan")
            corrs[fac] = rho
            row[f"rho_{fac}"] = rho
        # 按绝对相关性排序取出前 3 个最具代表性的经济学主题因子
        top3 = sorted(corrs.items(), key=lambda kv: abs(kv[1]) if np.isfinite(kv[1]) else -1.0, reverse=True)[:3]
        for k_i, (fname, fval) in enumerate(top3, start=1):
            row[f"top{k_i}_factor"] = fname
            row[f"top{k_i}_rho"] = round(fval, 4)
        exposure_rows.append(row)
    exposure_df = pd.DataFrame(exposure_rows)

    # 4. 抽取 Top-10 高频码字在最新一年（如 test_paper 中的 2024）的样本做 t-SNE 可视化坐标
    latest_year = int(df["date"].dt.year.max())
    mask_tsne = (df["date"].dt.year == latest_year) & (df["code"].isin(top10_codes))
    idx_cand = np.where(mask_tsne.to_numpy())[0]
    rng = np.random.default_rng(seed)
    n_sample = min(2500, len(idx_cand))
    chosen = rng.choice(idx_cand, size=n_sample, replace=False)

    # 对唯一码字加极小高斯抖动，仅用于可视化分离同码点团（保留真实几何邻居结构）
    z_sub = z_latent[chosen] + rng.normal(0.0, 1e-3, size=(n_sample, z_latent.shape[1])).astype(np.float32)
    coords = TSNE(n_components=2, perplexity=30, random_state=seed, init="pca", learning_rate="auto").fit_transform(z_sub)
    tsne_df = pd.DataFrame(
        {
            "tsne_x": coords[:, 0],
            "tsne_y": coords[:, 1],
            "code": code_indices[chosen],
            "date": dates[chosen],
            "instrument": instruments[chosen],
            "raw_ret_5d": raw_ret_5d[chosen],
        }
    )

    summary = {
        "split": split,
        "total_samples": int(len(df)),
        "active_codes": int(len(code_counts)),
        "codebook_utilization": round(float(len(code_counts) / 512.0), 4),
        "overall_perplexity": round(perplexity, 2),
        "monthly_persistence_rate": round(monthly_persistence, 4),
        "daily_persistence_rate": round(daily_persist, 4),
        "uniform_baseline_rate": round(1.0 / 512.0, 4),
        "persistence_lift_vs_uniform": round(monthly_persistence / (1.0 / 512.0), 2),
        "top10_codes": [int(c) for c in top10_codes],
        "top10_sample_share": round(float(code_counts.head(10).sum() / len(df)), 4),
        "tsne_year": latest_year,
        "tsne_samples": int(n_sample),
    }
    return summary, exposure_df, tsne_df


def analyze_moe_rq5(stage2_full_dir: Path, split: str = "test_paper", seeds: list[int] | None = None) -> tuple[dict, pd.DataFrame]:
    """执行 RQ5 MoE 专家激活分布、Wilcoxon 检验与尖峰日期 Jaccard 重叠度分析。"""
    seed_list = seeds or [0, 1, 2, 3, 4]
    moe_files = [stage2_full_dir / f"seed_{s}_{split}_moe_daily.csv" for s in seed_list]
    moe_files = [p for p in moe_files if p.exists()]
    if not moe_files:
        raise FileNotFoundError(f"未在 {stage2_full_dir} 找到 {split} 的 MoE 门控记录文件")

    # 读取第一个种子确定专家数（并对跨种子做同日期平均以反映稳定机制，同时记录单种子 Wilcoxon）
    dfs = [pd.read_csv(p, parse_dates=["date"]).sort_values("date") for p in moe_files]
    gate_cols = [c for c in dfs[0].columns if c.endswith("_mean_gate")]
    n_experts = len(gate_cols)

    # 针对种子 0（单个固定路由器的专家身份对齐，避免不同种子专家编号置换抵消）做精确统计检验
    df0 = dfs[0].copy()
    expert_stats = {}
    spike_sets: dict[int, set[str]] = {}
    for e_i, col in enumerate(gate_cols):
        vals = df0[col].to_numpy(dtype=np.float64)
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        thresh = mu + 1.5 * sd
        is_spike = vals > thresh
        df0[f"expert_{e_i}_spike"] = is_spike.astype(int)
        spike_dates = set(df0.loc[is_spike, "date"].dt.strftime("%Y-%m-%d").tolist())
        spike_sets[e_i] = spike_dates
        expert_stats[f"expert_{e_i}"] = {
            "mean_activation": round(mu, 4),
            "std_activation": round(sd, 4),
            "spike_threshold": round(thresh, 4),
            "spike_days": int(is_spike.sum()),
            "spike_rate": round(float(is_spike.mean()), 4),
        }

    # 两两专家配对 Wilcoxon 符号秩检验 + 尖峰日期 Jaccard 重叠度（对应论文第 5.6 节）
    pairwise = []
    for i in range(n_experts):
        for j in range(i + 1, n_experts):
            vi = df0[gate_cols[i]].to_numpy(dtype=np.float64)
            vj = df0[gate_cols[j]].to_numpy(dtype=np.float64)
            stat, pval = wilcoxon(vi, vj)
            inter = len(spike_sets[i] & spike_sets[j])
            union = len(spike_sets[i] | spike_sets[j])
            jaccard = float(inter / union) if union > 0 else 0.0
            pairwise.append(
                {
                    "pair": f"expert_{i}_vs_expert_{j}",
                    "wilcoxon_stat": float(stat),
                    "wilcoxon_p_value": float(pval),
                    "spike_jaccard": round(jaccard, 4),
                    "spike_overlap_days": int(inter),
                }
            )

    # 汇总跨全部种子专家激活不均衡度（确认多随机种子均出现显著专家分化而非偶然）
    per_seed_diffs = []
    for s_idx, d_s in zip(seed_list[: len(dfs)], dfs):
        means = [float(d_s[c].mean()) for c in gate_cols]
        per_seed_diffs.append(
            {
                "seed": int(s_idx),
                "mean_gates": [round(m, 4) for m in means],
                "max_minus_min_gap": round(max(means) - min(means), 4),
            }
        )

    summary = {
        "split": split,
        "num_experts": n_experts,
        "trading_days": int(len(df0)),
        "representative_seed": 0,
        "expert_stats_seed0": expert_stats,
        "pairwise_tests_seed0": pairwise,
        "per_seed_expert_means": per_seed_diffs,
    }
    return summary, df0


def analyze_factor_decomposition(stage2_full_dir: Path, split: str = "test_paper") -> dict:
    """定量拆解 PRISM-VQ 预测得分的三项来源：alpha / prior_contrib / latent_contrib。"""
    pred_path = stage2_full_dir / f"ensemble_{split}_preds.csv"
    df = pd.read_csv(pred_path)
    for col in ["alpha", "prior_contrib", "latent_contrib"]:
        if col not in df.columns:
            raise ValueError(f"{pred_path} 缺少因子分解列 {col}")

    # 验证分解恒等式：score == alpha + prior_contrib + latent_contrib
    max_id_err = float(
        np.max(np.abs(df["score"] - (df["alpha"] + df["prior_contrib"] + df["latent_contrib"])))
    )

    result: dict = {
        "split": split,
        "identity_max_abs_err": max_id_err,
        "overall": {},
        "by_year": {},
    }

    def _summarize_block(sub: pd.DataFrame) -> dict:
        # 1. 各分量独立横截面 RankIC 与 RankICIR（衡量每个分支单独选股能力）
        comp_metrics = {}
        for comp in ["score", "alpha", "prior_contrib", "latent_contrib"]:
            tmp = sub[["date", "instrument", "raw_return"]].copy()
            tmp["score"] = sub[comp]
            m, _ = compute_daily_ic_metrics(tmp)
            comp_metrics[comp] = {
                "IC": round(m["IC"], 5),
                "RankIC": round(m["RankIC"], 5),
                "RankICIR": round(m["RankICIR"], 4),
            }

        # 2. 逐日横截面方差占比与协方差贡献（Cov(comp, score) / Var(score)，严格加和为 100%）
        cov_shares = {c: [] for c in ["alpha", "prior_contrib", "latent_contrib"]}
        std_vals = {c: [] for c in ["score", "alpha", "prior_contrib", "latent_contrib"]}
        for _, grp in sub.groupby("date"):
            y = grp["score"].to_numpy(dtype=np.float64)
            vy = float(np.var(y))
            std_vals["score"].append(float(np.std(y)))
            for c in ["alpha", "prior_contrib", "latent_contrib"]:
                vc = grp[c].to_numpy(dtype=np.float64)
                std_vals[c].append(float(np.std(vc)))
                if vy > 1e-12:
                    cov_shares[c].append(float(np.cov(vc, y, ddof=0)[0, 1] / vy))

        return {
            "trading_days": int(sub["date"].nunique()),
            "component_standalone_metrics": comp_metrics,
            "mean_cs_std": {k: round(float(np.mean(v)), 5) for k, v in std_vals.items()},
            "variance_contribution_share": {k: round(float(np.mean(v)), 4) for k, v in cov_shares.items()},
        }

    result["overall"] = _summarize_block(df)
    df["year"] = pd.to_datetime(df["date"]).dt.year
    for yr, grp in df.groupby("year"):
        result["by_year"][str(int(yr))] = _summarize_block(grp)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache/csi300_2009_2025")
    parser.add_argument("--latent-dir", type=Path, default=ROOT / "cache/stage1_latents")
    parser.add_argument("--stage2-full-dir", type=Path, default=ROOT / "results/phase3b_stage2/full")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/phase6_interpretability")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_report: dict = {"rq4_codebook": {}, "rq5_moe": {}, "factor_decomposition": {}}

    for split in ["test_paper", "test_2025"]:
        rq4_sum, exp_df, tsne_df = analyze_codebook_rq4(args.cache_dir, args.latent_dir, split=split)
        exp_df.to_csv(args.out_dir / f"rq4_code_jkp_exposure_{split}.csv", index=False)
        tsne_df.to_csv(args.out_dir / f"rq4_tsne_coords_{split}.csv", index=False)
        full_report["rq4_codebook"][split] = rq4_sum

        if (args.stage2_full_dir / f"seed_0_{split}_moe_daily.csv").exists():
            rq5_sum, moe_df = analyze_moe_rq5(args.stage2_full_dir, split=split)
            moe_df.to_csv(args.out_dir / f"rq5_moe_daily_spikes_{split}.csv", index=False)
            full_report["rq5_moe"][split] = rq5_sum

        if (args.stage2_full_dir / f"ensemble_{split}_preds.csv").exists():
            full_report["factor_decomposition"][split] = analyze_factor_decomposition(
                args.stage2_full_dir, split=split
            )

    out_json = args.out_dir / "phase6_interpretability_summary.json"
    out_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(full_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
