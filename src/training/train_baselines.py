"""Phase 4 同协议强基线统一训练与评估脚本（LightGBM / XGBoost / GRU / Transformer）。

严格保证与 PRISM-VQ 使用完全一致的数据切分、Purge 隔离、评估指标与落盘格式：
- 树模型（LightGBM / XGBoost）：使用决策日 t 的 171 维特征（158 Alpha158 + 13 JKP 先验），
  以验证集 MSE 做早停，重复 5 个随机种子；
- 神经序列模型（GRU / Transformer）：使用完整 20 日 × 171 维序列张量，采用与 Stage 2
  完全相同的 AdamW(lr=1e-4, wd=1e-5) + 5% 预热余弦衰减 + grad_clip=1.0 + 验证集早停，
  重复 5 个随机种子；
- 输出目录 `results/phase4_baselines/<model>/` 内文件命名与 Stage 2 完全兼容，
  可直接无缝输入 Phase 5 Qlib 组合回测与 10K Block Bootstrap 显著性检验。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.panel_dataset import CSIPanelDataset  # noqa: E402

BASELINE_MODELS = ("lightgbm", "xgboost", "gru", "transformer")


def _compute_daily_ic_metrics_pure(pred_df: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    """不依赖 PyTorch 的纯 NumPy/SciPy 横截面 IC/RankIC 计算，避免 GBDT 进程加载 libtorch。"""
    if not np.isfinite(pred_df["score"].to_numpy()).all():
        raise RuntimeError("检测到预测得分 score 中存在 NaN 或 Inf！")

    daily_records = []
    for dt, grp in pred_df.groupby("date", sort=True):
        scores = grp["score"].to_numpy(dtype=np.float64)
        rets = grp["raw_return"].to_numpy(dtype=np.float64)
        valid = np.isfinite(rets)
        n_valid = int(valid.sum())
        s_v, r_v = scores[valid], rets[valid]
        if n_valid < 10 or np.std(s_v) == 0.0 or np.std(r_v) == 0.0:
            ic_val, ric_val = float("nan"), float("nan")
        else:
            ic_val = float(pearsonr(s_v, r_v).statistic)
            ric_val = float(spearmanr(s_v, r_v).statistic)
        daily_records.append(
            {"date": str(dt), "n_stocks": int(len(grp)), "n_valid": n_valid, "IC": ic_val, "RankIC": ric_val}
        )

    daily_df = pd.DataFrame(daily_records)
    ic_arr = daily_df["IC"].to_numpy(dtype=np.float64)
    ric_arr = daily_df["RankIC"].to_numpy(dtype=np.float64)
    ic_m, ic_s = float(np.nanmean(ic_arr)), float(np.nanstd(ic_arr))
    ric_m, ric_s = float(np.nanmean(ric_arr)), float(np.nanstd(ric_arr))
    summary = {
        "trading_days": int(len(daily_df)),
        "mean_valid_stocks": float(daily_df["n_valid"].mean()),
        "IC": ic_m,
        "IC_std": ic_s,
        "ICIR": float(ic_m / ic_s) if ic_s > 0 else 0.0,
        "RankIC": ric_m,
        "RankIC_std": ric_s,
        "RankICIR": float(ric_m / ric_s) if ric_s > 0 else 0.0,
        "positive_rankic_rate": float(np.nanmean(ric_arr > 0.0)),
    }
    return summary, daily_df


def _aggregate_baseline_seeds(model_name: str, seeds: list[int], out_dir: Path) -> dict:
    """汇总任意基线跨多种子的 Mean ± Std 指标并生成等权集成预测 CSV（与 Stage 2 格式完全一致）。"""
    seed_summaries = [
        json.loads((out_dir / f"seed_{s}_summary.json").read_text(encoding="utf-8"))
        for s in seeds
    ]
    agg: dict = {
        "variant": model_name,
        "seeds": seeds,
        "num_seeds": len(seeds),
        "per_seed_mean_std": {},
        "ensemble_arithmetic_mean": {},
        "ensemble_cs_zscore_mean": {},
    }

    for split in ["valid", "test_paper", "test_2025"]:
        stat_block = {}
        for key in ["IC", "ICIR", "RankIC", "RankICIR", "positive_rankic_rate"]:
            vals = [float(s["metrics"][split][key]) for s in seed_summaries]
            stat_block[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "per_seed": vals,
            }
        agg["per_seed_mean_std"][split] = stat_block

        dfs = [pd.read_csv(out_dir / f"seed_{s}_{split}_preds.csv") for s in seeds]
        base = dfs[0][["date", "instrument", "raw_return"]].copy()
        for df in dfs[1:]:
            if not (df["date"].equals(base["date"]) and df["instrument"].equals(base["instrument"])):
                raise RuntimeError(f"基线 {model_name} 在 {split} 上的多种子索引不一致！")

        # 算术均值集成
        score_mat = np.column_stack([d["score"].to_numpy(dtype=np.float64) for d in dfs])
        ens = base.copy()
        ens["score"] = score_mat.mean(axis=1)
        ens.to_csv(out_dir / f"ensemble_{split}_preds.csv", index=False)
        ens_sum, ens_daily = _compute_daily_ic_metrics_pure(ens)
        ens_daily.to_csv(out_dir / f"ensemble_{split}_daily_ic.csv", index=False)
        agg["ensemble_arithmetic_mean"][split] = ens_sum

        # 横截面 Z-score 后均值集成
        z_cols = []
        for d in dfs:
            g = d.groupby("date")["score"]
            z = (d["score"] - g.transform("mean")) / (g.transform("std").replace(0.0, 1.0))
            z_cols.append(z.to_numpy(dtype=np.float64))
        ens_z = base.copy()
        ens_z["score"] = np.column_stack(z_cols).mean(axis=1)
        ens_z.to_csv(out_dir / f"ensemble_zscore_{split}_preds.csv", index=False)
        z_sum, z_daily = _compute_daily_ic_metrics_pure(ens_z)
        z_daily.to_csv(out_dir / f"ensemble_zscore_{split}_daily_ic.csv", index=False)
        agg["ensemble_cs_zscore_mean"][split] = z_sum

    (out_dir / "variant_summary.json").write_text(
        json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tp = agg["per_seed_mean_std"]["test_paper"]
    t25 = agg["per_seed_mean_std"]["test_2025"]
    print(
        f"*** [Baseline: {model_name}] {len(seeds)} 种子汇总 ***\n"
        f"  test_paper (2022-2024): RankIC = {tp['RankIC']['mean']:.4f} ± {tp['RankIC']['std']:.4f} | "
        f"RankICIR = {tp['RankICIR']['mean']:.4f} | Ens RankIC = {agg['ensemble_arithmetic_mean']['test_paper']['RankIC']:.4f}\n"
        f"  test_2025  (2025 OOS) : RankIC = {t25['RankIC']['mean']:.4f} ± {t25['RankIC']['std']:.4f} | "
        f"RankICIR = {t25['RankICIR']['mean']:.4f} | Ens RankIC = {agg['ensemble_arithmetic_mean']['test_2025']['RankIC']:.4f}\n",
        flush=True,
    )
    return agg


def run_gbdt_baseline(
    model_name: str,
    cfg: dict,
    datasets: dict[str, CSIPanelDataset],
    seeds: list[int],
    out_dir: Path,
    use_cuda: bool = False,
    overwrite: bool = False,
) -> dict:
    """运行 LightGBM 或 XGBoost 横截面树模型基线（严格同特征、同 Purge 切分、验证集早停）。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 一次性提取四个切分的扁平表格特征 (N, 171) 与标签
    tab = {sp: ds.get_flat_tabular() for sp, ds in datasets.items()}
    x_tr, y_tr, _, _, _ = tab["train"]
    x_va, y_va, _, _, _ = tab["valid"]

    for seed in seeds:
        summary_path = out_dir / f"seed_{seed}_summary.json"
        if summary_path.exists() and not overwrite:
            print(f"[Baseline/{model_name}] Seed {seed} 已完成，跳过", flush=True)
            continue

        t0 = time.monotonic()
        if model_name == "lightgbm":
            import lightgbm as lgb

            # 采用原生 lgb.train API（兼容 LightGBM 3.x/4.x，无弃用警告，且不与 PyTorch OpenMP 冲突）
            dtrain = lgb.Dataset(x_tr, label=y_tr, free_raw_data=False)
            dvalid = lgb.Dataset(x_va, label=y_va, reference=dtrain, free_raw_data=False)
            params = {
                "objective": "regression",
                "metric": "l2",
                "learning_rate": 0.04,
                "num_leaves": 63,
                "max_depth": 8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "lambda_l1": 10.0,
                "lambda_l2": 50.0,
                "min_data_in_leaf": 100,
                "seed": seed,
                "feature_fraction_seed": seed,
                "bagging_seed": seed,
                "num_threads": 8,
                "verbosity": -1,
            }
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=1000,
                valid_sets=[dvalid],
                valid_names=["valid"],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            best_iter = int(booster.best_iteration)
            best_val_loss = float(booster.best_score["valid"]["l2"])
            predict_fn = lambda x_in, _b=booster, _it=best_iter: _b.predict(x_in, num_iteration=_it)

        elif model_name == "xgboost":
            import xgboost as xgb

            # 若位于云端 CUDA 服务器，自动启用 GPU hist 直方图加速
            xgb_device = "cuda" if use_cuda else "cpu"
            model = xgb.XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                device=xgb_device,
                n_estimators=1000,
                learning_rate=0.04,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=10.0,
                reg_lambda=50.0,
                min_child_weight=100,
                early_stopping_rounds=50,
                eval_metric="rmse",
                random_state=seed,
                n_jobs=8,
            )
            model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
            best_iter = int(model.best_iteration + 1)
            best_val_loss = float(model.best_score ** 2)
            predict_fn = lambda x_in, _m=model: _m.predict(x_in)
        else:
            raise ValueError(f"非 GBDT 基线: {model_name}")

        eval_metrics: dict[str, dict] = {}
        for split in ["valid", "test_paper", "test_2025"]:
            x_sp, _, raw_ret, dates, insts = tab[split]
            preds = predict_fn(x_sp).astype(np.float64)
            pred_df = pd.DataFrame(
                {
                    "date": dates.astype(str),
                    "instrument": insts.astype(str),
                    "score": preds,
                    "raw_return": raw_ret.astype(np.float64),
                }
            )
            pred_df.to_csv(out_dir / f"seed_{seed}_{split}_preds.csv", index=False)
            m_sum, daily_df = _compute_daily_ic_metrics_pure(pred_df)
            daily_df.to_csv(out_dir / f"seed_{seed}_{split}_daily_ic.csv", index=False)
            eval_metrics[split] = m_sum

        summary = {
            "variant": model_name,
            "seed": seed,
            "best_iteration": best_iter,
            "best_val_loss": best_val_loss,
            "train_seconds": round(time.monotonic() - t0, 2),
            "metrics": eval_metrics,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[Baseline/{model_name}|s{seed}] best_iter={best_iter} ({summary['train_seconds']}s) | "
            f"test_paper RankIC={eval_metrics['test_paper']['RankIC']:.4f} | "
            f"test_2025 RankIC={eval_metrics['test_2025']['RankIC']:.4f}",
            flush=True,
        )

    return _aggregate_baseline_seeds(model_name, seeds, out_dir)


def _eval_neural_baseline(
    model,
    ds: CSIPanelDataset,
    cfg: dict,
    device,
    compute_loss_flag: bool = False,
    max_days: int | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """在指定数据集上评估 GRU / Transformer 序列基线模型。"""
    import torch
    import torch.nn.functional as F

    model.eval()
    n_days = min(len(ds), max_days) if max_days is not None else len(ds)
    input_dim = int(cfg["data"]["num_features"]) + int(cfg["data"]["num_prior_factors"])
    target_col = input_dim + (int(cfg["data"]["target_day"]) - 1)

    losses = []
    pred_frames = []
    with torch.inference_mode():
        for pos in range(n_days):
            batch = ds.get_day(pos)
            t = batch.tensor.to(device=device, dtype=torch.float32)
            x_seq = t[:, :, :input_dim]  # (N_t, 20, 171)
            scores = model(x_seq)
            if compute_loss_flag:
                y_target = t[:, -1, target_col]
                losses.append(float(F.mse_loss(scores, y_target).item()))
            pred_frames.append(
                pd.DataFrame(
                    {
                        "date": batch.date,
                        "instrument": batch.instruments,
                        "score": scores.detach().cpu().numpy().astype(np.float64),
                        "raw_return": batch.raw_ret_5d.astype(np.float64),
                    }
                )
            )

    pred_df = pd.concat(pred_frames, ignore_index=True)
    ic_sum, daily_df = _compute_daily_ic_metrics_pure(pred_df)
    if compute_loss_flag:
        ic_sum["val_loss"] = float(np.mean(losses))
    return ic_sum, daily_df, pred_df


def run_neural_baseline(
    model_name: str,
    cfg: dict,
    datasets: dict[str, CSIPanelDataset],
    seeds: list[int],
    out_dir: Path,
    device_pref: str,
    max_epochs: int | None = None,
    max_days: int | None = None,
    overwrite: bool = False,
) -> dict:
    """运行 GRU 或 Vanilla Transformer 基线（与 PRISM-VQ Stage 2 严格同优化协议）。"""
    import torch
    import torch.nn.functional as F
    from torch.optim.lr_scheduler import LambdaLR

    from src.models.baselines import GRUBaseline, TransformerBaseline
    from src.training.common import resolve_device, seed_everything, sync_device

    device = resolve_device(device_pref)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_dim = int(cfg["data"]["num_features"]) + int(cfg["data"]["num_prior_factors"])
    target_col = input_dim + (int(cfg["data"]["target_day"]) - 1)
    train_ds = datasets["train"]
    valid_ds = datasets["valid"]
    n_train_days = min(len(train_ds), max_days) if max_days is not None else len(train_ds)
    epochs = max_epochs if max_epochs is not None else int(cfg["training"]["stage2_max_epochs"])
    total_steps = n_train_days * epochs
    warmup_steps = int(float(cfg["training"]["warmup_ratio"]) * total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    for seed in seeds:
        summary_path = out_dir / f"seed_{seed}_summary.json"
        if summary_path.exists() and not overwrite:
            print(f"[Baseline/{model_name}] Seed {seed} 已完成，跳过", flush=True)
            continue

        seed_everything(seed)
        if model_name == "gru":
            model: torch.nn.Module = GRUBaseline(input_dim=input_dim, hidden_size=128, num_layers=2, dropout=0.1)
        elif model_name == "transformer":
            model = TransformerBaseline(
                input_dim=input_dim, d_model=64, num_heads=2, num_layers=2, dim_feedforward=128, dropout=0.1
            )
        else:
            raise ValueError(f"非神经序列基线: {model_name}")

        model.to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["training"]["learning_rate"]),
            weight_decay=float(cfg["training"]["weight_decay_stage2"]),
        )
        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

        ckpt_path = out_dir / f"seed_{seed}_best.pt"
        history_path = out_dir / f"seed_{seed}_history.json"
        best_val_loss = float("inf")
        best_epoch = 0
        no_improve = 0
        history: list[dict] = []

        t_seed = time.monotonic()
        print(
            f"-------- Baseline [{model_name}] Seed {seed} 启动 | 设备={device} | 参数量={sum(p.numel() for p in model.parameters()):,} --------",
            flush=True,
        )

        for epoch in range(1, epochs + 1):
            sync_device(device)
            t_ep = time.monotonic()
            model.train()
            rng = np.random.default_rng(seed * 10000 + epoch)
            day_order = rng.permutation(n_train_days)

            tr_losses = []
            for day_pos in day_order:
                batch = train_ds.get_day(int(day_pos))
                t = batch.tensor.to(device=device, dtype=torch.float32)
                x_seq = t[:, :, :input_dim]
                y_target = t[:, -1, target_col]

                optimizer.zero_grad(set_to_none=True)
                preds = model(x_seq)
                loss = F.mse_loss(preds, y_target)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Baseline {model_name} s{seed} Ep {epoch} 出现非有限损失")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg["training"]["grad_clip_norm"]), error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()
                tr_losses.append(float(loss.item()))

            val_sum, _, _ = _eval_neural_baseline(
                model, valid_ds, cfg, device, compute_loss_flag=True, max_days=max_days
            )
            sync_device(device)
            ep_sec = time.monotonic() - t_ep

            rec = {
                "epoch": epoch,
                "train_loss": float(np.mean(tr_losses)),
                "val_loss": val_sum["val_loss"],
                "val_RankIC": val_sum["RankIC"],
                "val_RankICIR": val_sum["RankICIR"],
                "epoch_seconds": round(ep_sec, 2),
            }
            history.append(rec)
            improved = val_sum["val_loss"] < (best_val_loss - float(cfg["training"]["early_stop_min_delta"]))
            if improved:
                best_val_loss = val_sum["val_loss"]
                best_epoch = epoch
                no_improve = 0
                torch.save(
                    {
                        "model": model_name,
                        "seed": seed,
                        "epoch": epoch,
                        "best_val_loss": best_val_loss,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    },
                    ckpt_path,
                )
            else:
                no_improve += 1

            history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            star = " *BEST*" if improved else ""
            print(
                f"[{model_name}|s{seed}] Ep {epoch:02d}/{epochs:02d} ({ep_sec:4.1f}s) | "
                f"tr={rec['train_loss']:.4f} | val={rec['val_loss']:.4f} | val_RIC={rec['val_RankIC']:.4f}{star}",
                flush=True,
            )
            if no_improve >= int(cfg["training"]["early_stop_patience"]):
                break

        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["state_dict"], strict=True)
        model.to(device).eval()

        eval_metrics: dict[str, dict] = {}
        for split in ["valid", "test_paper", "test_2025"]:
            m_sum, daily_df, pred_df = _eval_neural_baseline(
                model, datasets[split], cfg, device, compute_loss_flag=(split == "valid"), max_days=max_days
            )
            pred_df.to_csv(out_dir / f"seed_{seed}_{split}_preds.csv", index=False)
            daily_df.to_csv(out_dir / f"seed_{seed}_{split}_daily_ic.csv", index=False)
            eval_metrics[split] = m_sum

        summary = {
            "variant": model_name,
            "seed": seed,
            "device": str(device),
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "train_seconds": round(time.monotonic() - t_seed, 2),
            "metrics": eval_metrics,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"======== [{model_name}|s{seed}] 完成 ({summary['train_seconds']}s) | "
            f"test_paper RankIC={eval_metrics['test_paper']['RankIC']:.4f} | "
            f"test_2025 RankIC={eval_metrics['test_2025']['RankIC']:.4f} ========\n",
            flush=True,
        )

    if len(seeds) > 1 or seeds == list(cfg["training"]["stage2_seeds"]):
        return _aggregate_baseline_seeds(model_name, seeds, out_dir)
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/csi300.yaml")
    parser.add_argument("--model", choices=[*BASELINE_MODELS, "all"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--out-root", type=Path, default=ROOT / "results/phase4_baselines")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-days", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds is not None else list(cfg["training"]["stage2_seeds"])
    models = list(BASELINE_MODELS) if args.model == "all" else [args.model]

    if args.aggregate_only:
        for m in models:
            _aggregate_baseline_seeds(m, seeds, args.out_root / m)
        return

    device_pref = args.device or str(cfg["training"]["device"])
    use_cuda_for_xgb = device_pref.lower() == "cuda"
    cache_dir = ROOT / cfg["data"]["cache_dir"]
    use_purged = bool(cfg["data"]["use_purged_split"])
    datasets = {
        "train": CSIPanelDataset(cache_dir, split="train", purged=use_purged),
        "valid": CSIPanelDataset(cache_dir, split="valid", purged=use_purged),
        "test_paper": CSIPanelDataset(cache_dir, split="test_paper", purged=False),
        "test_2025": CSIPanelDataset(cache_dir, split="test_2025", purged=False),
    }

    for m in models:
        out_dir = args.out_root / m
        if m in {"lightgbm", "xgboost"}:
            run_gbdt_baseline(m, cfg, datasets, seeds, out_dir, use_cuda=use_cuda_for_xgb, overwrite=args.overwrite)
        else:
            run_neural_baseline(
                m,
                cfg,
                datasets,
                seeds,
                out_dir,
                device_pref=device_pref,
                max_epochs=args.max_epochs,
                max_days=args.max_days,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
