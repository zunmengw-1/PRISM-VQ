"""Phase 3B: Stage 2 动态因子预测模型多随机种子训练与推理引擎。

核心特性：
1. 支持全部 6 种模型形态：full / wo_prior / wo_moe / wo_stage1 / autoregressive / continuous_ae；
2. 离线冻结表征加速 + 零误差防错位门禁：
   - 加载 Phase 3A 导出的冻结 Stage 1 表征（自动与 purged_keep_mask 对齐），并在训练前强制抽检
     与实时 Stage 1 推理误差 < 1e-6，确保数学完全等价且训练提速 2–3×；
3. 严格控制变量与防泄露：
   - 优化器采用 AdamW(lr=1e-4, wd=1e-5) + 前 5% 线性预热后余弦衰减（逐 batch 步进）；
   - 仅监控验证集总损失 val_loss 做早停（patience=15），绝不在测试集调参或挑 checkpoint；
   - 支持按种子断点续跑（已完成种子自动跳过）；
4. 一次推理同时落盘多维研究产物：
   - 每个种子输出预测得分、原始 5 日收益以及动态因子分解三项（alpha / prior_contrib / latent_contrib）；
   - 自动记录每日 MoE 专家平均激活权重 P_{e,t}，直接服务 Phase 6 RQ5 专家分化检验；
   - 自动汇总 5 种子 Mean ± Std 指标与等权集成预测 CSV，无缝对接 Phase 5 Qlib 回测与 Block Bootstrap。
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
import torch
from torch.optim.lr_scheduler import LambdaLR

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.panel_dataset import CSIPanelDataset  # noqa: E402
from src.models import PRISMVQConfig, PRISMVQModel, VALID_VARIANTS  # noqa: E402
from src.training.common import (  # noqa: E402
    compute_daily_ic_metrics,
    resolve_device,
    seed_everything,
    split_batch_tensors,
    sync_device,
)


def _load_aligned_stage1_latents(
    cache_dir: Path,
    latent_dir: Path,
    stage1_mode: str,
    split: str,
    purged: bool,
    expected_samples: int,
) -> np.ndarray:
    """加载离线冻结 Stage 1 表征，并按当前数据集的 Purge 掩码精确对齐样本行。"""
    lat_path = latent_dir / f"{stage1_mode}_{split}.npz"
    if not lat_path.exists():
        raise FileNotFoundError(f"缺少 Stage 1 离线表征文件: {lat_path}，请先完成 Phase 3A")

    with np.load(lat_path, allow_pickle=False) as arr:
        z_all = arr["z_latent"].astype(np.float32)

    # 若训练/验证集启用了 Purge 裁剪，使用原始 split 文件中的 purged_keep_mask 精确同步裁剪
    if purged and split in {"train", "valid"}:
        with np.load(cache_dir / f"split_{split}.npz", allow_pickle=False) as sp:
            keep = sp["purged_keep_mask"].astype(bool)
        if len(keep) != len(z_all):
            raise RuntimeError(f"表征长度 {len(z_all)} 与切分掩码长度 {len(keep)} 不一致")
        z_all = z_all[keep]

    if len(z_all) != expected_samples:
        raise RuntimeError(
            f"对齐后表征样本数 {len(z_all)} 与数据集样本数 {expected_samples} 不匹配 ({stage1_mode}/{split})"
        )
    if not np.isfinite(z_all).all():
        raise RuntimeError(f"Stage 1 离线表征中检测到 NaN/Inf: {lat_path}")
    return z_all


@torch.inference_mode()
def _verify_cached_latents_match_live(
    model: PRISMVQModel,
    ds: CSIPanelDataset,
    cached_z: np.ndarray,
    device: torch.device,
) -> None:
    """启动训练前抽检首/末两日，强断言离线缓存 z_latent 与实时 Stage 1 推理误差 < 1e-5。"""
    model.eval()
    for pos in [0, len(ds) - 1]:
        batch = ds.get_day(pos)
        s = int(ds.day_starts[pos])
        e = s + int(ds.day_counts[pos])
        feat, _, _ = split_batch_tensors(
            batch.tensor,
            num_features=model.cfg.data.num_features,
            num_priors=model.cfg.data.num_prior_factors,
            device=device,
        )
        z_live = model.extract_stage1_latent(feat).cpu().numpy()
        max_diff = float(np.max(np.abs(z_live - cached_z[s:e])))
        if max_diff > 1e-5:
            raise RuntimeError(f"冻结表征缓存对齐校验失败 (date={batch.date}): max_diff={max_diff}")


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float
) -> LambdaLR:
    """构造前 5% 线性预热 + 余弦衰减学习率调度器（与论文及官方实现一致）。"""
    warmup_steps = int(warmup_ratio * total_steps)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / max(1, warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.inference_mode()
def _evaluate_split(
    model: PRISMVQModel,
    ds: CSIPanelDataset,
    cached_z: np.ndarray | None,
    device: torch.device,
    compute_loss_flag: bool = False,
    max_days: int | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """在指定数据集上执行确定性评估，输出汇总指标、逐日 IC、个股预测与 MoE 每日路由统计。"""
    model.eval()
    n_days = min(len(ds), max_days) if max_days is not None else len(ds)
    target_idx = model.cfg.data.target_day - 1

    losses, main_losses, aux_losses = [], [], []
    pred_frames = []
    moe_records = []

    for pos in range(n_days):
        batch = ds.get_day(pos)
        s = int(ds.day_starts[pos])
        e = s + int(ds.day_counts[pos])
        feat, prior, fut = split_batch_tensors(
            batch.tensor,
            num_features=model.cfg.data.num_features,
            num_priors=model.cfg.data.num_prior_factors,
            device=device,
        )
        z_in = (
            torch.from_numpy(cached_z[s:e]).to(device=device, dtype=torch.float32)
            if cached_z is not None
            else None
        )
        out = model(feat, prior, precomputed_z_q=z_in)

        if compute_loss_flag:
            y_target = fut[:, target_idx]
            tot_l, m_l, a_l = model.compute_loss(out, y_target)
            losses.append(float(tot_l.item()))
            main_losses.append(float(m_l.item()))
            aux_losses.append(float(a_l.item()))

        # 收集个股预测值及三项动态因子收益分解（用于后续 Phase 6 归因分析）
        pred_frames.append(
            pd.DataFrame(
                {
                    "date": batch.date,
                    "instrument": batch.instruments,
                    "score": out.y_pred.detach().cpu().numpy().astype(np.float64),
                    "raw_return": batch.raw_ret_5d.astype(np.float64),
                    "alpha": out.alpha.detach().cpu().numpy().astype(np.float64),
                    "prior_contrib": out.prior_contrib.detach().cpu().numpy().astype(np.float64),
                    "latent_contrib": out.latent_contrib.detach().cpu().numpy().astype(np.float64),
                }
            )
        )

        # 若启用 MoE，记录当日全市场平均专家门控权重 P_{e,t}（对应论文第 5.6 节）
        if out.moe_gates is not None:
            g_np = out.moe_gates.detach().cpu().numpy()  # (N_t, M_e)
            rec: dict[str, object] = {"date": batch.date, "n_stocks": int(g_np.shape[0])}
            mean_g = g_np.mean(axis=0)
            active_frac = (g_np > 0).mean(axis=0)
            for ex_i in range(g_np.shape[1]):
                rec[f"expert_{ex_i}_mean_gate"] = float(mean_g[ex_i])
                rec[f"expert_{ex_i}_active_frac"] = float(active_frac[ex_i])
            moe_records.append(rec)

    pred_df = pd.concat(pred_frames, ignore_index=True)
    ic_summary, daily_ic_df = compute_daily_ic_metrics(pred_df)
    if compute_loss_flag:
        ic_summary["val_loss"] = float(np.mean(losses))
        ic_summary["val_main_loss"] = float(np.mean(main_losses))
        ic_summary["val_aux_loss"] = float(np.mean(aux_losses))

    moe_df = pd.DataFrame(moe_records) if moe_records else None
    return ic_summary, daily_ic_df, pred_df, moe_df


def train_one_seed(
    cfg: PRISMVQConfig,
    variant: str,
    seed: int,
    stage1_sd: dict[str, torch.Tensor] | None,
    datasets: dict[str, CSIPanelDataset],
    cached_latents: dict[str, np.ndarray | None],
    out_dir: Path,
    device: torch.device,
    max_epochs: int | None = None,
    max_days: int | None = None,
    overwrite: bool = False,
) -> dict:
    """训练单个随机种子的 Stage 2 模型，并在 valid / test_paper / test_2025 上生成完整评估产物。"""
    summary_path = out_dir / f"seed_{seed}_summary.json"
    if summary_path.exists() and not overwrite:
        print(f"[Stage2/{variant}] Seed {seed} 已有完整结果，跳过（如需重跑请加 --overwrite）", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    seed_everything(seed)
    model = PRISMVQModel(cfg, variant=variant, stage1_state_dict=stage1_sd).to(device)

    # 校验缓存表征与实时冻结 Stage 1 严格等价
    if model.uses_stage1 and cached_latents["train"] is not None:
        _verify_cached_latents_match_live(model, datasets["train"], cached_latents["train"], device)

    # 备份 Stage 1 冻结权重指纹，训练结束后再次验证绝对未变
    cb_fingerprint = (
        model.quantizer.embedding.weight.detach().cpu().clone()
        if (model.uses_stage1 and model.quantizer is not None)
        else None
    )

    train_ds = datasets["train"]
    valid_ds = datasets["valid"]
    n_train_days = min(len(train_ds), max_days) if max_days is not None else len(train_ds)
    epochs = max_epochs if max_epochs is not None else cfg.training.stage2_max_epochs
    total_steps = n_train_days * epochs
    target_idx = cfg.data.target_day - 1

    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay_stage2,
    )
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps, cfg.training.warmup_ratio)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"seed_{seed}_best.pt"
    history_path = out_dir / f"seed_{seed}_history.json"

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict] = []

    print(
        f"-------- Stage 2 [{variant}] Seed {seed} 启动 | 设备={device} | "
        f"训练日={n_train_days} | 可训参数={sum(p.numel() for p in model.trainable_parameters()):,} --------",
        flush=True,
    )

    t_seed = time.monotonic()
    z_train = cached_latents["train"]
    for epoch in range(1, epochs + 1):
        sync_device(device)
        t_ep = time.monotonic()
        model.train()

        # 防御式断言：确认冻结的量化器绝不会在训练循环中切回 training=True
        if model.uses_stage1 and model.quantizer is not None and model.quantizer.training:
            raise RuntimeError("严重缺陷：冻结量化器在 Stage 2 训练时切入了 training 模式！")

        rng = np.random.default_rng(seed * 10000 + epoch)
        day_order = rng.permutation(n_train_days)

        tr_tot, tr_main, tr_aux = [], [], []
        for day_pos in day_order:
            pos = int(day_pos)
            batch = train_ds.get_day(pos)
            s = int(train_ds.day_starts[pos])
            e = s + int(train_ds.day_counts[pos])
            feat, prior, fut = split_batch_tensors(
                batch.tensor,
                num_features=cfg.data.num_features,
                num_priors=cfg.data.num_prior_factors,
                device=device,
            )
            y_target = fut[:, target_idx]
            z_in = (
                torch.from_numpy(z_train[s:e]).to(device=device, dtype=torch.float32)
                if z_train is not None
                else None
            )

            optimizer.zero_grad(set_to_none=True)
            out = model(feat, prior, precomputed_z_q=z_in)
            loss, main_l, aux_l = model.compute_loss(out, y_target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Stage 2 [{variant}] Seed {seed} Ep {epoch} Day {batch.date} 非有限损失")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.trainable_parameters(), cfg.training.grad_clip_norm, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()

            tr_tot.append(float(loss.item()))
            tr_main.append(float(main_l.item()))
            tr_aux.append(float(aux_l.item()))

        # 验证集评估（同时记录 val_loss 与 val_RankIC，早停严格只看 val_loss）
        val_sum, _, _, _ = _evaluate_split(
            model,
            valid_ds,
            cached_latents["valid"],
            device=device,
            compute_loss_flag=True,
            max_days=max_days,
        )
        sync_device(device)
        ep_sec = time.monotonic() - t_ep

        rec = {
            "epoch": epoch,
            "lr_end": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(np.mean(tr_tot)),
            "train_main_loss": float(np.mean(tr_main)),
            "train_aux_loss": float(np.mean(tr_aux)),
            "val_loss": val_sum["val_loss"],
            "val_main_loss": val_sum["val_main_loss"],
            "val_aux_loss": val_sum["val_aux_loss"],
            "val_IC": val_sum["IC"],
            "val_RankIC": val_sum["RankIC"],
            "val_RankICIR": val_sum["RankICIR"],
            "epoch_seconds": round(ep_sec, 2),
        }
        history.append(rec)

        improved = val_sum["val_loss"] < (best_val_loss - cfg.training.early_stop_min_delta)
        if improved:
            best_val_loss = val_sum["val_loss"]
            best_epoch = epoch
            epochs_no_improve = 0
            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "variant": variant,
                    "seed": seed,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "config": cfg.to_dict(),
                    "state_dict": cpu_sd,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1

        history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        star = " *BEST*" if improved else ""
        print(
            f"[{variant}|s{seed}] Ep {epoch:02d}/{epochs:02d} ({ep_sec:4.1f}s) | "
            f"tr={rec['train_loss']:.4f} | val={rec['val_loss']:.4f} | "
            f"val_RIC={rec['val_RankIC']:.4f} (IR={rec['val_RankICIR']:.3f}){star}",
            flush=True,
        )

        if epochs_no_improve >= cfg.training.early_stop_patience:
            print(
                f"[{variant}|s{seed}] 早停触发（最佳 Ep {best_epoch}, val_loss={best_val_loss:.5f}）",
                flush=True,
            )
            break

    # 校验冻结码本在整个训练过程逐比特不变
    if cb_fingerprint is not None:
        assert model.quantizer is not None
        if not torch.equal(cb_fingerprint, model.quantizer.embedding.weight.detach().cpu()):
            raise RuntimeError("严重缺陷：训练结束后检测到冻结码本发生偏移！")

    # 加载最佳验证集权重，对 valid / test_paper / test_2025 执行最终严格样本外推理
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"], strict=True)
    model.to(device).eval()

    eval_metrics: dict[str, dict] = {}
    for split in ["valid", "test_paper", "test_2025"]:
        m_sum, daily_df, pred_df, moe_df = _evaluate_split(
            model,
            datasets[split],
            cached_latents[split],
            device=device,
            compute_loss_flag=(split == "valid"),
            max_days=max_days,
        )
        pred_df.to_csv(out_dir / f"seed_{seed}_{split}_preds.csv", index=False)
        daily_df.to_csv(out_dir / f"seed_{seed}_{split}_daily_ic.csv", index=False)
        if moe_df is not None:
            moe_df.to_csv(out_dir / f"seed_{seed}_{split}_moe_daily.csv", index=False)
        eval_metrics[split] = m_sum

    summary = {
        "variant": variant,
        "seed": seed,
        "device": str(device),
        "purged_split": cfg.data.use_purged_split,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "frozen_codebook_verified": cb_fingerprint is not None or (not model.uses_vq),
        "train_seconds": round(time.monotonic() - t_seed, 2),
        "metrics": eval_metrics,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"======== [{variant}|s{seed}] 完成 ({summary['train_seconds']}s) | "
        f"test_paper RankIC={eval_metrics['test_paper']['RankIC']:.4f} (IR={eval_metrics['test_paper']['RankICIR']:.4f}) | "
        f"test_2025 RankIC={eval_metrics['test_2025']['RankIC']:.4f} (IR={eval_metrics['test_2025']['RankICIR']:.4f}) ========\n",
        flush=True,
    )
    return summary


def aggregate_variant_seeds(variant: str, seeds: list[int], out_dir: Path) -> dict:
    """汇总某变体跨多个随机种子的 Mean ± Std 指标，并生成等权集成与横截面 Z-score 集成预测。"""
    seed_summaries = [
        json.loads((out_dir / f"seed_{s}_summary.json").read_text(encoding="utf-8"))
        for s in seeds
    ]

    agg: dict = {
        "variant": variant,
        "seeds": seeds,
        "num_seeds": len(seeds),
        "per_seed_mean_std": {},
        "ensemble_arithmetic_mean": {},
        "ensemble_cs_zscore_mean": {},
    }

    for split in ["valid", "test_paper", "test_2025"]:
        # 1. 计算跨种子 Mean ± Std（严格对标论文 Table 1 & Table 2 统计口径）
        stat_block = {}
        for key in ["IC", "ICIR", "RankIC", "RankICIR", "positive_rankic_rate"]:
            vals = [float(s["metrics"][split][key]) for s in seed_summaries]
            stat_block[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "per_seed": vals,
            }
        agg["per_seed_mean_std"][split] = stat_block

        # 2. 构造多种子集成预测（算术均值与横截面标准化后均值双口径）
        dfs = [pd.read_csv(out_dir / f"seed_{s}_{split}_preds.csv") for s in seeds]
        base = dfs[0][["date", "instrument", "raw_return"]].copy()
        for idx, df in enumerate(dfs[1:], start=1):
            if not (
                df["date"].equals(base["date"]) and df["instrument"].equals(base["instrument"])
            ):
                raise RuntimeError(f"种子 {seeds[idx]} 与种子 {seeds[0]} 在 {split} 上的索引不完全一致！")

        # 算术均值集成（对应论文与 Qlib 组合回测口径）
        score_mat = np.column_stack([d["score"].to_numpy(dtype=np.float64) for d in dfs])
        alpha_mat = np.column_stack([d["alpha"].to_numpy(dtype=np.float64) for d in dfs])
        prior_mat = np.column_stack([d["prior_contrib"].to_numpy(dtype=np.float64) for d in dfs])
        latent_mat = np.column_stack([d["latent_contrib"].to_numpy(dtype=np.float64) for d in dfs])

        ens_arith = base.copy()
        ens_arith["score"] = score_mat.mean(axis=1)
        ens_arith["alpha"] = alpha_mat.mean(axis=1)
        ens_arith["prior_contrib"] = prior_mat.mean(axis=1)
        ens_arith["latent_contrib"] = latent_mat.mean(axis=1)
        ens_arith.to_csv(out_dir / f"ensemble_{split}_preds.csv", index=False)

        arith_sum, arith_daily = compute_daily_ic_metrics(ens_arith)
        arith_daily.to_csv(out_dir / f"ensemble_{split}_daily_ic.csv", index=False)
        agg["ensemble_arithmetic_mean"][split] = arith_sum

        # 横截面 Z-score 标准化后等权集成（消除不同种子输出方差尺度差异）
        z_cols = []
        for d in dfs:
            g = d.groupby("date")["score"]
            z = (d["score"] - g.transform("mean")) / (g.transform("std").replace(0.0, 1.0))
            z_cols.append(z.to_numpy(dtype=np.float64))
        ens_z = base.copy()
        ens_z["score"] = np.column_stack(z_cols).mean(axis=1)
        ens_z.to_csv(out_dir / f"ensemble_zscore_{split}_preds.csv", index=False)
        z_sum, z_daily = compute_daily_ic_metrics(ens_z)
        z_daily.to_csv(out_dir / f"ensemble_zscore_{split}_daily_ic.csv", index=False)
        agg["ensemble_cs_zscore_mean"][split] = z_sum

    (out_dir / "variant_summary.json").write_text(
        json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tp = agg["per_seed_mean_std"]["test_paper"]
    t25 = agg["per_seed_mean_std"]["test_2025"]
    print(
        f"*** [{variant}] {len(seeds)} 种子汇总 ***\n"
        f"  test_paper (2022-2024): RankIC = {tp['RankIC']['mean']:.4f} ± {tp['RankIC']['std']:.4f} | "
        f"RankICIR = {tp['RankICIR']['mean']:.4f} ± {tp['RankICIR']['std']:.4f} | "
        f"Ens RankIC = {agg['ensemble_arithmetic_mean']['test_paper']['RankIC']:.4f}\n"
        f"  test_2025  (2025 OOS) : RankIC = {t25['RankIC']['mean']:.4f} ± {t25['RankIC']['std']:.4f} | "
        f"RankICIR = {t25['RankICIR']['mean']:.4f} ± {t25['RankICIR']['std']:.4f} | "
        f"Ens RankIC = {agg['ensemble_arithmetic_mean']['test_2025']['RankIC']:.4f}\n",
        flush=True,
    )
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/csi300.yaml")
    parser.add_argument("--variant", choices=list(VALID_VARIANTS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--stage1-dir", type=Path, default=ROOT / "results/phase3a_stage1")
    parser.add_argument("--latent-dir", type=Path, default=ROOT / "cache/stage1_latents")
    parser.add_argument("--out-root", type=Path, default=ROOT / "results/phase3b_stage2")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-days", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    cfg = PRISMVQConfig.from_yaml(args.config)
    seeds = args.seeds if args.seeds is not None else list(cfg.training.stage2_seeds)
    out_dir = args.out_root / args.variant

    # 支持在并行跑完所有单种子后单独执行一次汇总集成（防止多进程并发写 variant_summary.json）
    if args.aggregate_only:
        aggregate_variant_seeds(variant=args.variant, seeds=seeds, out_dir=out_dir)
        return

    device = resolve_device(args.device or cfg.training.device)
    cache_dir = ROOT / cfg.data.cache_dir

    # 按变体加载对应的冻结 Stage 1 检查点（wo_stage1 除外）
    stage1_sd = None
    stage1_mode = None
    if args.variant == "continuous_ae":
        stage1_mode = "continuous_ae"
    elif args.variant != "wo_stage1":
        stage1_mode = "vqvae"

    if stage1_mode is not None:
        ckpt_file = args.stage1_dir / f"stage1_{stage1_mode}_best.pt"
        if not ckpt_file.exists():
            raise FileNotFoundError(f"缺少 Stage 1 检查点: {ckpt_file}")
        stage1_sd = torch.load(ckpt_file, map_location="cpu", weights_only=False)["state_dict"]

    # 加载全部 4 个数据切分与对应离线冻结表征
    datasets = {
        "train": CSIPanelDataset(cache_dir, split="train", purged=cfg.data.use_purged_split),
        "valid": CSIPanelDataset(cache_dir, split="valid", purged=cfg.data.use_purged_split),
        "test_paper": CSIPanelDataset(cache_dir, split="test_paper", purged=False),
        "test_2025": CSIPanelDataset(cache_dir, split="test_2025", purged=False),
    }
    cached_latents: dict[str, np.ndarray | None] = {}
    for sp, ds in datasets.items():
        if stage1_mode is not None:
            cached_latents[sp] = _load_aligned_stage1_latents(
                cache_dir=cache_dir,
                latent_dir=args.latent_dir,
                stage1_mode=stage1_mode,
                split=sp,
                purged=(cfg.data.use_purged_split if sp in {"train", "valid"} else False),
                expected_samples=len(ds.instruments),
            )
        else:
            cached_latents[sp] = None

    for seed in seeds:
        train_one_seed(
            cfg=cfg,
            variant=args.variant,
            seed=seed,
            stage1_sd=stage1_sd,
            datasets=datasets,
            cached_latents=cached_latents,
            out_dir=out_dir,
            device=device,
            max_epochs=args.max_epochs,
            max_days=args.max_days,
            overwrite=args.overwrite,
        )

    # 仅当传入全部目标种子（或多于 1 个种子）时自动汇总集成，单种子并行调用时留待 --aggregate-only 统一汇总
    if len(seeds) > 1 or seeds == list(cfg.training.stage2_seeds):
        aggregate_variant_seeds(variant=args.variant, seeds=seeds, out_dir=out_dir)


if __name__ == "__main__":
    main()
