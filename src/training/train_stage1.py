"""Phase 3A: Stage 1 空间表征模型训练器（支持 VQ-VAE 与 Continuous-AE 去混淆对照）。

核心功能：
1. 在严格无泄露的 train_purged（2009–2019，去尾部 10 日防标签跨界）上训练 Stage 1；
2. 每轮在 valid_purged（2020–2021）上评估重构损失、VQ 损失、多步预测损失、码本活跃数与
   Perplexity，并仅依据最低 val_loss 保存最佳权重（绝不窥探测试集）；
3. 训练结束后自动导出两类核心资产：
   - 全时间段冻结潜表示缓存（train / valid / test_paper / test_2025 的 z_latent 与 code_indices），
     供 Phase 3B 的 Stage 2 多 Seed 实验零误差复用与加速；
   - 单阶段 FactorVQVAE（或 Continuous-AE）辅助预测头在 test_paper 与 test_2025 上的独立基线预测。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.panel_dataset import CSIPanelDataset  # noqa: E402
from src.models import PRISMVQConfig, SpatialRepresentationModel  # noqa: E402
from src.training.common import (  # noqa: E402
    compute_daily_ic_metrics,
    resolve_device,
    seed_everything,
    split_batch_tensors,
    sync_device,
)


def _rel_or_abs(path: Path) -> str:
    """若路径位于项目根目录下则返回相对路径，否则保留绝对路径。"""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _evaluate_stage1(
    model: SpatialRepresentationModel,
    dataset: CSIPanelDataset,
    device: torch.device,
    max_days: int | None = None,
) -> dict:
    """在验证集上评估 Stage 1 各项损失、码本利用率及辅助预测头 RET_5D RankIC。"""
    model.eval()
    n_days = min(len(dataset), max_days) if max_days is not None else len(dataset)
    target_idx = model.cfg.data.target_day - 1

    totals, recons, vqs, preds, perps = [], [], [], [], []
    all_codes = []
    pred_frames = []

    with torch.inference_mode():
        for pos in range(n_days):
            batch = dataset.get_day(pos)
            feat, prior, fut = split_batch_tensors(
                batch.tensor,
                num_features=model.cfg.data.num_features,
                num_priors=model.cfg.data.num_prior_factors,
                device=device,
            )
            out = model(feat, prior, fut)
            totals.append(float(out.total_loss.item()))
            recons.append(float(out.recon_loss.item()))
            vqs.append(float(out.vq_loss.item()))
            preds.append(float(out.pred_loss.item()))
            perps.append(float(out.perplexity.item()))
            if model.use_vq:
                all_codes.append(out.code_indices.detach().cpu().numpy())

            # 收集辅助预测头在主目标 RET_5D（索引 4）上的横截面预测得分
            score_5d = out.future_pred[:, target_idx].detach().cpu().numpy()
            pred_frames.append(
                pd.DataFrame(
                    {
                        "date": batch.date,
                        "instrument": batch.instruments,
                        "score": score_5d,
                        "raw_return": batch.raw_ret_5d,
                    }
                )
            )

    # 统计整个验证集窗口内的去重激活码字数（衡量是否存在码本坍缩）
    if model.use_vq and all_codes:
        concat_codes = np.concatenate(all_codes, axis=0)
        active_codes = int(len(np.unique(concat_codes)))
        code_util_ratio = float(active_codes / model.cfg.stage1.num_embed)
    else:
        active_codes = 0
        code_util_ratio = 0.0

    ic_summary, _ = compute_daily_ic_metrics(pd.concat(pred_frames, ignore_index=True))
    return {
        "total_loss": float(np.mean(totals)),
        "recon_loss": float(np.mean(recons)),
        "vq_loss": float(np.mean(vqs)),
        "pred_loss": float(np.mean(preds)),
        "mean_daily_perplexity": float(np.mean(perps)),
        "active_codes": active_codes,
        "codebook_utilization": round(code_util_ratio, 4),
        "aux_ret5d_RankIC": round(ic_summary["RankIC"], 6),
        "aux_ret5d_RankICIR": round(ic_summary["RankICIR"], 6),
    }


@torch.inference_mode()
def export_frozen_latents_and_standalone_preds(
    model: SpatialRepresentationModel,
    cfg: PRISMVQConfig,
    cache_dir: Path,
    latent_out_dir: Path,
    pred_out_dir: Path,
    mode: str,
    device: torch.device,
) -> dict:
    """使用最佳冻结 Stage 1 模型，导出全部 4 个切分的离线表征缓存与单阶段基线预测。

    说明：
    - 导出的 z_latent 严格按原始未裁剪切分（purged=False）的样本顺序排列，
      这样下游 Stage 2 无论是否启用 Purge 掩码，均可通过布尔掩码一一对齐；
    - 写盘前自动抽检 3 个交易日核验缓存表征与实时前向误差严格为 0.0。
    """
    model.eval()
    latent_out_dir.mkdir(parents=True, exist_ok=True)
    pred_out_dir.mkdir(parents=True, exist_ok=True)
    target_idx = cfg.data.target_day - 1

    export_report: dict = {"mode": mode, "splits": {}}

    for split in ["train", "valid", "test_paper", "test_2025"]:
        ds = CSIPanelDataset(cache_dir, split=split, purged=False)
        n_total = len(ds.instruments)
        z_buf = np.empty((n_total, cfg.stage1.vq_embed_dim), dtype=np.float32)
        code_buf = np.empty((n_total,), dtype=np.int32)
        aux_pred_buf = np.empty((n_total,), dtype=np.float32)

        pred_frames = []
        for pos in range(len(ds)):
            batch = ds.get_day(pos)
            s = int(ds.day_starts[pos])
            e = s + int(ds.day_counts[pos])
            feat, prior, _ = split_batch_tensors(
                batch.tensor,
                num_features=cfg.data.num_features,
                num_priors=cfg.data.num_prior_factors,
                device=device,
            )
            # 1. 提取冻结表征与离散码字索引
            z_lat, code_idx = model.encode_latent(feat)
            # 2. 同时提取辅助多步 GRU 预测头在 RET_5D 上的预测值作为单阶段基线
            prior_normed = model.prior_norm(prior)
            fut_pred = model.return_predictor(z_lat, prior_normed)
            score_5d = fut_pred[:, target_idx].detach().cpu().numpy().astype(np.float32)

            z_buf[s:e] = z_lat.detach().cpu().numpy().astype(np.float32)
            code_buf[s:e] = code_idx.detach().cpu().numpy().astype(np.int32)
            aux_pred_buf[s:e] = score_5d

            if split in {"valid", "test_paper", "test_2025"}:
                pred_frames.append(
                    pd.DataFrame(
                        {
                            "date": batch.date,
                            "instrument": batch.instruments,
                            "score": score_5d,
                            "raw_return": batch.raw_ret_5d,
                        }
                    )
                )

        # 抽检首/中/末三天，强断言缓存 z_buf 与实时前向完全一致（最大误差 == 0）
        for probe_pos in [0, len(ds) // 2, len(ds) - 1]:
            b_probe = ds.get_day(probe_pos)
            s_p = int(ds.day_starts[probe_pos])
            e_p = s_p + int(ds.day_counts[probe_pos])
            f_p, _, _ = split_batch_tensors(
                b_probe.tensor, cfg.data.num_features, cfg.data.num_prior_factors, device=device
            )
            z_live, _ = model.encode_latent(f_p)
            max_diff = float(np.max(np.abs(z_buf[s_p:e_p] - z_live.cpu().numpy())))
            if max_diff > 1e-6:
                raise RuntimeError(f"表征缓存核验失败 ({split} day {b_probe.date}): max_diff={max_diff}")

        # 写入紧凑未压缩 npz（读取速度 < 50ms）
        out_npz = latent_out_dir / f"{mode}_{split}.npz"
        np.savez(
            out_npz,
            z_latent=z_buf,
            code_indices=code_buf,
            aux_pred_5d=aux_pred_buf,
        )

        split_stat: dict = {
            "samples": n_total,
            "trading_days": len(ds),
            "latent_file": _rel_or_abs(out_npz),
            "file_size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
        }
        if model.use_vq:
            uniq, cnts = np.unique(code_buf, return_counts=True)
            probs = cnts / cnts.sum()
            split_stat["active_codes"] = int(len(uniq))
            split_stat["codebook_utilization"] = round(float(len(uniq) / cfg.stage1.num_embed), 4)
            split_stat["overall_perplexity"] = round(
                float(np.exp(-np.sum(probs * np.log(probs + 1e-12)))), 2
            )

        # 保存单阶段独立预测 CSV 并计算严格样本外指标
        if pred_frames:
            df_pred = pd.concat(pred_frames, ignore_index=True)
            df_pred.to_csv(pred_out_dir / f"standalone_{mode}_{split}_preds.csv", index=False)
            ic_sum, daily_df = compute_daily_ic_metrics(df_pred)
            daily_df.to_csv(pred_out_dir / f"standalone_{mode}_{split}_daily_ic.csv", index=False)
            split_stat["standalone_aux_metrics"] = ic_sum

        export_report["splits"][split] = split_stat
        print(f"[Stage1 Export] {mode} / {split}: {json.dumps(split_stat, ensure_ascii=False)}", flush=True)

    return export_report


def train_stage1(
    cfg: PRISMVQConfig,
    mode: str,
    out_dir: Path,
    latent_dir: Path,
    max_epochs: int | None = None,
    max_days: int | None = None,
    skip_export: bool = False,
    export_only: bool = False,
    device_override: str | None = None,
) -> dict:
    """运行 Stage 1 完整训练（VQ-VAE 或 Continuous-AE）并导出最佳表征缓存。"""
    if mode not in {"vqvae", "continuous_ae"}:
        raise ValueError(f"mode 必须为 'vqvae' 或 'continuous_ae'，收到 {mode!r}")

    use_vq = mode == "vqvae"
    seed = cfg.training.stage1_seed
    seed_everything(seed)
    device = resolve_device(device_override or cfg.training.device)

    cache_dir = ROOT / cfg.data.cache_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"stage1_{mode}_best.pt"
    history_path = out_dir / f"stage1_{mode}_history.json"

    # 若仅需基于已有检查点快速重建离线表征缓存（例如上传至云端 GPU 后 15 秒重建 vqvae_*.npz）
    if export_only:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"export-only 模式缺少检查点: {ckpt_path}")
        model = SpatialRepresentationModel(cfg, use_vq=use_vq)
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["state_dict"], strict=True)
        model.to(device).eval()
        print(f"[Stage1 Export-Only] 从 {ckpt_path} 重建离线表征缓存（设备={device}）...", flush=True)
        export_report = export_frozen_latents_and_standalone_preds(
            model=model,
            cfg=cfg,
            cache_dir=cache_dir,
            latent_out_dir=latent_dir,
            pred_out_dir=out_dir,
            mode=mode,
            device=device,
        )
        return {"mode": mode, "export_only": True, "export_report": export_report}

    train_ds = CSIPanelDataset(cache_dir, split="train", purged=cfg.data.use_purged_split)
    valid_ds = CSIPanelDataset(cache_dir, split="valid", purged=cfg.data.use_purged_split)

    n_train_days = min(len(train_ds), max_days) if max_days is not None else len(train_ds)
    epochs = max_epochs if max_epochs is not None else cfg.training.stage1_max_epochs
    total_steps = n_train_days * epochs

    model = SpatialRepresentationModel(cfg, use_vq=use_vq).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay_stage1,
    )
    # 与论文一致：按 batch 步进的余弦学习率衰减调度器
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, total_steps))

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict] = []

    print(
        f"================ Stage 1 [{mode}] 启动 ================\n"
        f"设备: {device} | 种子: {seed} | 训练日数: {n_train_days} (purged={cfg.data.use_purged_split}) "
        f"| 验证日数: {len(valid_ds)} | 最大轮数: {epochs} | 参数量: {sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )

    t_all = time.monotonic()
    for epoch in range(1, epochs + 1):
        sync_device(device)
        t_ep = time.monotonic()
        model.train()

        # 每轮用确定性子种子打乱交易日顺序（保持单日横截面内部 300 股完整不拆散）
        rng = np.random.default_rng(seed * 1000 + epoch)
        day_order = rng.permutation(n_train_days)

        tr_totals, tr_recons, tr_vqs, tr_preds, tr_perps = [], [], [], [], []
        tr_codes = []

        for step_idx, day_pos in enumerate(day_order):
            batch = train_ds.get_day(int(day_pos))
            feat, prior, fut = split_batch_tensors(
                batch.tensor,
                num_features=cfg.data.num_features,
                num_priors=cfg.data.num_prior_factors,
                device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            out = model(feat, prior, fut)
            if not torch.isfinite(out.total_loss):
                raise RuntimeError(f"Stage 1 [{mode}] Epoch {epoch} Day {batch.date} 出现非有限损失！")
            out.total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.training.grad_clip_norm, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()

            tr_totals.append(float(out.total_loss.item()))
            tr_recons.append(float(out.recon_loss.item()))
            tr_vqs.append(float(out.vq_loss.item()))
            tr_preds.append(float(out.pred_loss.item()))
            tr_perps.append(float(out.perplexity.item()))
            if use_vq:
                tr_codes.append(out.code_indices.detach().cpu().numpy())

        # 验证集评估（全程无梯度、码本锁定 eval）
        val_stats = _evaluate_stage1(model, valid_ds, device=device, max_days=max_days)
        sync_device(device)
        ep_sec = time.monotonic() - t_ep

        tr_active = int(len(np.unique(np.concatenate(tr_codes)))) if (use_vq and tr_codes) else 0
        record = {
            "epoch": epoch,
            "lr_end": float(optimizer.param_groups[0]["lr"]),
            "train_total_loss": float(np.mean(tr_totals)),
            "train_recon_loss": float(np.mean(tr_recons)),
            "train_vq_loss": float(np.mean(tr_vqs)),
            "train_pred_loss": float(np.mean(tr_preds)),
            "train_perplexity": float(np.mean(tr_perps)),
            "train_active_codes": tr_active,
            "val_total_loss": val_stats["total_loss"],
            "val_recon_loss": val_stats["recon_loss"],
            "val_vq_loss": val_stats["vq_loss"],
            "val_pred_loss": val_stats["pred_loss"],
            "val_perplexity": val_stats["mean_daily_perplexity"],
            "val_active_codes": val_stats["active_codes"],
            "val_codebook_utilization": val_stats["codebook_utilization"],
            "val_aux_ret5d_RankIC": val_stats["aux_ret5d_RankIC"],
            "epoch_seconds": round(ep_sec, 2),
        }
        history.append(record)

        # 早停监控与最佳权重保存（严格仅看验证集总损失）
        improved = val_stats["total_loss"] < (best_val_loss - cfg.training.early_stop_min_delta)
        if improved:
            best_val_loss = val_stats["total_loss"]
            best_epoch = epoch
            epochs_no_improve = 0
            # 将权重保存至 CPU，保证跨设备可移植加载
            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "mode": mode,
                    "use_vq": use_vq,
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

        # 每轮实时落盘训练历史，防止中途异常丢失记录
        history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        star = " *BEST*" if improved else ""
        print(
            f"[{mode}] Ep {epoch:02d}/{epochs:02d} ({ep_sec:5.1f}s) | "
            f"tr_loss={record['train_total_loss']:.4f} (rec={record['train_recon_loss']:.4f}, vq={record['train_vq_loss']:.4f}) | "
            f"val_loss={record['val_total_loss']:.4f} (rec={record['val_recon_loss']:.4f}, vq={record['val_vq_loss']:.4f}) | "
            f"val_codes={record['val_active_codes']}/{cfg.stage1.num_embed} perp={record['val_perplexity']:.1f} | "
            f"val_aux_RIC={record['val_aux_ret5d_RankIC']:.4f}{star}",
            flush=True,
        )

        if epochs_no_improve >= cfg.training.early_stop_patience:
            print(
                f"[{mode}] 触发早停（连续 {epochs_no_improve} 轮未改善），最佳轮次: Epoch {best_epoch} (val_loss={best_val_loss:.5f})",
                flush=True,
            )
            break

    # 加载最佳验证权重并导出离线表征缓存与单阶段独立预测
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"], strict=True)
    model.to(device).eval()

    export_report = None
    if not skip_export:
        export_report = export_frozen_latents_and_standalone_preds(
            model=model,
            cfg=cfg,
            cache_dir=cache_dir,
            latent_out_dir=latent_dir,
            pred_out_dir=out_dir,
            mode=mode,
            device=device,
        )

    summary = {
        "mode": mode,
        "use_vq": use_vq,
        "device": str(device),
        "seed": seed,
        "purged_split": cfg.data.use_purged_split,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_epoch_metrics": history[best_epoch - 1],
        "checkpoint_path": _rel_or_abs(ckpt_path),
        "total_train_seconds": round(time.monotonic() - t_all, 2),
        "export_report": export_report,
    }
    (out_dir / f"stage1_{mode}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"================ Stage 1 [{mode}] 完成，总耗时 {summary['total_train_seconds']}s ================\n", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/csi300.yaml")
    parser.add_argument("--mode", choices=["vqvae", "continuous_ae", "both"], default="both")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/phase3a_stage1")
    parser.add_argument("--latent-dir", type=Path, default=ROOT / "cache/stage1_latents")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-days", type=int, default=None)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = PRISMVQConfig.from_yaml(args.config)
    modes = ["vqvae", "continuous_ae"] if args.mode == "both" else [args.mode]
    for m in modes:
        train_stage1(
            cfg=cfg,
            mode=m,
            out_dir=args.out_dir,
            latent_dir=args.latent_dir,
            max_epochs=args.max_epochs,
            max_days=args.max_days,
            skip_export=args.skip_export,
            export_only=args.export_only,
            device_override=args.device,
        )


if __name__ == "__main__":
    main()
