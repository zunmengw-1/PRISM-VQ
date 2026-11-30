"""PRISM-VQ 训练与横截面预测评估通用工具库。

提供所有训练器共享的确定性随机种子设置、设备解析、张量切片与每日横截面
IC / ICIR / RankIC / RankICIR 严格计算函数，确保全项目评估口径完全统一。
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr


def seed_everything(seed: int) -> None:
    """统一固定 Python、NumPy 与 PyTorch（含 MPS/CUDA）随机种子，确保实验可复现。"""
    # 固定 Python 标准库随机数生成器
    random.seed(seed)
    # 固定 NumPy 全局随机数生成器
    np.random.seed(seed)
    # 固定 PyTorch CPU 与加速器随机种子
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preferred: str = "auto") -> torch.device:
    """根据用户偏好与本机硬件自动选择计算设备，并在不支持时安全回退。

    优先级说明：
    - 'auto'（默认推荐）：优先 CUDA（云端 NVIDIA GPU）-> 次选 MPS（Apple Silicon）-> 最后 CPU；
    - 显式指定 'cuda' / 'mps' / 'cpu' 时，若目标不可用则自动按 CUDA -> MPS -> CPU 降级，
      避免在云端 Linux GPU 服务器上因配置文件写着 'mps' 而误退回 CPU。
    """
    pref = preferred.lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    # auto 或指定设备不可用时，按算力高低自动回退至可用加速器
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """等待异步加速器计算队列清空，用于精确计时。"""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def split_batch_tensors(
    batch_tensor: torch.Tensor,
    num_features: int = 158,
    num_priors: int = 13,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将单日原始三维张量 (N_t, T, 181) 拆解为 (feature, prior_last, future_returns)。

    参数：
        batch_tensor: 形状 (N_t, 20, 181)，列顺序为 [158 特征 | 13 先验 | 10 标签]
        num_features: Alpha158 特征数（默认 158）
        num_priors  : JKP 先验因子数（默认 13）
        device      : 目标计算设备（若提供则迁移至该设备）
    返回：
        feature       : 20 日技术面特征，形状 (N_t, 20, 158)
        prior_last    : 当日（已滞后至 t-1 的）13 维先验因子，形状 (N_t, 13)
        future_returns: 未来 1..10 日收益标签，形状 (N_t, 10)
    """
    # 若指定设备，先整块搬运再做零拷贝切片，减少主机到设备传输次数
    t = batch_tensor.to(device=device, dtype=torch.float32) if device is not None else batch_tensor.float()
    # 提取全部 20 个历史时间步的 158 维个股技术面特征
    feature = t[:, :, :num_features]
    # 提取决策日 t（时间维最后一步 -1）对应的 13 维先验因子（全市场当日共享）
    prior_last = t[:, -1, num_features : num_features + num_priors]
    # 提取决策日 t 对应的 10 个远期收益标签
    future_returns = t[:, -1, num_features + num_priors :]
    return feature, prior_last, future_returns


def compute_daily_ic_metrics(pred_df: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    """严格按交易日计算横截面 IC、ICIR、RankIC、RankICIR。

    输入要求：
        pred_df 必须包含列 ['date', 'instrument', 'score', 'raw_return']。
        测试集允许 raw_return 含少量 NaN（如停牌/退市股），本函数仅在每日有效对上计算相关性，
        同时强制要求预测得分 score 不得出现任何 NaN/Inf。

    返回：
        summary : 包含 IC、ICIR、RankIC、RankICIR、有效交易日数及日均有效股票数的汇总字典
        daily_df: 逐日指标明细表，便于后续 Block Bootstrap 显著性检验与分年度拆解
    """
    required_cols = {"date", "instrument", "score", "raw_return"}
    if not required_cols.issubset(pred_df.columns):
        raise ValueError(f"pred_df 缺少必要列，需要 {required_cols}，实际为 {set(pred_df.columns)}")
    if not np.isfinite(pred_df["score"].to_numpy()).all():
        raise RuntimeError("检测到预测得分 score 中存在 NaN 或 Inf！")

    daily_records = []
    # 按交易日升序逐日计算横截面 Pearson IC 与 Spearman RankIC
    for dt, grp in pred_df.groupby("date", sort=True):
        scores = grp["score"].to_numpy(dtype=np.float64)
        rets = grp["raw_return"].to_numpy(dtype=np.float64)
        # 仅保留真实远期收益有限的有效个股对
        valid = np.isfinite(rets)
        n_valid = int(valid.sum())
        if n_valid < 10:
            raise RuntimeError(f"交易日 {dt} 有效收益样本过少（仅 {n_valid} 只）")

        s_v = scores[valid]
        r_v = rets[valid]
        # 若模型输出退化为常数（方差为 0），显式记为 NaN 以触发警报
        if np.std(s_v) == 0.0 or np.std(r_v) == 0.0:
            ic_val, ric_val = float("nan"), float("nan")
        else:
            ic_val = float(pearsonr(s_v, r_v).statistic)
            ric_val = float(spearmanr(s_v, r_v).statistic)

        daily_records.append(
            {
                "date": str(dt),
                "n_stocks": int(len(grp)),
                "n_valid": n_valid,
                "IC": ic_val,
                "RankIC": ric_val,
            }
        )

    daily_df = pd.DataFrame(daily_records)
    ic_arr = daily_df["IC"].to_numpy(dtype=np.float64)
    ric_arr = daily_df["RankIC"].to_numpy(dtype=np.float64)

    # 与论文及官方 utils/test.py 保持一致：IR = mean / std（总体标准差 ddof=0）
    ic_mean = float(np.nanmean(ic_arr))
    ic_std = float(np.nanstd(ic_arr))
    ric_mean = float(np.nanmean(ric_arr))
    ric_std = float(np.nanstd(ric_arr))

    summary = {
        "trading_days": int(len(daily_df)),
        "mean_valid_stocks": float(daily_df["n_valid"].mean()),
        "IC": ic_mean,
        "IC_std": ic_std,
        "ICIR": float(ic_mean / ic_std) if ic_std > 0 else 0.0,
        "RankIC": ric_mean,
        "RankIC_std": ric_std,
        "RankICIR": float(ric_mean / ric_std) if ric_std > 0 else 0.0,
        "positive_rankic_rate": float(np.nanmean(ric_arr > 0.0)),
    }
    return summary, daily_df
