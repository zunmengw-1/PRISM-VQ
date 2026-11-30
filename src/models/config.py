"""PRISM-VQ 模型与训练配置数据结构。

提供类型安全、带默认值的配置类，支持直接从 YAML 文件加载与局部字段覆写，
确保所有实验（主模型、消融变体、去混淆对照）均可由同一套配置精确复现。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml

# 独立仓库根目录（即包含 configs/、src/、results/、figures/ 的目录）
REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_repo_path(path_like: str | Path) -> Path:
    """将配置中的相对路径解析为仓库根目录下的绝对路径；绝对路径直接返回。"""
    p = Path(path_like).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


def resolve_qlib_provider(explicit: str | Path | None = None) -> Path:
    """按优先级自动解析本地 Qlib 日频行情目录，避免在仓库中硬编码个人路径。"""
    candidates: list[Path] = []
    if explicit and str(explicit).strip():
        candidates.append(Path(explicit).expanduser())
    env_dir = os.environ.get("QLIB_CN_DATA_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend(
        [
            REPO_ROOT / "data/qlib_cn_day",
            REPO_ROOT.parent / "data/qlib_cn_day",
            REPO_ROOT.parent.parent / "data/qlib_cn_day",
            Path.home() / ".qlib/qlib_data/cn_data",
        ]
    )
    for c in candidates:
        if c.exists():
            return c
    return candidates[-1]


def resolve_jkp_csv(explicit: str | Path | None = None) -> Path:
    """按优先级自动解析 JKP 中国市场 13 主题因子日频 CSV 路径。"""
    fname = "[chn]_[all_themes]_[daily]_[vw_cap].csv"
    candidates: list[Path] = []
    if explicit and str(explicit).strip():
        candidates.append(Path(explicit).expanduser())
    env_csv = os.environ.get("JKP_CHINA_CSV", "").strip()
    if env_csv:
        candidates.append(Path(env_csv).expanduser())
    candidates.extend(
        [
            REPO_ROOT / "data" / fname,
            REPO_ROOT.parent / "official/dataset/data" / fname,
            REPO_ROOT.parent / "data" / fname,
        ]
    )
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


@dataclass
class DataConfig:
    """数据维度与路径配置。"""

    universe: str = "csi300"                          # 股票池名称
    cache_dir: str = "cache/csi300_2009_2025"         # 相对仓库根目录的面板缓存路径
    qlib_provider: str = ""                           # 留空时由 resolve_qlib_provider 自动解析
    num_features: int = 158                                        # Alpha158 特征数 C
    num_prior_factors: int = 13                                    # JKP 先验因子数 P
    seq_len: int = 20                                              # 历史回看天数 T
    num_horizons: int = 10                                         # 辅助多步收益个数
    target_day: int = 5                                            # 主预测目标步长（1-based，5 对应索引 4）
    use_purged_split: bool = True                                  # 是否剔除训练/验证边界 10 日重叠标签


@dataclass
class Stage1Config:
    """Stage 1 空间离散表征学习（VQ-VAE / Continuous-AE）超参数。"""

    hidden_size: int = 128                 # 个股时序 GRU 隐藏维度 H
    vq_embed_dim: int = 128                # 跨股票嵌入与码本向量维度 d_s
    num_embed: int = 512                   # 码本词条总数 K
    encoder_num_heads: int = 2             # 跨股票自注意力头数
    encoder_num_layers: int = 1            # 跨股票 Transformer 编码层数
    commit_weight: float = 0.25            # VQ 承诺损失系数 beta / lambda_commit
    ema_decay: float = 0.99                # 码字平均使用率滑动衰减系数
    distance: str = "l2"                   # 码本量化距离度量：'l2' 或 'cos'
    anchor: str = "probrandom"             # 死码动态锚点重采样策略
    contras_loss: bool = True              # 是否开启码本对比正则项
    contras_temp: float = 0.07             # 对比损失温度 tau
    decoder_initial_t: int = 5             # 解码器起始时间长度 T0（上采样 2^2 倍至 20）
    decoder_hidden_channels: int = 128     # 解码器隐藏卷积通道数
    pred_num_gru_layers: int = 1           # 辅助多步收益预测 GRU 层数
    pred_dropout: float = 0.1              # 辅助预测器 Dropout
    pred_weight: float = 1e-4              # 辅助多步收益预测损失权重 lambda_pred


@dataclass
class Stage2Config:
    """Stage 2 结构条件动态因子载荷预测器超参数。"""

    d_model: int = 64                      # 时间编码器特征维度 d_t
    dim_feedforward: int = 128             # 时间 Transformer FFN 隐藏维度
    num_heads: int = 2                     # 时间自注意力头数
    num_layers: int = 1                    # 时间 Transformer 层数
    dropout: float = 0.1                   # 通用 Dropout 比率
    dlinear_kernel_size: int = 3           # DLinear 移动平均分解窗口大小
    dlinear_individual: bool = False       # 是否分通道独立线性映射
    n_experts: int = 2                     # MoE 专家数量 M_e
    top_k: int = 1                         # MoE 稀疏激活专家数 k
    moe_hidden: int = 64                   # 单个 MoE 专家输出维度
    aux_weight: float = 0.01               # MoE 负载均衡 + 载荷 L2 正则总权重
    aux_softcap: float = 3.0               # softcap_log1p 软上限阈值 c
    rank_loss_alpha: float = 0.0           # 成对排序惩罚权重（0 表示纯 MSE）
    use_prior: bool = True                 # 收益预测公式是否包含 JKP 先验因子项


@dataclass
class TrainingConfig:
    """训练调度与优化器超参数。"""

    device: str = "mps"                                            # 首选计算设备
    stage1_seed: int = 42                                          # Stage 1 固定随机种子
    stage2_seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])  # Stage 2 多随机种子
    learning_rate: float = 1e-4                                    # AdamW 初始学习率
    weight_decay_stage1: float = 1e-2                              # Stage 1 权重衰减
    weight_decay_stage2: float = 1e-5                              # Stage 2 权重衰减
    stage1_max_epochs: int = 50                                    # Stage 1 最大轮数
    stage2_max_epochs: int = 50                                    # Stage 2 最大轮数
    early_stop_patience: int = 15                                  # 早停耐心值
    early_stop_min_delta: float = 1e-5                             # 早停最小改善幅度
    grad_clip_norm: float = 1.0                                    # 梯度裁剪范数上限
    warmup_ratio: float = 0.05                                     # Stage 2 线性预热比例


@dataclass
class PRISMVQConfig:
    """PRISM-VQ 全链路顶层配置容器。"""

    data: DataConfig = field(default_factory=DataConfig)
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PRISMVQConfig:
        """从 YAML 配置文件解析并构造类型安全的配置实例。"""
        # 读取 YAML 文件文本并反序列化为字典
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        # 将四个子节分别映射到对应的数据类
        return cls(
            data=DataConfig(**raw.get("data", {})),
            stage1=Stage1Config(**raw.get("stage1", {})),
            stage2=Stage2Config(**raw.get("stage2", {})),
            training=TrainingConfig(**raw.get("training", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        """转换为纯 Python 字典，便于实验元数据序列化存档。"""
        return asdict(self)
