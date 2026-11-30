"""Stage 2 统一动态因子收益预测模型（PRISMVQModel）。

将论文公式 (1) 与 (22) 封装为高度可审计、可扩展的统一预测框架：
    y_hat_i = alpha_i + beta_{p,i}^T f_p + beta_{l,i}^T f_{l,i}

通过 `variant` 参数在一个类内清晰切换全部主模型与消融变体（确保控制变量绝对一致）：
- "full"          : 完整 PRISM-VQ（冻结 VQ-VAE + JKP 先验 + 结构条件 MoE + 双向 RoPE）
- "wo_prior"      : 移除先验因子项（与完整模型使用相同 softcap_log1p 与严格冻结码本）
- "wo_moe"        : 移除稀疏 MoE，用单前馈网络替代
- "wo_stage1"     : 移除整个 Stage 1，用原始特征时间均值线性投影替代 z_q（对标论文 w/o Codebook）
- "autoregressive": 将双向时间注意力替换为严格因果掩码自回归 Transformer
- "continuous_ae" : 加载 Continuous-AE (use_vq=False) 预训练权重，精准剥离离散量化瓶颈的净增益

安全保障：
1. 强制覆写 `train(mode=True)`：无论处于哪个变体，已冻结的 Stage 1 子模块永远锁定在 `eval()` 模式，
   彻底杜绝官方 3 个消融脚本在 Stage 2 训练中静默覆写码本权重的严重缺陷；
2. 显式支持 `precomputed_z_q`：在训练循环中允许传入离线预提取的冻结 Stage 1 表征（数学等价误差为 0），
   大幅提升多 Seed 实验在 Apple M4 上的训练效率；
3. 显式输出因子收益拆解项 `(alpha, prior_contrib, latent_contrib)` 与 MoE 门控矩阵 `moe_gates`，
   支撑 Phase 6 因子归因与专家分化检验。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from .config import PRISMVQConfig
from .primitives import RankMSELoss, softcap_log1p
from .stage1_spatial import SpatialRepresentationModel
from .temporal_moe import DynamicLoadingGenerator

ModelVariant = Literal[
    "full",
    "wo_prior",
    "wo_moe",
    "wo_stage1",
    "autoregressive",
    "continuous_ae",
]

VALID_VARIANTS: tuple[str, ...] = (
    "full",
    "wo_prior",
    "wo_moe",
    "wo_stage1",
    "autoregressive",
    "continuous_ae",
)


@dataclass
class Stage2Output:
    """Stage 2 前向结构化输出，支持直接进行因子收益分解与 MoE 诊断。"""

    y_pred: torch.Tensor                  # 最终横截面预测得分，形状 (N_t,)
    alpha: torch.Tensor                   # 个股特质截距项，形状 (N_t,)
    prior_contrib: torch.Tensor           # 先验因子贡献 beta_p^T f_p，形状 (N_t,)
    latent_contrib: torch.Tensor          # 潜因子贡献 beta_l^T f_l，形状 (N_t,)
    beta_p: torch.Tensor                  # 动态先验因子载荷，形状 (N_t, P)
    beta_l: torch.Tensor                  # 动态潜因子载荷，形状 (N_t, d_s)
    z_latent: torch.Tensor                # 使用的跨股票潜表示，形状 (N_t, d_s)
    aux_loss: torch.Tensor                # 经 softcap_log1p 约束后的辅助正则标量
    moe_gates: torch.Tensor | None        # MoE 专家门控权重 (N_t, M_e)（w/o MoE 为 None）


class LatentFactorHead(nn.Module):
    """潜因子值映射头 psi_factor(z_q)（对应论文公式 5 & 22）。"""

    def __init__(self, embed_dim: int):
        super().__init__()
        # 两层 MLP + LayerNorm + GELU，将离散码字映射为潜因子取值 f_{l,i} ∈ R^{d_s}
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, z_latent: torch.Tensor) -> torch.Tensor:
        """输入 (N_t, d_s) -> 输出潜因子值 (N_t, d_s)。"""
        return self.net(z_latent)


class PRISMVQModel(nn.Module):
    """PRISM-VQ Stage 2 动态因子收益预测模型（统一封装主模型与全部消融/对照变体）。"""

    def __init__(
        self,
        cfg: PRISMVQConfig,
        variant: ModelVariant = "full",
        stage1_state_dict: dict[str, torch.Tensor] | None = None,
    ):
        super().__init__()
        if variant not in VALID_VARIANTS:
            raise ValueError(f"未知模型变体 {variant!r}，可选: {VALID_VARIANTS}")

        self.cfg = cfg
        self.variant: ModelVariant = variant
        d_cfg = cfg.data
        s1_cfg = cfg.stage1
        s2_cfg = cfg.stage2

        # 根据变体确定核心结构开关
        self.uses_stage1: bool = variant != "wo_stage1"
        self.uses_vq: bool = variant not in {"wo_stage1", "continuous_ae"}
        self.use_prior: bool = (variant != "wo_prior") and s2_cfg.use_prior
        self.use_moe: bool = variant != "wo_moe"
        self.is_causal: bool = variant == "autoregressive"

        # 1. Stage 1 冻结编码子网（或 w/o Stage 1 下的轻量均值线性投影）
        if self.uses_stage1:
            # 实例化完整 Stage 1 模型结构（用于加载预训练权重并冻结）
            stage1_full = SpatialRepresentationModel(cfg, use_vq=self.uses_vq)
            if stage1_state_dict is not None:
                # 严格匹配加载 Stage 1 检查点参数，防止漏载或错载
                stage1_full.load_state_dict(stage1_state_dict, strict=True)
            # 仅保留 Stage 2 推理所需的编码前缀（释放解码器与辅助预测头显存）
            self.revin = stage1_full.revin
            self.spatial_encoder = stage1_full.spatial_encoder
            self.quantizer = stage1_full.quantizer
            # 立即冻结全部 Stage 1 权重并切换至 eval() 模式
            self._freeze_stage1()
            self.raw_feat_proj: nn.Module | None = None
        else:
            # w/o Stage 1 消融：无预训练编码器与码本，直接对 20 日特征取均值后线性投影
            self.revin = None
            self.spatial_encoder = None
            self.quantizer = None
            self.raw_feat_proj = nn.Linear(d_cfg.num_features, s1_cfg.vq_embed_dim)

        # 2. 先验因子归一化层（仅在启用先验时参与预测）
        self.prior_norm = nn.LayerNorm(d_cfg.num_prior_factors)
        # 3. 动态因子载荷生成器（DLinear + RoPE Transformer + HyperFusion/MoE）
        self.loading_generator = DynamicLoadingGenerator(
            cfg=cfg,
            use_moe=self.use_moe,
            is_causal=self.is_causal,
        )
        # 4. 潜因子取值映射头 psi_factor(z_q)
        self.latent_value_head = LatentFactorHead(embed_dim=s1_cfg.vq_embed_dim)

        # 5. 损失函数与辅助正则超参数
        self.main_loss_fn = RankMSELoss(alpha=s2_cfg.rank_loss_alpha)
        self.aux_weight = s2_cfg.aux_weight
        self.aux_softcap = s2_cfg.aux_softcap
        self.target_index = d_cfg.target_day - 1  # target_day=5 -> 索引 4

    def _freeze_stage1(self) -> None:
        """冻结全部 Stage 1 参数梯度并锁定在 eval() 模式。"""
        for mod in (self.revin, self.spatial_encoder, self.quantizer):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = False
                mod.eval()

    def train(self, mode: bool = True) -> PRISMVQModel:
        """覆写 nn.Module.train()，强制防止 Stage 1（尤其是量化器 EMA 原地更新）被切回训练态。"""
        super().train(mode)
        # 无论父模块切到 train 还是 eval，冻结的 Stage 1 子模块必须永久保持 eval()
        if self.uses_stage1:
            for mod in (self.revin, self.spatial_encoder, self.quantizer):
                if mod is not None:
                    mod.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        """仅返回 Stage 2 可训练参数列表，供优化器与梯度裁剪使用。"""
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def extract_stage1_latent(self, feature: torch.Tensor) -> torch.Tensor:
        """无梯度提取冻结 Stage 1 输出表征 z_latent (N_t, d_s)，可用于离线缓存加速。"""
        if not self.uses_stage1:
            raise RuntimeError("wo_stage1 变体不包含冻结 Stage 1 模块，不可调用本方法")
        assert self.revin is not None and self.spatial_encoder is not None
        # 运行与 Stage 1 完全一致的归一化 + 跨股票编码
        x_norm, _, _ = self.revin.normalize(feature)
        h_batch = self.spatial_encoder(x_norm)
        if self.quantizer is not None:
            # 确认量化器严禁处于训练态（防御式编程断言）
            if self.quantizer.training:
                raise RuntimeError("严重异常：Stage 2 中检测到 VectorQuantizer 处于 training=True！")
            z_q, _, _, _, _ = self.quantizer(h_batch)
            return z_q.detach()
        # Continuous-AE 对照版直接输出连续跨股票嵌入
        return h_batch.detach()

    def forward(
        self,
        feature: torch.Tensor,
        prior_factor: torch.Tensor,
        precomputed_z_q: torch.Tensor | None = None,
    ) -> Stage2Output:
        """执行 Stage 2 动态因子前向推理。

        参数：
            feature        : 当日全市场 20 日特征张量，形状 (N_t, T, C)
            prior_factor   : 当日 13 维 JKP 先验因子，形状 (N_t, P)
            precomputed_z_q: 可选，离线预提取的冻结 Stage 1 表征 (N_t, d_s)（跳过重复前向计算）
        """
        # 第 1 步：获取跨股票潜表示 z_latent ∈ R^{N_t × d_s}
        if self.uses_stage1:
            if precomputed_z_q is not None:
                # 使用预缓存的冻结表征并确保切断梯度
                z_latent = precomputed_z_q.detach()
            else:
                z_latent = self.extract_stage1_latent(feature)
        else:
            # w/o Stage 1 变体：对输入特征沿时间维求均值后经可训练线性层投影
            assert self.raw_feat_proj is not None
            z_latent = self.raw_feat_proj(feature.mean(dim=1))

        # 第 2 步：由时间序列与结构码生成动态载荷 (alpha, beta_p, beta_l) 与原始辅助正则
        alpha, beta_p, beta_l, aux_raw, moe_gates = self.loading_generator(feature, z_latent)

        # 第 3 步：计算潜因子取值 f_l 与先验因子贡献项 / 潜因子贡献项
        f_latent = self.latent_value_head(z_latent)                     # (N_t, d_s)
        latent_contrib = (beta_l * f_latent).sum(dim=1)                 # (N_t,)

        if self.use_prior:
            f_prior_normed = self.prior_norm(prior_factor)              # (N_t, P)
            prior_contrib = (beta_p * f_prior_normed).sum(dim=1)        # (N_t,)
        else:
            # w/o Prior 变体显式将先验贡献置零（严格剥离先验因子信息）
            prior_contrib = torch.zeros_like(alpha)

        # 第 4 步：按动态因子模型公式汇总预测得分 y_hat = alpha + beta_p^T f_p + beta_l^T f_l
        y_pred = alpha + prior_contrib + latent_contrib

        # 第 5 步：对辅助损失施加统一的平滑软上限 softcap_log1p（所有变体一致）
        aux_loss = softcap_log1p(aux_raw, self.aux_softcap)

        return Stage2Output(
            y_pred=y_pred,
            alpha=alpha,
            prior_contrib=prior_contrib,
            latent_contrib=latent_contrib,
            beta_p=beta_p,
            beta_l=beta_l,
            z_latent=z_latent,
            aux_loss=aux_loss,
            moe_gates=moe_gates,
        )

    def compute_loss(
        self, out: Stage2Output, target_ret: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算 Stage 2 总优化损失 = 主预测损失 + aux_weight * aux_loss。"""
        main_loss = self.main_loss_fn(out.y_pred, target_ret)
        total_loss = main_loss + self.aux_weight * out.aux_loss
        return total_loss, main_loss, out.aux_loss
