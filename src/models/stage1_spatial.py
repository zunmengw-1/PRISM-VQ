"""Stage 1 空间表征学习模块：SpatialVQVAE（完整版）与 Continuous-AE（去离散量化对照）。

对应论文第 4.2 节，完整数据流如下：
1. 输入单日全市场特征 X ∈ R^{N_t × T × C} 与 JKP 先验因子 f_p ∈ R^{N_t × P}；
2. RevIN 对每只股票 20 日窗口做实例归一化，去除局部均值与波动率非平稳漂移；
3. StockTemporalGRU 将每只股票的 (T, C) 序列压缩为时间摘要向量 h_i ∈ R^{H}；
4. CrossAssetTransformer（显式 Pre-RMSNorm 自注意力）在 N_t 只股票之间做跨资产信息聚合，
   得到蕴含横截面相对结构的连续嵌入 z_i ∈ R^{d_s}；
5. 分支开关（用于严格去混淆对照）：
   - use_vq=True （PRISM-VQ 标准版）：经 VectorQuantizer 映射至离散原型码字 z_{q,i} ∈ Z；
   - use_vq=False（Continuous-AE 对照版）：跳过离散量化，直接使用连续嵌入 z_i；
6. 双辅助自监督/弱监督正则解码器：
   - ReconstructionDecoder：以 JKP 先验做 FiLM 调制，通过 1D PixelShuffle 上采样重构输入特征；
   - MultiHorizonReturnGRU：自回归预测未来 1–10 日收益，引导码字保留前瞻盈利信号。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PRISMVQConfig
from .primitives import RMSNorm, RevIN
from .quantizer import VectorQuantizer


@dataclass
class Stage1Output:
    """Stage 1 前向传播结构化输出，便于训练日志、码本监控与测试断言。"""

    recon_loss: torch.Tensor       # 特征重构均方误差 L_recon（标量）
    vq_loss: torch.Tensor          # 量化 + 对比正则损失 L_VQ + L_contra（Continuous-AE 为 0）
    pred_loss: torch.Tensor        # 多步远期收益辅助预测损失 L_pred（标量）
    total_loss: torch.Tensor       # Stage 1 总优化目标 L_spatial（标量）
    z_continuous: torch.Tensor     # 量化前的连续跨股票嵌入，形状 (N_t, d_s)
    z_latent: torch.Tensor         # 输出给下游的潜表示（VQ 版为离散码 z_q，AE 版为连续 z），形状 (N_t, d_s)
    perplexity: torch.Tensor       # 码本困惑度（AE 版为 0）
    code_indices: torch.Tensor     # 码字索引 (N_t,) int64（AE 版为全 -1）
    future_pred: torch.Tensor      # 辅助多步收益预测值，形状 (N_t, H_pred)


class StockTemporalGRU(nn.Module):
    """个股单资产时序编码器（对应论文公式 7）：Linear -> LayerNorm -> LeakyReLU -> GRU。"""

    def __init__(self, num_features: int, hidden_size: int):
        super().__init__()
        # 通道特征线性混合层，保持特征维 C 不变
        self.proj = nn.Linear(num_features, num_features)
        # 通道维层归一化，稳定不同技术指标间的尺度差异
        self.norm = nn.LayerNorm(num_features)
        # 负半轴保留小斜率的 LeakyReLU 激活
        self.act = nn.LeakyReLU()
        # 单层单向 GRU，提取 20 日窗口的个股时序状态摘要
        self.gru = nn.GRU(input_size=num_features, hidden_size=hidden_size, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将 (N_t, T, C) 压缩为末时刻个股隐状态 (N_t, hidden_size)。"""
        # 逐时间步施加特征线性映射、层归一化与非线性激活
        h = self.act(self.norm(self.proj(x)))  # (N_t, T, C)
        # 取 GRU 最后一个时间步的隐状态 h_n，形状 (1, N_t, H) -> (N_t, H)
        _, h_n = self.gru(h)
        return h_n.squeeze(0)


class PreRMSNormCrossAssetBlock(nn.Module):
    """显式实现的 Pre-RMSNorm 跨股票自注意力编码块。

    重要工程说明：
    不采用对 nn.TransformerEncoderLayer 猴子补丁替换 norm1/norm2 的写法，
    从而在 CPU / MPS / CUDA 上彻底杜绝 PyTorch MHA C++ fast-path 在 eval()+no_grad()
    阶段静默用 LayerNorm 替代 RMSNorm 的隐蔽框架缺陷。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        # 自注意力子层前置 RMSNorm
        self.norm1 = RMSNorm(embed_dim)
        # 跨股票多头自注意力层（沿 N_t 股票维计算市场横截面关联）
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        # 自注意力残差 Dropout
        self.drop_attn = nn.Dropout(dropout)

        # 前馈网络子层前置 RMSNorm
        self.norm2 = RMSNorm(embed_dim)
        # 两层 GELU 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入/输出形状均为 (1, N_t, embed_dim)，其中 N_t 为当日全市场成分股数。"""
        # 子层 1：Pre-RMSNorm -> 跨股票全连接自注意力 -> 残差连接
        x_norm = self.norm1(x)
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.drop_attn(attn_out)
        # 子层 2：Pre-RMSNorm -> FFN -> 残差连接
        x = x + self.ffn(self.norm2(x))
        return x


class CrossAssetTransformer(nn.Module):
    """跨股票 Transformer 编码器（对应论文公式 8），将单股表示升级为全市场横截面结构表示。"""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        d_out: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        # 堆叠 num_layers 层显式 Pre-RMSNorm 跨股票编码块
        self.layers = nn.ModuleList(
            [
                PreRMSNormCrossAssetBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        # 输出投影 MLP：将跨股票特征映射至量化潜空间维度 d_out
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, d_out),
        )

    def forward(self, stock_summaries: torch.Tensor) -> torch.Tensor:
        """将 (N_t, embed_dim) 跨股票交互编码为 (N_t, d_out)。"""
        # 扩展批次维 1，把当日 N_t 只股票视为长度为 N_t 的集合序列，形状 (1, N_t, embed_dim)
        x = stock_summaries.unsqueeze(0)
        # 依次通过各跨股票自注意力块
        for layer in self.layers:
            x = layer(x)
        # 去掉批次维并投影到潜因子空间，形状 (N_t, d_out)
        return self.out_proj(x.squeeze(0))


class SpatialEncoder(nn.Module):
    """Stage 1 空间编码器：串联 StockTemporalGRU 与 CrossAssetTransformer。"""

    def __init__(
        self,
        num_features: int,
        gru_hidden_size: int,
        num_heads: int,
        num_layers: int,
        embed_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        # 第一步：个股时序摘要提取
        self.temporal_gru = StockTemporalGRU(num_features=num_features, hidden_size=gru_hidden_size)
        # 第二步：横截面跨资产交互建模
        self.cross_asset = CrossAssetTransformer(
            embed_dim=gru_hidden_size,
            num_heads=num_heads,
            num_layers=num_layers,
            d_out=embed_dim,
            dropout=dropout,
        )

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        """输入归一化特征 (N_t, T, C)，输出跨股票连续嵌入 (N_t, d_s)。"""
        h_stock = self.temporal_gru(x_norm)   # (N_t, H)
        return self.cross_asset(h_stock)      # (N_t, d_s)


class PixelShuffle1D(nn.Module):
    """一维子像素上采样层：将通道维折叠到时间维，实现无棋盘效应的时间分辨率翻倍。"""

    def __init__(self, upscale_factor: int = 2):
        super().__init__()
        if upscale_factor < 2:
            raise ValueError(f"上采样倍率必须 >= 2，收到 {upscale_factor}")
        self.r = upscale_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (N_t, C*r, T) -> 输出 (N_t, C, T*r)。"""
        n_t, c_r, t_len = x.shape
        if c_r % self.r != 0:
            raise RuntimeError(f"通道数 {c_r} 无法被上采样倍率 {self.r} 整除")
        c = c_r // self.r
        # 拆分通道维为 (C, r)，再把 r 维交错展开到时间维
        return x.view(n_t, c, self.r, t_len).permute(0, 1, 3, 2).reshape(n_t, c, t_len * self.r)


class FiLM1D(nn.Module):
    """一维特征线性调制（Feature-wise Linear Modulation），用 JKP 先验因子调制解码特征。"""

    def __init__(self, cond_dim: int, num_channels: int):
        super().__init__()
        # 条件映射网络将先验因子映射到缩放偏移 (gamma, beta)
        hidden = max(32, cond_dim * 2)
        self.to_gamma_beta = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_channels * 2),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """使用条件 cond (N_t, P) 调制卷积特征 x (N_t, C, T)。"""
        # 生成每个通道的残差式缩放 gamma 与偏移 beta，形状各为 (N_t, C)
        gamma, beta = self.to_gamma_beta(cond).chunk(2, dim=-1)
        # 扩展时间维后执行残差式 FiLM 调制：x * (1 + gamma) + beta
        return x * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)


class ReconstructionDecoder(nn.Module):
    """带 JKP 先验 FiLM 调制的 1D 上采样特征重构解码器（对应论文公式 12）。"""

    def __init__(
        self,
        latent_dim: int,
        prior_dim: int,
        output_t: int = 20,
        output_c: int = 158,
        initial_t: int = 5,
        hidden_channels: int = 128,
    ):
        super().__init__()
        # 校验时间维度上采样倍率必须是 2 的整数次幂（5 -> 10 -> 20，共 2 级）
        ratio = output_t / initial_t
        if not (ratio.is_integer() and math.log2(ratio).is_integer()):
            raise ValueError(f"要求 initial_t * 2^k == output_t，当前 {initial_t} -> {output_t}")
        self.num_blocks = int(math.log2(ratio))
        self.hidden_channels = hidden_channels
        self.initial_t = initial_t

        # 初始全连接层：将潜向量 (N_t, d_s) 展开为初始时间网格 (N_t, H, T0)
        self.fc_in = nn.Sequential(
            nn.Linear(latent_dim, hidden_channels * initial_t),
            nn.GELU(),
        )

        # 构建多级上采样块：Conv(H->2H) -> PixelShuffle(2x) -> Conv(H->H) -> FiLM(prior) + ResidualSkip
        self.conv_expand = nn.ModuleList()
        self.shuffles = nn.ModuleList()
        self.conv_refine = nn.ModuleList()
        self.films = nn.ModuleList()
        self.skips = nn.ModuleList()
        for _ in range(self.num_blocks):
            self.conv_expand.append(nn.Conv1d(hidden_channels, hidden_channels * 2, kernel_size=3, padding=1))
            self.shuffles.append(PixelShuffle1D(upscale_factor=2))
            self.conv_refine.append(nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1))
            self.films.append(FiLM1D(cond_dim=prior_dim, num_channels=hidden_channels))
            self.skips.append(nn.ConvTranspose1d(hidden_channels, hidden_channels, kernel_size=4, stride=2, padding=1))

        # 1x1 卷积将隐藏通道映射回原始特征维度 C=158
        self.conv_out = nn.Conv1d(hidden_channels, output_c, kernel_size=1)

    def forward(self, z_latent: torch.Tensor, prior_normed: torch.Tensor) -> torch.Tensor:
        """由潜表示 (N_t, d_s) 与归一化先验 (N_t, P) 重构特征序列 (N_t, T, C)。"""
        n_t = z_latent.size(0)
        # 展开为初始特征图，形状 (N_t, H, T0)
        x = self.fc_in(z_latent).view(n_t, self.hidden_channels, self.initial_t)
        # 逐级 2 倍时间上采样并注入先验条件
        for k in range(self.num_blocks):
            residual = x
            x = F.gelu(self.conv_expand[k](x))        # (N_t, 2H, T_k)
            x = self.shuffles[k](x)                   # (N_t, H, 2*T_k)
            x = F.gelu(self.conv_refine[k](x))        # (N_t, H, 2*T_k)
            x = self.films[k](x, prior_normed)        # 先验条件 FiLM 调制
            x = x + self.skips[k](residual)           # 残差跳连融合上一分辨率信息
        # 输出投影并转置为 (N_t, T, C)
        return self.conv_out(x).permute(0, 2, 1)


class MultiHorizonReturnGRU(nn.Module):
    """多步远期收益辅助预测器（对应论文公式 13），引导离散码保留前瞻横截面排序信号。"""

    def __init__(
        self,
        latent_dim: int,
        prior_dim: int,
        hidden_dim: int,
        num_horizons: int = 10,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_horizons = num_horizons
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 由 [z_latent, f_prior] 生成 GRU 初始隐状态 h_0
        self.init_mlp = nn.Sequential(
            nn.Linear(latent_dim + prior_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim * num_layers),
            nn.Tanh(),  # Tanh 有界约束，防止初始隐状态幅值过大
        )
        # 自回归单步输出 GRU
        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        # 每步隐状态映射为标量远期收益预测
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        # 可学习解码起始 token，形状 (1, 1, 1)
        self.start_token = nn.Parameter(torch.randn(1, 1, 1) * 0.1)

    def forward(self, z_latent: torch.Tensor, prior_normed: torch.Tensor) -> torch.Tensor:
        """自回归预测未来 num_horizons 步收益，输出形状 (N_t, num_horizons)。"""
        n_t = z_latent.size(0)
        # 拼接潜向量与先验因子生成初始隐状态，形状 (num_layers, N_t, hidden_dim)
        h_0 = self.init_mlp(torch.cat([z_latent, prior_normed], dim=-1))
        hidden = h_0.view(n_t, self.num_layers, self.hidden_dim).transpose(0, 1).contiguous()
        # 以起始 token 作为第 1 步输入，逐步自回归展开 10 步
        cur_in = self.start_token.expand(n_t, 1, 1)
        preds = []
        for _ in range(self.num_horizons):
            gru_out, hidden = self.gru(cur_in, hidden)     # gru_out: (N_t, 1, hidden_dim)
            step_pred = self.out_mlp(gru_out.squeeze(1))   # (N_t, 1)
            preds.append(step_pred)
            cur_in = step_pred.unsqueeze(1)                # 将本步预测作为下一步输入
        # 堆叠全部步长并压缩末维，得到 (N_t, num_horizons)
        return torch.cat(preds, dim=1)


class SpatialRepresentationModel(nn.Module):
    """Stage 1 统一空间表征模型。

    通过 `use_vq` 开关支持两种严格控制变量模式：
    - `use_vq=True` ：PRISM-VQ 标准 Stage 1（含离散码本与对比正则）
    - `use_vq=False`：Continuous-AE 去混淆对照（完全相同的编解码器与辅助任务，仅去除离散量化）
    """

    def __init__(self, cfg: PRISMVQConfig, use_vq: bool = True):
        super().__init__()
        self.cfg = cfg
        self.use_vq = use_vq
        d_cfg = cfg.data
        s1_cfg = cfg.stage1

        # 1. 可逆实例归一化层（消除个股局部水平与波动漂移）
        self.revin = RevIN(num_features=d_cfg.num_features)
        # 2. 先验因子层归一化（稳定 13 个 JKP 主题因子的条件注入尺度）
        self.prior_norm = nn.LayerNorm(d_cfg.num_prior_factors)
        # 3. 跨股票空间编码器（GRU + 显式 Pre-RMSNorm Cross-Asset Transformer）
        self.spatial_encoder = SpatialEncoder(
            num_features=d_cfg.num_features,
            gru_hidden_size=s1_cfg.hidden_size,
            num_heads=s1_cfg.encoder_num_heads,
            num_layers=s1_cfg.encoder_num_layers,
            embed_dim=s1_cfg.vq_embed_dim,
        )
        # 4. 可选离散向量量化器（Continuous-AE 模式为 None）
        self.quantizer: VectorQuantizer | None = (
            VectorQuantizer(
                num_embed=s1_cfg.num_embed,
                embed_dim=s1_cfg.vq_embed_dim,
                commit_weight=s1_cfg.commit_weight,
                distance=s1_cfg.distance,
                anchor=s1_cfg.anchor,
                ema_decay=s1_cfg.ema_decay,
                contras_loss=s1_cfg.contras_loss,
                contras_temp=s1_cfg.contras_temp,
            )
            if use_vq
            else None
        )
        # 5. 先验条件 FiLM 重构解码器
        self.decoder = ReconstructionDecoder(
            latent_dim=s1_cfg.vq_embed_dim,
            prior_dim=d_cfg.num_prior_factors,
            output_t=d_cfg.seq_len,
            output_c=d_cfg.num_features,
            initial_t=s1_cfg.decoder_initial_t,
            hidden_channels=s1_cfg.decoder_hidden_channels,
        )
        # 6. 多步远期收益辅助预测头（可作为 FactorVQVAE 单阶段基线直接评估）
        self.return_predictor = MultiHorizonReturnGRU(
            latent_dim=s1_cfg.vq_embed_dim,
            prior_dim=d_cfg.num_prior_factors,
            hidden_dim=s1_cfg.vq_embed_dim,
            num_horizons=d_cfg.num_horizons,
            num_layers=s1_cfg.pred_num_gru_layers,
            dropout=s1_cfg.pred_dropout,
        )
        # 辅助收益损失权重 lambda_pred（默认 1e-4）
        self.pred_weight = s1_cfg.pred_weight

    @staticmethod
    def _masked_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """忽略 NaN 目标元素的均方误差，防止缺失值污染梯度。"""
        mask = torch.isfinite(target)
        return F.mse_loss(pred[mask], target[mask])

    def encode_latent(self, feature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """推理期辅助接口：仅运行编码+量化，返回 (z_latent, code_indices) 供 Stage 2 预缓存。"""
        # 对输入序列执行无状态 RevIN 归一化
        x_norm, _, _ = self.revin.normalize(feature)
        # 通过跨股票空间编码器得到连续嵌入 (N_t, d_s)
        h_batch = self.spatial_encoder(x_norm)
        if self.quantizer is not None:
            # 离散量化并返回码字向量与码字编号
            z_q, _, _, _, code_indices = self.quantizer(h_batch)
            return z_q, code_indices
        # Continuous-AE 模式直接返回连续嵌入与全 -1 占位编号
        dummy_idx = torch.full((h_batch.size(0),), -1, dtype=torch.long, device=h_batch.device)
        return h_batch, dummy_idx

    def forward(
        self,
        feature: torch.Tensor,
        prior_factor: torch.Tensor,
        future_returns: torch.Tensor,
    ) -> Stage1Output:
        """执行 Stage 1 完整前向计算与多任务损失汇总（对应论文公式 14）。

        参数：
            feature       : 当日全市场 20 日回看特征，形状 (N_t, T, C)
            prior_factor  : 当日 JKP 13 维先验因子，形状 (N_t, P)
            future_returns: 未来 1..10 日收益标签，形状 (N_t, 10)
        """
        # 1. 归一化先验因子并执行特征可逆实例归一化
        prior_normed = self.prior_norm(prior_factor)
        x_norm, mean, stdev = self.revin.normalize(feature)

        # 2. 跨股票空间编码，输出连续横截面嵌入 z ∈ R^{N_t × d_s}
        z_cont = self.spatial_encoder(x_norm)

        # 3. 根据模式决定是否通过离散向量量化瓶颈
        if self.quantizer is not None:
            z_latent, vq_loss, perplexity, _, code_indices = self.quantizer(z_cont)
        else:
            z_latent = z_cont
            vq_loss = torch.zeros((), device=feature.device, dtype=feature.dtype)
            perplexity = torch.zeros((), device=feature.device, dtype=feature.dtype)
            code_indices = torch.full((feature.size(0),), -1, dtype=torch.long, device=feature.device)

        # 4. 解码重构并经 RevIN 反归一化回到原始特征尺度
        recon_norm = self.decoder(z_latent, prior_normed)
        recon_feat = self.revin.denormalize(recon_norm, mean, stdev)
        recon_loss = self._masked_mse(recon_feat, feature)

        # 5. 多步远期收益辅助预测损失
        future_pred = self.return_predictor(z_latent, prior_normed)
        pred_loss = self._masked_mse(future_pred, future_returns)

        # 6. 汇总论文公式 (14) 多任务总损失
        total_loss = recon_loss + vq_loss + self.pred_weight * pred_loss

        return Stage1Output(
            recon_loss=recon_loss,
            vq_loss=vq_loss,
            pred_loss=pred_loss,
            total_loss=total_loss,
            z_continuous=z_cont,
            z_latent=z_latent,
            perplexity=perplexity,
            code_indices=code_indices,
            future_pred=future_pred,
        )
