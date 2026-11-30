"""Stage 2 时间上下文编码器与结构条件 MoE 动态载荷生成器。

对应论文第 4.3 节，包含以下已修复与优化的核心模块：
1. RotaryTemporalBlock & TemporalContextEncoder：
   - 将 Stage 1 离散码 z_q 作为前置结构 token（Structure Token）与 DLinear 投影序列拼接，
     经带旋转位置编码（RoPE）的 Transformer 编码得到个股动态时间表征 h_temp；
   - 支持 `is_causal=False`（标准双向）与 `is_causal=True`（Autoregressive 因果自回归消融）。
2. StructureConditionedMoE（修复官方 moe.py 两项缺陷 + 零同步 MPS 加速）：
   - 修复缺陷 A：在 softmax 之前对原始 logits 执行 Top-(k+1) 选取，确保 `_prob_in_top_k` 的
     正态 CDF 阈值比较处于同一未归一化 logit 量纲；
   - 修复缺陷 B：移除仅在训练态生效、推理态消失的冗余 `W_h` 旋转矩阵，确保训练/推理路由一致；
   - MPS 优化：采用无 GPU→CPU 同步停顿的向量化组合 `einsum('bm,bmh->bh', gates, expert_outs)`，
     与稀疏分发数学误差严格为 0.0，同时直接返回每只股票的门控权重矩阵 `gates` 供 RQ5 诊断。
3. HyperFusionWithMoE & HyperFusionNoMoE：
   - 由 h_temp 生成基准因子载荷，再由 MoE（或单网络）输出 FiLM (gamma, delta) 动态调制，
     输出时变特质截距 alpha、先验因子载荷 beta_p 与潜因子载荷 beta_l。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

from .config import PRISMVQConfig
from .primitives import DLinear, ResBlock, RotaryPE


class RotaryTemporalBlock(nn.Module):
    """内置 RoPE 旋转位置编码的 Transformer 编码/解码块（支持双向与因果掩码）。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        is_causal: bool = False,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) 必须能被 num_heads ({num_heads}) 整除")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        self.is_causal = is_causal

        # 每个注意力头内应用独立的 RoPE（按 head_dim 旋转，数学规范且天然支持多头）
        self.rope = RotaryPE(dim=self.head_dim)

        # Q / K / V 与输出线性投影层
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # 注意力与残差支路 Dropout
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop1 = nn.Dropout(dropout)
        self.resid_drop2 = nn.Dropout(dropout)

        # 两层前馈网络（ReLU 与官方 TemporalTransformer 一致）
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

        # Post-LayerNorm 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def _self_attention(self, x: torch.Tensor) -> torch.Tensor:
        """执行带 RoPE 的缩放点积多头自注意力，输入/输出形状 (N_t, L, d_model)。"""
        bsz, seq_len, _ = x.shape
        # 1. 线性投影并拆分为多头视图：(N_t, num_heads, L, head_dim)
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 2. 对查询与键施加 RoPE 旋转位置编码
        q = self.rope.apply_rotary(q)
        k = self.rope.apply_rotary(k)

        # 3. 计算缩放注意力分数矩阵，形状 (N_t, num_heads, L, L)
        scores = torch.matmul(q * self.scale, k.transpose(-2, -1))

        # 4. 自回归模式下施加严格上三角因果掩码（屏蔽一切未来时间步）
        if self.is_causal:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=scores.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))

        # 5. Softmax 归一化并加权聚合值向量
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(weights, v)
        # 6. 合并多头并输出投影回 (N_t, L, d_model)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入/输出形状均为 (N_t, L, d_model)。"""
        # 自注意力 + 残差 + Post-LayerNorm
        x = self.norm1(x + self.resid_drop1(self._self_attention(x)))
        # 前馈网络 + 残差 + Post-LayerNorm
        x = self.norm2(x + self.resid_drop2(self.ffn(x)))
        return x


class TemporalContextEncoder(nn.Module):
    """结构条件时间上下文编码器（对应论文公式 16）。

    将离散结构码 z_q 投影到 d_model 并前置为第 0 位 Structure Token，
    与时间特征序列拼接后送入 RoPE Transformer：
    - 双向模式（is_causal=False）：提取第 0 位 Structure Token 作为全窗口时间摘要；
    - 因果自回归模式（is_causal=True）：提取末位 Token（已因果融合 Structure Token 与全部历史步）。
    """

    def __init__(
        self,
        d_model: int,
        vq_embed_dim: int,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        is_causal: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.is_causal = is_causal
        # 将 Stage 1 嵌入维度 d_s (128) 投影到时间编码器维度 d_t (64)
        self.z_q_proj = nn.Linear(vq_embed_dim, d_model)
        # 堆叠 RoPE Transformer 层
        self.layers = nn.ModuleList(
            [
                RotaryTemporalBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    is_causal=is_causal,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, seq_feat: torch.Tensor, z_q: torch.Tensor) -> torch.Tensor:
        """输入时间特征 (N_t, T, d_model) 与离散码 (N_t, d_s)，输出摘要 (N_t, d_model)。"""
        # 投影离散码为前置 Structure Token，形状 (N_t, 1, d_model)
        struct_token = self.z_q_proj(z_q).unsqueeze(1)
        # 拼接序列为 [z_q; x_1, ..., x_T]，形状 (N_t, 1 + T, d_model)
        tokens = torch.cat([struct_token, seq_feat], dim=1)
        # 依次通过 RoPE Transformer 块
        for layer in self.layers:
            tokens = layer(tokens)
        # 因果模式取最后一个位置（汇聚全部前文），双向模式取第 0 位 Structure Token
        return tokens[:, -1, :] if self.is_causal else tokens[:, 0, :]


class ExpertMLP(nn.Module):
    """单个轻量级 MLP 专家网络（对应论文公式 20）：Linear -> GELU -> Linear。"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (N_t, input_dim) -> 输出 (N_t, output_dim)。"""
        return self.net(x)


class StructureConditionedMoE(nn.Module):
    """离散结构码门控稀疏混合专家层（对应论文公式 17–20 与 23）。

    关键修正与工程亮点：
    1. 随机噪声门控的 Top-(k+1) 阈值均在未归一化 logit 空间比较，彻底消除量纲错位；
    2. 训练与推理共用同一线性空间（移除原版仅训练生效的 W_h 矩阵），保证门控分布一致；
    3. 全程向量化加权合并（无 GPU→CPU 同步停顿），在 Apple M4 MPS 上显著提速且数学精确。
    """

    def __init__(
        self,
        gate_dim: int,
        expert_in_dim: int,
        expert_out_dim: int,
        num_experts: int = 2,
        top_k: int = 1,
        noise_epsilon: float = 1e-2,
    ):
        super().__init__()
        if not (1 <= top_k <= num_experts):
            raise ValueError(f"要求 1 <= top_k <= num_experts，收到 k={top_k}, M={num_experts}")
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_epsilon = noise_epsilon

        # 构建 M_e 个结构相同的轻量级专家网络
        self.experts = nn.ModuleList(
            [ExpertMLP(expert_in_dim, expert_in_dim, expert_out_dim) for _ in range(num_experts)]
        )
        # 离散码驱动的门控均值网络 phi_mu(z_q)
        self.gate_mean = nn.Sequential(
            nn.Linear(gate_dim, expert_out_dim),
            nn.GELU(),
            nn.Linear(expert_out_dim, num_experts),
        )
        # 离散码驱动的门控噪声标准差网络 phi_sigma(z_q)
        self.gate_noise = nn.Sequential(
            nn.Linear(gate_dim, expert_out_dim),
            nn.GELU(),
            nn.Linear(expert_out_dim, num_experts),
        )
        # 供标准正态 CDF 计算使用的设备无关常量缓冲区
        self.register_buffer("_zero", torch.tensor(0.0), persistent=False)
        self.register_buffer("_one", torch.tensor(1.0), persistent=False)

    @staticmethod
    def _cv_squared(x: torch.Tensor) -> torch.Tensor:
        """变异系数平方 Var(x) / (Mean(x)^2 + eps)，鼓励各专家负载均衡。"""
        if x.numel() <= 1:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        return x.float().var(unbiased=True) / (x.float().mean().pow(2) + 1e-10)

    def _prob_in_top_k(
        self,
        clean_logits: torch.Tensor,
        noisy_logits: torch.Tensor,
        noise_std: torch.Tensor,
        noisy_top_values: torch.Tensor,
    ) -> torch.Tensor:
        """计算每个样本落入各专家 Top-k 的可微期望概率（全部在原始 logit 量纲下比较）。"""
        # noisy_top_values 形状 (N_t, k+1)，降序排列
        # 若某专家当前已在 top-k，其门槛为第 k+1 名（索引 k）；否则门槛为第 k 名（索引 k-1）
        thresh_if_in = noisy_top_values[:, self.top_k : self.top_k + 1]        # (N_t, 1)
        thresh_if_out = noisy_top_values[:, self.top_k - 1 : self.top_k]       # (N_t, 1)
        is_in = noisy_logits > thresh_if_in                                     # (N_t, M_e)

        # 使用标准正态累积分布函数 Phi((mu - thresh) / sigma) 得到可微负载概率
        normal = Normal(self._zero, self._one)
        prob_if_in = normal.cdf((clean_logits - thresh_if_in) / noise_std)
        prob_if_out = normal.cdf((clean_logits - thresh_if_out) / noise_std)
        return torch.where(is_in, prob_if_in, prob_if_out)

    def _noisy_top_k_gating(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """根据离散结构码 z 计算稀疏 Top-k 门控权重 gates (N_t, M_e) 与负载 load (M_e,)。"""
        # 1. 计算确定性门控均值 logits，形状 (N_t, M_e)
        clean_logits = self.gate_mean(z)

        # 2. 训练态注入重参数化高斯噪声（对应论文公式 17–18），推理态采用确定性路由
        if self.training:
            noise_std = F.softplus(self.gate_noise(z)) + self.noise_epsilon
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_std
            routing_logits = noisy_logits
        else:
            noise_std = None
            noisy_logits = clean_logits
            routing_logits = clean_logits

        # 3. 在原始 logit 空间直接取 Top-(k+1) 供局部 softmax 与可微负载计算
        top_m = min(self.top_k + 1, self.num_experts)
        top_vals, top_idx = routing_logits.topk(top_m, dim=1)
        top_k_vals = top_vals[:, : self.top_k]     # (N_t, k)
        top_k_idx = top_idx[:, : self.top_k]       # (N_t, k)

        # 4. 仅在选中的 Top-k 专家内部执行局部 Softmax（严格对应论文公式 19）
        top_k_weights = F.softmax(top_k_vals, dim=1)  # 行和严格等于 1，非零项恰有 k 个
        gates = torch.zeros_like(routing_logits).scatter(1, top_k_idx, top_k_weights)

        # 5. 计算各专家期望负载（训练且稀疏路由时使用可微正态 CDF，否则直接统计激活计数）
        if self.training and self.top_k < self.num_experts and noise_std is not None:
            load = self._prob_in_top_k(clean_logits, noisy_logits, noise_std, top_vals).sum(dim=0)
        else:
            load = (gates > 0).sum(dim=0).to(dtype=gates.dtype)

        return gates, load

    def forward(
        self, x: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行结构条件稀疏专家混合。

        参数：
            x: 融合后的时间特征，形状 (N_t, expert_in_dim)
            z: 归一化的 Stage 1 离散结构码，形状 (N_t, gate_dim)
        返回：
            out         : 专家加权聚合输出，形状 (N_t, expert_out_dim)
            balance_loss: 负载均衡辅助损失，标量
            gates       : 每只股票的专家激活权重矩阵，形状 (N_t, M_e)（便于 RQ5 可解释性分析）
        """
        # 1. 计算稀疏门控权重与各专家负载
        gates, load = self._noisy_top_k_gating(z)
        # 2. Shazeer 负载均衡损失：同时均衡总门控权重（importance）与选中次数（load）
        importance = gates.sum(dim=0)
        balance_loss = self._cv_squared(importance) + self._cv_squared(load)
        # 3. 向量化并行计算全部专家输出并按门控加权求和（无 CPU 同步停顿，误差为 0）
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)  # (N_t, M_e, H_out)
        out = torch.einsum("bm,bmh->bh", gates, expert_outs)                # (N_t, H_out)
        return out, balance_loss, gates


class HyperFusionHead(nn.Module):
    """动态因子载荷融合头（支持启用 MoE 与 w/o MoE 单网络消融）。

    机制说明：
    - 先由时间特征 h 生成基准先验载荷 base_beta_p 与基准潜因子载荷 base_beta_l；
    - 再由融合表示（经 MoE 或单网络）产生 FiLM 参数 (gamma, delta) 对基准载荷进行动态调制，
      同时输出个股特质截距 alpha；
    - 附加因子载荷 L2 范数惩罚，防止高噪股票上产生极端杠杆载荷。
    """

    def __init__(
        self,
        d_h: int,
        d_z: int,
        num_prior: int,
        num_latent: int,
        hidden_size: int = 64,
        dropout: float = 0.1,
        use_moe: bool = True,
        num_experts: int = 2,
        top_k: int = 1,
    ):
        super().__init__()
        self.use_moe = use_moe
        self.norm_h = nn.LayerNorm(d_h)
        self.norm_z = nn.LayerNorm(d_z)

        # 将归一化后的时间表示 h 与结构码 z 拼接融合并压缩至 d_h
        self.input_proj = nn.Sequential(
            nn.Linear(d_h + d_z, d_h),
            ResBlock(dim=d_h, hidden=d_h * 2, dropout=dropout),
            nn.Linear(d_h, d_h),
        )

        # 若启用 MoE 则接入结构条件稀疏专家；否则使用同等输出维度的单分支非线性投影
        if use_moe:
            self.moe: StructureConditionedMoE | None = StructureConditionedMoE(
                gate_dim=d_z,
                expert_in_dim=d_h,
                expert_out_dim=hidden_size,
                num_experts=num_experts,
                top_k=top_k,
            )
            self.single_head: nn.Module | None = None
        else:
            self.moe = None
            self.single_head = nn.Sequential(nn.GELU(), nn.Linear(d_h, hidden_size))

        # 基准载荷投影头（仅依赖时间表示 h）
        self.base_beta_prior = nn.Linear(d_h, num_prior)
        self.base_beta_latent = nn.Linear(d_h, num_latent)

        # FiLM 调制参数投影头（输出 gamma 与 delta 拼接）
        self.film_prior = nn.Linear(hidden_size, num_prior * 2)
        self.film_latent = nn.Linear(hidden_size, num_latent * 2)

        # 特质截距 alpha 投影头
        self.alpha_head = nn.Linear(hidden_size, 1)

    def forward(
        self, h: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """输入时间表征 h (N_t, d_h) 与结构码 z (N_t, d_z)，输出动态因子载荷与辅助正则。"""
        # 1. 分别层归一化后拼接并通过残差前馈块融合
        h_norm = self.norm_h(h)
        z_norm = self.norm_z(z)
        x_proj = self.input_proj(torch.cat([h_norm, z_norm], dim=-1))

        # 2. 通过 MoE 或单网络生成调制隐藏向量
        if self.moe is not None:
            fused, moe_loss, gates = self.moe(x=x_proj, z=z_norm)
        else:
            assert self.single_head is not None
            fused = self.single_head(x_proj)
            moe_loss = torch.zeros((), device=h.device, dtype=h.dtype)
            gates = None

        # 3. 计算基准载荷并用 FiLM (gamma * base + delta) 施加结构条件动态调制
        base_bp = self.base_beta_prior(h)
        base_bl = self.base_beta_latent(h)
        gamma_p, delta_p = self.film_prior(fused).chunk(2, dim=-1)
        gamma_l, delta_l = self.film_latent(fused).chunk(2, dim=-1)
        beta_p = gamma_p * base_bp + delta_p
        beta_l = gamma_l * base_bl + delta_l

        # 4. 预测特质截距 alpha，形状 (N_t,)
        alpha = self.alpha_head(fused).squeeze(-1)

        # 5. 组合 MoE 负载均衡损失与载荷 L2 范数正则
        beta_reg = torch.norm(beta_p, p=2) + torch.norm(beta_l, p=2)
        aux_raw = moe_loss + beta_reg
        return alpha, beta_p, beta_l, aux_raw, gates


class DynamicLoadingGenerator(nn.Module):
    """Stage 2 载荷生成完整流水线：DLinear -> 降维投影 -> RoPE 时间编码 -> HyperFusion。"""

    def __init__(self, cfg: PRISMVQConfig, use_moe: bool = True, is_causal: bool = False):
        super().__init__()
        d_cfg = cfg.data
        s1_cfg = cfg.stage1
        s2_cfg = cfg.stage2

        # 1. DLinear 趋势-残差分解编码器（输出保持 T=20 步）
        self.dlinear = DLinear(
            seq_len=d_cfg.seq_len,
            pred_len=d_cfg.seq_len,
            num_channels=d_cfg.num_features,
            kernel_size=s2_cfg.dlinear_kernel_size,
            individual=s2_cfg.dlinear_individual,
        )
        # 2. 通道降维映射：158 -> d_model (64)
        self.dim_proj = nn.Sequential(
            nn.Linear(d_cfg.num_features, s2_cfg.d_model),
            nn.GELU(),
        )
        # 3. 结构条件 RoPE 时间编码器（支持双向或因果自回归）
        self.temporal_encoder = TemporalContextEncoder(
            d_model=s2_cfg.d_model,
            vq_embed_dim=s1_cfg.vq_embed_dim,
            num_heads=s2_cfg.num_heads,
            num_layers=s2_cfg.num_layers,
            dim_feedforward=s2_cfg.dim_feedforward,
            dropout=s2_cfg.dropout,
            is_causal=is_causal,
        )
        # 4. 动态载荷融合头（支持完整 MoE 与 w/o MoE）
        self.fusion = HyperFusionHead(
            d_h=s2_cfg.d_model,
            d_z=s1_cfg.vq_embed_dim,
            num_prior=d_cfg.num_prior_factors,
            num_latent=s1_cfg.vq_embed_dim,
            hidden_size=s2_cfg.moe_hidden,
            dropout=s2_cfg.dropout,
            use_moe=use_moe,
            num_experts=s2_cfg.n_experts,
            top_k=s2_cfg.top_k,
        )

    def forward(
        self, feature: torch.Tensor, z_latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """输入 (N_t, T, 158) 与 (N_t, d_s)，输出 (alpha, beta_p, beta_l, aux_raw, gates)。"""
        # 趋势-残差分解并投影到 d_model
        x_decomp = self.dim_proj(self.dlinear(feature))         # (N_t, T, d_model)
        # 注入结构码并提取动态时间摘要
        h_temp = self.temporal_encoder(x_decomp, z_latent)      # (N_t, d_model)
        # 生成动态因子载荷与门控信息
        return self.fusion(h_temp, z_latent)
