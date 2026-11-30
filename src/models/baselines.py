"""Phase 4 同协议深度学习基线模型（GRU 与 Vanilla Transformer）。

设计原则（严格保证横向对比公平性）：
1. 与 PRISM-VQ 接收完全相同的输入信息：20 日历史回看窗口 × (158 Alpha158 + 13 JKP 先验 = 171 维)；
2. 与 PRISM-VQ 共享相同的损失函数（横截面 MSE）、优化器（AdamW lr=1e-4, wd=1e-5）、
   学习率调度（前 5% 预热 + 余弦衰减）、梯度裁剪（1.0）与验证集早停（patience=15）；
3. 均输出标量横截面排序得分 y_hat ∈ R^{N_t}，便于与 PRISM-VQ 及树模型基线在同一回测与
   10K Block Bootstrap 显著性检验框架下直接对比。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .temporal_moe import RotaryTemporalBlock


class GRUBaseline(nn.Module):
    """门控循环单元时序基线（对标论文 Table 1 最强单序列基线 GRU）。

    结构：输入线性映射 -> LayerNorm -> LeakyReLU -> 2 层 GRU -> 末时刻状态 -> LayerNorm -> 线性预测头。
    """

    def __init__(
        self,
        input_dim: int = 171,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        # 将 171 维（158 特征 + 13 先验）逐日线性映射到隐藏空间
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.LeakyReLU(),
        )
        # 多层单向 GRU，捕获 20 日窗口内的个股动量、反转与波动演进
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        # 末时刻隐状态归一化并映射为标量预测得分
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (N_t, T, 171)，输出横截面得分 (N_t,)。"""
        # 逐时间步特征投影，形状 (N_t, T, hidden_size)
        h = self.input_proj(x)
        # 通过 GRU 提取全序列隐状态，取最后一个交易日（索引 -1）的顶层隐状态
        _, h_n = self.gru(h)
        last_hidden = h_n[-1]  # (N_t, hidden_size)
        # 映射为标量得分并压缩末维，形状 (N_t,)
        return self.head(last_hidden).squeeze(-1)


class TransformerBaseline(nn.Module):
    """纯时间 Transformer 编码器基线（对标论文 Table 1 Trans，无 VQ 码本、无跨股票注意力、无 MoE）。

    结构：输入线性映射 -> LayerNorm -> GELU -> 2 层 RoPE TemporalBlock -> 末位 Token -> 线性预测头。
    """

    def __init__(
        self,
        input_dim: int = 171,
        d_model: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        # 将 171 维逐日特征投影到与 PRISM-VQ Stage 2 相同的 d_model=64 空间
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # 堆叠带 RoPE 旋转位置编码的时间自注意力编码块
        self.layers = nn.ModuleList(
            [
                RotaryTemporalBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    is_causal=False,
                )
                for _ in range(num_layers)
            ]
        )
        # 对末时刻（决策日 t）位置表示做归一化与线性回归输出
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (N_t, T, 171)，输出横截面得分 (N_t,)。"""
        # 输入特征投影，形状 (N_t, T, d_model)
        h = self.input_proj(x)
        # 依次经过各层 RoPE 时间自注意力块
        for layer in self.layers:
            h = layer(h)
        # 取决策日 t（时间维末位 -1）输出映射为标量排序得分
        return self.head(h[:, -1, :]).squeeze(-1)
