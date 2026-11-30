"""PRISM-VQ 基础神经网络组件库。

包含全部经过数值与设备（CPU/MPS/CUDA）一致性审计的基础模块：
1. RevIN      : 可逆实例归一化，消除非平稳金融时间序列的局部均值与方差漂移
2. RMSNorm    : 显式均方根归一化，彻底规避 PyTorch MHA fast-path 误调 LayerNorm 的框架缺陷
3. MovingAvg / SeriesDecomp / DLinear : 趋势-季节滑动平均分解线性编码器
4. RotaryPE   : 旋转位置编码（RoPE），将相对时间距离注入自注意力点积
5. GEGLU / ResBlock : 门控残差前馈块，用于时间特征与离散码的非线性融合
6. softcap_log1p / RankMSELoss : 辅助损失软上限与主任务预测损失函数
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """可逆实例归一化（Reversible Instance Normalization）。

    金融含义：每只股票在不同市场阶段的特征量纲和局部均值/波动率存在显著非平稳漂移；
    RevIN 在输入编码器前按“单股票 × 20日窗口”去除局部均值与标准差，在解码器重构后再
    用同一组统计量精确还原，使码本专注于相对形态结构而非绝对水平偏移。
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        # 记录特征通道数 C（CSI 300 为 158）
        self.num_features = num_features
        # 防止除以零的微小数值稳定项
        self.eps = eps
        # 是否启用可学习的仿射缩放与平移参数
        self.affine = affine
        if self.affine:
            # 可学习缩放向量，初始化为全 1，形状 (C,)
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            # 可学习平移向量，初始化为全 0，形状 (C,)
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def normalize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """对输入张量做实例归一化，并显式返回 (mean, stdev) 统计量（无状态、线程安全）。

        参数：
            x: 输入特征序列，形状 (N_t, T, C)
        返回：
            x_norm: 归一化后的序列，形状 (N_t, T, C)
            mean  : 每个样本各通道的时间均值，形状 (N_t, 1, C)（已截断梯度）
            stdev : 每个样本各通道的时间标准差，形状 (N_t, 1, C)（已截断梯度）
        """
        # 沿时间维 dim=1 求均值并 detach，避免梯度经统计量回传导致不稳定
        mean = torch.mean(x, dim=1, keepdim=True).detach()
        # 沿时间维 dim=1 求有偏方差并开根号得到标准差，同样截断梯度
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        # 中心化并按标准差缩放，形状保持 (N_t, T, C)
        x_norm = (x - mean) / stdev
        # 若开启仿射变换，则按通道施加可学习的缩放与偏移
        if self.affine:
            x_norm = x_norm * self.affine_weight + self.affine_bias
        return x_norm, mean, stdev

    def denormalize(self, x: torch.Tensor, mean: torch.Tensor, stdev: torch.Tensor) -> torch.Tensor:
        """使用前向保存的 (mean, stdev) 将解码器重构结果还原回原始特征尺度。

        参数：
            x    : 解码器输出，形状 (N_t, T, C)
            mean : normalize 返回的均值，形状 (N_t, 1, C)
            stdev: normalize 返回的标准差，形状 (N_t, 1, C)
        返回：
            还原后的重构特征，形状 (N_t, T, C)
        """
        out = x
        # 若开启仿射变换，先执行严格逆仿射操作
        if self.affine:
            out = (out - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        # 乘回原始标准差并加回原始均值
        return out * stdev + mean


class RMSNorm(nn.Module):
    """均方根归一化（Root Mean Square Layer Normalization）。

    说明：与 LayerNorm 不同，RMSNorm 不减去特征均值，仅按均方根缩放；
    同时我们刻意不添加无用的 bias 参数，避免触发任何框架隐式 LayerNorm 替换。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        # 数值稳定常数，防止全零向量导致梯度爆炸
        self.eps = eps
        # 可学习通道缩放增益，初始化为全 1，形状 (dim,)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对最后一维执行均方根归一化，形状保持不变 (..., dim)。"""
        # 计算最后一维的均方根 sqrt(mean(x^2) + eps)
        rms = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + self.eps)
        # 除以均方根并乘以可学习缩放权重
        return (x / rms) * self.weight


class MovingAvg(nn.Module):
    """边界复制填充的一维滑动平均模块，用于提取时序低频趋势项。"""

    def __init__(self, kernel_size: int, stride: int = 1):
        super().__init__()
        # 校验核大小必须为奇数，以保证前后对称填充后时间长度 T 严格不变
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError(f"MovingAvg 要求奇数 kernel_size，实际收到 {kernel_size}")
        self.kernel_size = kernel_size
        # 一维平均池化层（无内置 padding，由前向显式做边界复制填充）
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入/输出形状均为 (N_t, T, C)。"""
        # 计算前后两端各需复制的步数 (kernel_size - 1) // 2
        pad_len = (self.kernel_size - 1) // 2
        if pad_len > 0:
            # 复制首步特征填充左侧，避免零填充在窗口起点制造虚假跳变
            front = x[:, 0:1, :].repeat(1, pad_len, 1)
            # 复制末步特征填充右侧，保持最新交易日边界平滑
            end = x[:, -1:, :].repeat(1, pad_len, 1)
            # 沿时间维拼接，形状变为 (N_t, T + 2*pad_len, C)
            x = torch.cat([front, x, end], dim=1)
        # 转置为 (N_t, C, T') 适配 AvgPool1d，池化后再转回 (N_t, T, C)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class SeriesDecomp(nn.Module):
    """时间序列趋势-残差（季节/波动）分解模块（对应论文公式 15）。"""

    def __init__(self, kernel_size: int):
        super().__init__()
        # 构建步长为 1 的滑动平均提取器
        self.moving_avg = MovingAvg(kernel_size=kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """将输入序列 x 分解为 (seasonal_residual, trend)，形状均为 (N_t, T, C)。"""
        # 计算低频趋势分量 x_trend
        trend = self.moving_avg(x)
        # 原始序列减去趋势分量得到高频波动/残差分量 x_seasonal
        seasonal = x - trend
        return seasonal, trend


class DLinear(nn.Module):
    """分解线性时序编码器（DLinear，对应论文公式 15）。

    将 20 日特征序列拆分为低频趋势项与高频残差项，分别经时间维线性变换后再相加，
    在金融低信噪比场景下提供强线性归纳偏置。
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        num_channels: int,
        kernel_size: int = 3,
        individual: bool = False,
    ):
        super().__init__()
        # 输入回看长度 T（20）与输出时间步长度（20）
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_channels = num_channels
        self.individual = individual
        # 趋势-残差分解器
        self.decomposition = SeriesDecomp(kernel_size=kernel_size)

        if individual:
            # 分通道模式：为每个特征分配独立的时间线性投影
            self.linear_seasonal = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(num_channels)]
            )
            self.linear_trend = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(num_channels)]
            )
            # 按 DLinear 原文使用均匀权重 1/T 初始化，启动阶段等价于等权移动平均
            for i in range(num_channels):
                nn.init.constant_(self.linear_seasonal[i].weight, 1.0 / seq_len)
                nn.init.constant_(self.linear_trend[i].weight, 1.0 / seq_len)
        else:
            # 共享模式（论文 CSI 300 默认）：所有通道共享时间维线性投影，参数量极小防过拟合
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)
            nn.init.constant_(self.linear_seasonal.weight, 1.0 / seq_len)
            nn.init.constant_(self.linear_trend.weight, 1.0 / seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入形状 (N_t, seq_len, C)，输出形状 (N_t, pred_len, C)。"""
        # 第 1 步：拆分为高频残差项与低频趋势项
        seasonal, trend = self.decomposition(x)
        # 第 2 步：转置为 (N_t, C, seq_len)，以便在线性层上沿时间维做映射
        seasonal = seasonal.permute(0, 2, 1)
        trend = trend.permute(0, 2, 1)

        if self.individual:
            # 逐通道独立施加线性映射并堆叠回 (N_t, C, pred_len)
            s_out = torch.stack(
                [self.linear_seasonal[i](seasonal[:, i, :]) for i in range(self.num_channels)],
                dim=1,
            )
            t_out = torch.stack(
                [self.linear_trend[i](trend[:, i, :]) for i in range(self.num_channels)],
                dim=1,
            )
        else:
            # 共享线性层并行作用于全部通道，形状 (N_t, C, pred_len)
            s_out = self.linear_seasonal(seasonal)
            t_out = self.linear_trend(trend)

        # 第 3 步：合并趋势与残差输出，转置回 (N_t, pred_len, C)
        return (s_out + t_out).permute(0, 2, 1)


class RotaryPE(nn.Module):
    """旋转位置编码（RoPE: Rotary Position Embedding）。

    通过二维复数旋转将绝对位置转化为相对位置内积，使时间注意力自然感知交易日间隔。
    """

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        # 旋转编码要求特征维为偶数（每两维组成一个旋转平面）
        if dim % 2 != 0:
            raise ValueError(f"RotaryPE 要求维度为偶数，实际收到 {dim}")
        self.dim = dim
        # 预计算各频率角速度 theta_i = 1 / base^(2i / dim)，形状 (dim / 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        # 注册为非训练缓冲区，随模型自动迁移至 CPU/MPS/CUDA
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def apply_rotary(self, x: torch.Tensor) -> torch.Tensor:
        """对查询/键张量施加旋转位置编码。

        参数：
            x: 形状 (B, num_heads, seq_len, head_dim) 或 (B, seq_len, dim)
        返回：
            旋转后的同形状张量
        """
        # 获取时间序列长度 seq_len（位于倒数第二维）
        seq_len = x.shape[-2]
        # 构造位置索引 [0, 1, ..., seq_len - 1]，形状 (seq_len,)
        pos = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        # 计算每个位置在各频率平面上的旋转角，形状 (seq_len, dim / 2)
        angles = torch.outer(pos, self.inv_freq)
        # 计算余弦与正弦表，并广播对齐到输入的前置维度
        cos = torch.cos(angles).to(dtype=x.dtype)
        sin = torch.sin(angles).to(dtype=x.dtype)
        # 按维度数扩展广播视图（支持 3D 与 4D 输入）
        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
        # 将最后一维拆分为偶数位（实部）与奇数位（虚部）
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        # 执行二维旋转：[x_even * cos - x_odd * sin, x_even * sin + x_odd * cos]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        # 交错重组回原始最后一维布局，形状与输入完全一致
        return torch.stack((rot_even, rot_odd), dim=-1).flatten(start_dim=-2)


class GEGLU(nn.Module):
    """GELU 门控线性单元：将投影拆成值分支与门控分支并逐元素相乘。"""

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        # 一次性线性投影至 2 * dim_out，减少内核启动次数
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (..., dim_in) -> 输出 (..., dim_out)。"""
        # 沿最后一维等分为值分支 a 与门控分支 b
        val, gate = self.proj(x).chunk(2, dim=-1)
        # 使用平滑非线性 GELU 激活门控并调制值分支
        return val * F.gelu(gate)


class ResBlock(nn.Module):
    """Pre-LayerNorm + GEGLU 残差前馈块。"""

    def __init__(self, dim: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        # 前置层归一化，提升深层残差梯度稳定性
        self.norm = nn.LayerNorm(dim)
        # 门控非线性升维变换
        self.ff = GEGLU(dim, hidden)
        # 投影回原维度 dim
        self.proj = nn.Linear(hidden, dim)
        # 残差支路 Dropout 正则
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入与输出形状均为 (..., dim)。"""
        # Pre-Norm -> GEGLU -> Linear -> Dropout -> 残差相加
        return x + self.drop(self.proj(self.ff(self.norm(x))))


def softcap_log1p(x: torch.Tensor, cap: float) -> torch.Tensor:
    """平滑对数软上限函数：c * log(1 + relu(x) / c)。

    作用：防止 MoE 负载均衡项或载荷 L2 正则项在训练早期突发尖峰冲垮主任务回归梯度。
    """
    return cap * torch.log1p(F.relu(x) / cap)


class RankMSELoss(nn.Module):
    """横截面均方误差 + 可选成对排序一致性联合损失。

    当 alpha=0.0 时退化为纯横截面 MSE（对应论文公式 23 主损失项）。
    """

    def __init__(self, alpha: float = 0.0):
        super().__init__()
        # 排序一致性惩罚权重
        self.alpha = float(alpha)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """计算单日横截面预测损失。

        参数：
            y_pred: 模型预测横截面得分，形状 (N_t,)
            y_true: 真实（已做 CSRankNorm 的）远期收益标签，形状 (N_t,)
        """
        # 强制使用 fp32 计算损失以保证数值精度
        pred = y_pred.float().reshape(-1)
        true = y_true.float().reshape(-1)
        # 校验预测与标签的当日成分股数量严格一致
        if pred.shape[0] != true.shape[0]:
            raise ValueError(f"预测长度 {pred.shape[0]} 与标签长度 {true.shape[0]} 不一致")
        # 主损失项：横截面均方误差
        mse = F.mse_loss(pred, true, reduction="mean")
        # 若 alpha == 0，直接返回 MSE，避免构建 O(N_t^2) 成对差值矩阵的额外开销
        if self.alpha == 0.0:
            return mse
        # 构造所有股票对 (i, j) 的预测差值与真实差值矩阵，形状 (N_t, N_t)
        pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
        true_diff = true.unsqueeze(1) - true.unsqueeze(0)
        # 当预测排序方向与真实收益方向相反（乘积为负）时施加线性惩罚
        rank_penalty = F.relu(-(pred_diff * true_diff)).mean()
        return mse + self.alpha * rank_penalty
