"""Stage 1 向量量化器（基于 CVQ-VAE 动态防坍缩机制 + 对比语义正则）。

核心思想（对应论文第 4.2 节）：
1. 离散信息瓶颈：将每只股票的连续跨股票嵌入 z_i 映射到 K=512 个离散原型码字中最接近的 c_{k_i}，
   通过有限容量原型空间过滤个股微观噪音，促使同类横截面状态共享统计样本。
2. 直通估计器（STE）：前向使用离散码字 z_q，反向将梯度直接拷贝回连续编码器输出 z。
3. 死码动态重初始化（CVQ-VAE）：实时追踪每个码字的滑动使用率，对几乎不被选中的“死码”，
   按距离概率从当前批次真实股票嵌入中采样锚点做软重置，彻底避免金融低信噪比下的码本坍缩。
4. 码本对比正则（InfoNCE）：拉近每个码字与最相似个股嵌入的距离，推远最不相似的 50% 个股，
   增大码字间语义间隔。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """带死码动态重置与对比学习正则的离散向量量化层。"""

    def __init__(
        self,
        num_embed: int = 512,
        embed_dim: int = 128,
        commit_weight: float = 0.25,
        distance: str = "l2",
        anchor: str = "probrandom",
        ema_decay: float = 0.99,
        contras_loss: bool = True,
        contras_temp: float = 0.07,
    ):
        super().__init__()
        # 校验距离度量与锚点策略合法性
        if distance not in {"l2", "cos"}:
            raise ValueError(f"不支持的距离度量: {distance}")
        if anchor not in {"closest", "probrandom", "none"}:
            raise ValueError(f"不支持的锚点策略: {anchor}")

        self.num_embed = num_embed            # 码本大小 K（默认 512）
        self.embed_dim = embed_dim            # 码字向量维度 d_s（默认 128）
        self.commit_weight = commit_weight    # 承诺损失权重 lambda_commit（默认 0.25）
        self.distance = distance              # 距离度量类型（论文 CSI 300 为 'l2'）
        self.anchor = anchor                  # 死码重置策略（论文默认 'probrandom'）
        self.ema_decay = ema_decay            # 码字使用率 EMA 衰减系数（默认 0.99）
        self.contras_loss = contras_loss      # 是否启用码本对比损失
        self.contras_temp = contras_temp      # 对比损失温度系数 tau（默认 0.07）

        # 可学习离散码本矩阵 Z，形状 (K, d_s)
        self.embedding = nn.Embedding(num_embed, embed_dim)
        # 按 VQ-VAE 惯例在 [-1/K, 1/K] 内均匀初始化码本权重
        self.embedding.weight.data.uniform_(-1.0 / num_embed, 1.0 / num_embed)
        # 持久化缓冲区：记录每个码字的历史指数滑动平均使用频率，形状 (K,)
        self.register_buffer("embed_prob", torch.zeros(num_embed))

    def _compute_similarity(self, z_detached: torch.Tensor) -> torch.Tensor:
        """计算每个样本与全部 K 个码字的相似度矩阵 d，形状 (N_t, K)（越大越相似）。"""
        codebook = self.embedding.weight  # 形状 (K, d_s)
        if self.distance == "l2":
            # 展开负欧氏距离平方：-||z - c||^2 = -||z||^2 - ||c||^2 + 2 * z @ c^T
            z_sq = torch.sum(z_detached.pow(2), dim=1, keepdim=True)         # (N_t, 1)
            c_sq = torch.sum(codebook.pow(2), dim=1, keepdim=False)          # (K,)
            cross = torch.matmul(z_detached, codebook.t())                   # (N_t, K)
            return -z_sq - c_sq.unsqueeze(0) + 2.0 * cross
        # 余弦相似度模式：先 L2 单位化再点积
        z_norm = F.normalize(z_detached, dim=1)
        c_norm = F.normalize(codebook, dim=1)
        return torch.matmul(z_norm, c_norm.t())

    def forward(
        self, h_batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """对单日全市场股票嵌入执行向量量化。

        参数：
            h_batch: 跨股票编码器输出的连续嵌入，形状 (N_t, d_s)
        返回：
            z_q_ste     : 经直通估计器封装的离散嵌入，形状 (N_t, d_s)
            vq_loss     : VQ 损失（码本损失 + 承诺损失 + 可选对比损失），标量
            perplexity  : 当日码本困惑度 exp(H(p))，衡量有效激活码字数，标量
            encodings   : One-hot 码字分配矩阵，形状 (N_t, K)
            code_indices: 每只股票分配到的码字编号，形状 (N_t,) int64
        """
        # 第 1 步：在截断编码器梯度的条件下计算 (N_t, K) 相似度矩阵（越大越近）
        sim_matrix = self._compute_similarity(h_batch.detach())

        # 第 2 步：为每只股票选出相似度最高（欧氏距离最近）的码字编号 k_i
        code_indices = torch.argmax(sim_matrix, dim=1)  # (N_t,)
        # 构造 one-hot 分配矩阵，形状 (N_t, K)
        encodings = F.one_hot(code_indices, num_classes=self.num_embed).to(dtype=h_batch.dtype)
        # 通过查表取出对应码字向量 z_q = c_{k_i}，形状 (N_t, d_s)
        z_q_vectors = F.embedding(code_indices, self.embedding.weight)

        # 第 3 步：计算论文公式 (10) 的双项 VQ 损失
        # - codebook_loss 更新码本向编码器输出靠拢
        # - commit_loss 约束编码器输出不要远离选定码字
        codebook_loss = torch.mean((z_q_vectors - h_batch.detach()).pow(2))
        commit_loss = torch.mean((z_q_vectors.detach() - h_batch).pow(2))
        vq_loss = codebook_loss + self.commit_weight * commit_loss

        # 第 4 步：直通估计器（STE），前向值严格等于 z_q_vectors，反向梯度直通给 h_batch
        z_q_ste = h_batch + (z_q_vectors - h_batch).detach()

        # 第 5 步：统计当日横截面上的码字使用分布与困惑度 Perplexity
        avg_probs = torch.mean(encodings, dim=0)  # (K,)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        # 第 6 步：仅在 Stage 1 训练模式下执行死码重初始化与对比正则
        # 注意：Stage 2 中必须确保本模块处于 eval() 模式，绝不允许进入以下原地更新分支！
        if self.training:
            # 6a. 用 EMA 更新各码字的历史平均使用率
            self.embed_prob.mul_(self.ema_decay).add_(avg_probs.detach(), alpha=1.0 - self.ema_decay)

            # 6b. 死码动态重置：使用率越低的码字，其重置系数 reset_rate 越接近 1
            if self.anchor != "none":
                with torch.no_grad():
                    if self.anchor == "closest":
                        # 确定性策略：每个码字取当日距自己最近的股票嵌入作为锚点
                        best_stock_idx = torch.argmax(sim_matrix, dim=0)  # (K,)
                        anchor_feats = h_batch.detach()[best_stock_idx]   # (K, d_s)
                    else:
                        # 概率锚点策略（probrandom）：沿股票维做 softmax 后按概率采样锚点
                        # 对数值做稳定平移，避免大负平方距离下 softmax 下溢
                        shifted = sim_matrix.t() - sim_matrix.t().max(dim=1, keepdim=True).values
                        probs = F.softmax(shifted, dim=1)                 # (K, N_t)
                        sampled_idx = torch.multinomial(probs, num_samples=1).squeeze(1)  # (K,)
                        anchor_feats = h_batch.detach()[sampled_idx]      # (K, d_s)

                    # 根据历史使用率计算自适应重置权重：高频活跃码字 decay≈0，死码 decay→1
                    reset_weight = torch.exp(
                        -(self.embed_prob * self.num_embed * 10.0) / (1.0 - self.ema_decay) - 1e-3
                    ).unsqueeze(1)  # (K, 1)
                    # 原地平滑拉回死码，防止码本坍缩
                    self.embedding.weight.data.mul_(1.0 - reset_weight).add_(anchor_feats * reset_weight)

            # 6c. 码本对比正则（InfoNCE）：每个码字以最近股票为正例、最远 50% 股票为负例
            if self.contras_loss:
                # 沿股票维升序排列相似度，形状 (N_t, K)
                sorted_sim, _ = torch.sort(sim_matrix, dim=0)
                n_stocks = sorted_sim.size(0)
                # 取最相似的前 max(1, N_t // K) 只股票的平均相似度作为正样本打分，形状 (1, K)
                pos_k = max(1, n_stocks // self.num_embed)
                pos_sim = sorted_sim[-pos_k:, :].mean(dim=0, keepdim=True)
                # 取最不相似的后 50% 股票作为难负样本集合，形状 (N_t // 2, K)
                neg_k = max(1, n_stocks // 2)
                neg_sim = sorted_sim[:neg_k, :]
                # 拼接为 (K, 1 + neg_k) 并除以温度系数 tau，正样本固定在第 0 列
                logits = torch.cat([pos_sim, neg_sim], dim=0).t() / self.contras_temp
                targets = torch.zeros(self.num_embed, dtype=torch.long, device=logits.device)
                contra_loss = F.cross_entropy(logits, targets)
                vq_loss = vq_loss + contra_loss

        return z_q_ste, vq_loss, perplexity, encodings, code_indices
