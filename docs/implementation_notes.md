# 实现核对与实验对齐说明（PRISM-VQ, IJCAI-ECAI 2026）

本文档记录在复现论文 *PRISM-VQ* 并对照开源参考实现过程中发现的关键细节差异，以及本项目在数据、消融与模块实现上的统一处理方式，便于审阅与复现核对。

| # | 关注点 | 参考实现中的现象 | 对实验结论的潜在影响 | 本项目处理方式 |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **消融变量混淆（核心）** | `w/o Codebook`（对应 `wo_stage1`）直接移除了整个 Stage 1 编码器（GRU + 跨股票 Transformer 预训练），改用原始特征均值线性映射。 | 无法区分性能变化源于失去“离散向量量化”还是失去“跨股票预训练主干”。 | 保留 `wo_stage1` 对照原表，同时增设 **`Continuous-AE`**（保留完全相同的 Stage 1 主干与预训练，仅关闭量化层 `use_vq=False`）做控制变量对照。 |
| **2** | **边界泄露与调仓回看** | 按自然年硬切分导致 `train / valid` 尾部多步远期标签跨越下一区间；直接按当日成分股表拉取特征会导致新调入个股前 19 日被向后填充（`bfill`）。 | 存在跨切分标签重叠与调仓日伪零波动序列。 | 在 [build_dataset.py](../src/data/build_dataset.py) 中先拉取历史 815 只曾入选成分股并集计算 20 日窗口（验证/测试集调仓填充率 **0.0000%**），并对 `train / valid` 尾部截断 10 个交易日（Purge Gap）。 |
| **3** | **冻结码本在消融中的状态** | 主模型训练脚本覆写了 `train()` 维持量化器 `eval()`，但部分消融脚本遗漏覆写。 | 训练阶段量化器处于 `training=True` 会触发 EMA 原地更新，破坏码本冻结假设。 | 在统一模型类 [stage2_prism.py](../src/models/stage2_prism.py) 顶层强制覆写 `train()`，所有 6 种变体共享码本冻结断言，并经 [test_models.py](../tests/test_models.py) 检验。 |
| **4** | **归一化层跨设备一致性** | 对 `nn.TransformerEncoderLayer` 猴子补丁替换 `RMSNorm` 并保留冗余 `bias`，在部分 PyTorch 推理快路径下可能误走 `LayerNorm` 核。 | 训练与推理或不同硬件间出现非预期数值漂移。 | 在 [stage1_spatial.py](../src/models/stage1_spatial.py) 中显式实现 `PreRMSNormCrossAssetBlock`，不保留冗余 `bias`，保证跨设备数值一致。 |
| **5** | **MoE 路由与辅助损失对齐** | 门控先 `softmax` 后取 `topk`，且负载平衡估计混用概率与原始 logit 量纲；结构路由矩阵在训练与评估路径不完全对称。 | 负载均衡惩罚量纲错位，训练与测试分布偏移。 | 在 [temporal_moe.py](../src/models/temporal_moe.py) 中统一在原始 logit 空间取 Top-$(k+1)$ 并做局部 `softmax`，保持训练与推理路由一致。 |
| **6** | **先验消融辅助损失口径** | `wo_prior` 的辅助损失使用硬截断 `torch.clamp`，与主模型的 `softcap_log1p` 不同。 | 消融变体间优化目标存在无关差异。 | 所有变体统一采用 `softcap_log1p(..., 3.0)`，且 `wo_prior` 显式置零先验贡献项。 |
| **7** | **公式与模块细节对应** | 论文公式 (21) 简写为 MoE 直接投影载荷；实现中由时间编码生成基准载荷，再由 MoE 输出 FiLM 仿射调制并附加载荷 L2 正则。 | 仅按正文简写公式实现可能偏离参考基线。 | 在 [temporal_moe.py](../src/models/temporal_moe.py) 中完整保留 FiLM 调制与载荷正则，并在收益拆解中显式分析先验分支通过 FiLM 产生的间接影响。 |
| **8** | **辅助标签 `RET_1D` 口径** | 多步辅助标签中第 0 步表达式为 `Ref($close, -1)/Ref($close, -1) - 1 ≡ 0`，有效辅助步长为 2–10 日，主预测目标 `RET_5D`（索引 4）为 $t+1 \to t+5$ 收益。 | 因辅助损失权重仅 `1e-4` 影响微弱，但需在数据说明中明确。 | 在数据构建清单中显式标注，主预测与回测严格锁定 `RET_5D`（索引 4）。 |
