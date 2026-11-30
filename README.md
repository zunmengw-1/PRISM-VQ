# 沪深 300 日频横截面多因子研究（PRISM-VQ 复现与拓展）

本项目基于 **IJCAI-ECAI 2026** 论文 **PRISM-VQ**（*Vector-Quantized Discrete Latent Factors Meet Financial Priors: Dynamic Cross-Sectional Stock Ranking Prediction for Portfolio Construction*），在沪深 300（CSI 300）动态成分股上完成独立实现、严格口径验证与实证拓展。

> 完整数据表与分析见 [docs/experiment_report.md](docs/experiment_report.md)，论文公式与代码对齐说明见 [docs/implementation_notes.md](docs/implementation_notes.md)。

---

## 1. 论文思路与本项目拓展

**原论文思路**：针对日频量价低信噪比与市场状态漂移，PRISM-VQ 采用两阶段结构——Stage 1 用跨股票 VQ-VAE 将 20 日 Alpha158 量价序列压缩为 512 个离散状态（信息瓶颈），Stage 2 以离散码引导结构条件 MoE，并结合 13 个 JKP 金融先验因子生成随市场变化的动态因子载荷（$y = \alpha + \beta_p^\top f_p + \beta_\ell^\top f_\ell$），预测 5 日远期排序收益。

围绕**统计严谨性、消融去混淆、论文发表后外推与真实交易成本**四个问题，本项目在复现基础上做了四项拓展检验：

1. **严口径防泄露与重叠标签统计检验**：基于 2009–2025 年沪深 300 历史动态 Point-in-Time 成分股（815 只历史成分股），仅在 2009–2019 训练集拟合标准化，在 `train / valid` 切分边界留出 **10 日 Purge Gap** 并消除调仓日新成分股的向后伪填充（0.00% 填充）。针对 5 日重叠标签带来的自相关，采用块长 5 日的 **Moving Block Bootstrap（10,000 次）** 与 **Newey-West HAC** 检验替代普通配对 t 检验。
2. **消融去混淆对照（`Continuous-AE`）**：原论文 `w/o Codebook`（源码中为 `wo_stage1`）将整个 Stage 1 预训练主干一并移除，无法区分增益究竟来自“跨股票预训练”还是“离散量化”。本项目补充了保留完全相同 Stage 1 主干与预训练、仅关闭量化层（`use_vq=False`）的连续自编码器对照，单独检验离散瓶颈的净作用。
3. **2025 年独立样本外检验与三项因子拆解**：将评估延伸至论文覆盖期之后的 **2025 全年（243 交易日）**，并通过十分位分层与 $y = \alpha + \beta_p^\top f_p + \beta_\ell^\top f_\ell$ 逐年度三项拆解，观察风格切换下全截面相关性与多头组合收益背离的成因。
4. **实盘摩擦回测与换手/费率压测**：在 Qlib 中按真实 A 股微观摩擦（`TopkDropoutStrategy`，买 5 / 卖 15 bps，百股整数手，±9.5% 涨跌停，严格 `shift=1` 次日成交）回测全部 11 个模型，并补充 `K ∈ {30, 40, 50}` 持仓宽度与 `1× / 2× / 3×` 费率压力测试。

---

## 2. 核心实验结果（沪深 300，Seed 0 严格同口径）

> **口径说明**：4 个强基线（`LightGBM / XGBoost / GRU / Transformer`）与部分消融变体完成了 4–5 个随机种子（方差与集成结果见 [实验报告第 4.3 节](docs/experiment_report.md#43-已完成多种子模型的方差稳健性与集成表现n45)）；为避免“单种子 vs 多种子集成”的口径偏差，下表统一报告全部 11 个模型在 Seed 0 下的单种子样本外表现。

| 模型 | 22–24 RankIC | 22–24 RankICIR | $p_{\text{boot}}$ (vs Full) | 22–24 AR / 超额 AR | 22–24 IR | 2025 AR / Sharpe | 22–25 累计净收益 | 22–25 Sharpe / IR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PRISM-VQ (Full)** | **0.0707** | 0.4216 | — | **+7.85% / +17.83%** | **1.444** | +34.07% / **2.237** | **+64.96%** | **0.638** / 1.219 |
| Continuous-AE (去量化对照) | 0.0721 | 0.4220 | 0.7909 | +6.53% / +15.61% | 1.420 | +18.10% / 1.388 | +40.85% | 0.521 / 0.870 |
| Autoregressive (因果掩码) | 0.0697 | 0.4196 | 0.6612 | +5.95% / +15.70% | 1.282 | +27.14% / 1.717 | +48.88% | 0.507 / 0.980 |
| w/o Stage 1 (官方 w/o Codebook) | 0.0680 | 0.4219 | 0.6901 | +4.05% / +13.38% | 1.145 | +21.35% / 1.365 | +35.11% | 0.402 / 0.808 |
| w/o MoE | 0.0661 | 0.3987 | 0.2249 | +4.44% / +14.06% | 1.139 | +20.76% / 1.315 | +35.94% | 0.388 / 0.762 |
| w/o Prior | 0.0573 | 0.4145 | 0.0373\* | -2.37% / +7.06% | 0.568 | +39.86% / 2.131 | +28.99% | 0.295 / 0.702 |
| XGBoost | 0.0528 | 0.3347 | 0.0030\*\* | +4.81% / +14.60% | 1.141 | +39.34% / 1.986 | +57.66% | 0.548 / 1.128 |
| GRU | 0.0573 | 0.3694 | 0.1202 | +3.80% / +12.76% | 1.183 | +41.70% / 1.978 | +55.80% | 0.617 / 1.226 |
| LightGBM | 0.0552 | 0.3456 | 0.0146\* | +4.94% / +14.62% | 1.157 | +35.74% / 1.817 | +54.29% | 0.532 / 1.080 |
| Transformer | 0.0523 | 0.3163 | 0.0017\*\* | +2.35% / +11.35% | 0.986 | +25.96% / 1.431 | +33.57% | 0.392 / 0.789 |
| FactorVQVAE (仅 Stage 1) | 0.0207 | 0.1579 | 0.0001\*\*\* | -10.80% / -2.64% | -0.304 | +1.50% / 0.109 | -27.01% | -0.427 / -0.823 |
| *沪深 300 基准 (`SH000300`)* | — | — | — | *-8.39% / 0.00%* | — | *+24.46% / —* | *-4.06%* | — |

---

## 3. 主要实证观察与图表

### 3.1 跨模型 RankIC 对比与 `Continuous-AE` 去混淆观察
![全模型 RankIC 对比](figures/fig2_rankic_comparison.png)

- 在 2022–2024 主测试窗上，PRISM-VQ 单种子日均 RankIC（`0.0707`）经 10K Block Bootstrap 检验显著高于 `LightGBM`（`p=0.0146`）、`XGBoost`（`p=0.0030`）与 `Transformer`（`p=0.0017`）。
- 补做保留预训练主干、仅去量化的 `Continuous-AE` 对照后，两者在 2022–2024 全截面 RankIC 接近（`0.0721` vs `0.0707`，`p=0.79`）；但在 Stage 1 训练中，无约束连续重构损失压低至 `0.1206` 时其验证集辅助选股 RankIC 反而从 Ep 14 的 `0.0482` 回落至 Ep 49 的 `0.0272`。在 2025 年样本外及 4 年实盘累计净值上，连续版弱于离散版（`+40.85%` vs `+64.96%`），初步提示离散瓶颈更偏向抑制噪声过拟合与保护多头尾部泛化。

### 3.2 2022–2025 真实摩擦累计净值与压力测试
![2022–2025 样本外累计净值与回撤](figures/fig3_portfolio_nav.png)

![十分位单调性、持仓宽度与费率压测](figures/fig4_decile_and_stress.png)

- **组合表现**：在买 5 / 卖 15 bps 扣费与涨跌停约束下，`PRISM-VQ (Full)` 2022–2025 连续 4 个自然年跑赢沪深 300（年度超额分别为 `+27.32%`、`+5.58%`、`+18.45%`、`+8.77%`），2022–2024 十分位单调性 Spearman `ρ = 0.988`。
- **换手与成本边界**：默认 `K=30, N=5` 对应约 `33.0%` 的日均单边换手，在 2× 费率（10/30 bps）下 2022–2024 净年化降至 `-0.72%`（仍保留 `+8.46%` 年化超额）；放宽持仓至 `K=40`（换手 `25.1%`）与 `K=50`（换手 `20.2%`）后，主窗信息比率分别升至 **`1.696`** 和 **`1.723`**，表明控制换手是实盘部署的关键杠杆。

### 3.3 2025 样本外观察、MoE 状态切换与动态因子拆解
![MoE 专家激活动态与因子三项拆解](figures/fig6_rq5_moe_decomp.png)

- **机制验证**：Stage 1 码本样本外 512/512 全活跃（Perplexity `444.0`，日持续率 `22.62%` 为均匀基线 `115.8×`）；MoE 两专家分化显著（Wilcoxon `p = 3.96e-70`，尖峰 Jaccard `0.000`），并在 2024-09-24 宏观政策反转时出现明显切换。
- **2025 年全截面 RankIC 与多头收益背离**：2025 年全截面 RankIC 回落至 `0.0349`，但多头 Top-30 年化仍有 `34.07%`（夏普 `2.237`）。十分位检验显示当年收益呈 **U 型**（空头 G1 反弹 `+0.517%`、中间组 `+0.33%–0.39%`、多头 G10 `+0.475%`），空头尾部反弹拉低了全截面秩相关。三项拆解显示潜因子贡献 `92.54%` 得分方差，而先验分支在 2025 年转负（`RankIC = -0.0186`），且去掉先验的 `w/o Prior` 当年表现更好（`0.0504` / 年化 `+39.86%`），说明静态训练下的先验分支经 FiLM 调制在风格切换期可能带来负向拖累。

---

## 4. 局限性与后续方向

- **单种子局限**：`full / wo_prior / continuous_ae` 目前为 Seed 0 单种子结果，跨模型绝对收益差仍需在后续补齐多种子重复实验以进一步验证稳健性。
- **静态外推与优化目标**：2009–2019 静态训练直接外推至 2025 年跨度达 6 年，且训练中观察到验证 MSE 见底（Ep 3–4）早于 RankIC 见顶（Ep 12–16）；后续拟结合年度滚动训练、先验分支动态衰减、排序对齐早停以及带换手惩罚的组合优化继续验证。

---

## 5. 目录结构与复现

```text
.
├── configs/csi300.yaml            # 沪深 300 切分、模型与训练超参数配置
├── docs/
│   ├── experiment_report.md       # 完整实证报告（含全部分年度、多种子与压测附表）
│   └── implementation_notes.md    # 论文公式与实现细节对齐说明
├── figures/                       # 6 张实验结果图（300 DPI）
├── results/                       # 实验汇总 JSON、Seed 0 每日净值与 RQ4/RQ5 诊断表
├── scripts/audit_data.py          # Qlib 日频行情与 JKP 因子完整性核查脚本
├── src/
│   ├── data/                      # 动态 PIT 面板数据构建与高效切片加载
│   ├── models/                    # Stage 1 (VQ-VAE / Continuous-AE)、Stage 2 与基线模型
│   ├── training/                  # Stage 1 / Stage 2 / 基线统一训练脚本
│   ├── evaluation/                # Block Bootstrap / Newey-West 检验与 Qlib 回测
│   └── analysis/                  # RQ4/RQ5 诊断、动态因子拆解与图表绘制
└── tests/                         # 数据、模型、基线与统计检验单元测试
```

```bash
pip install -r requirements.txt

# 1. 运行单元测试（无本地行情缓存时，模型/基线/统计测试仍可直接运行通过）
pytest -q tests/

# 2. 基于已归档汇总结果一键重绘全部 6 张图表
python src/analysis/plot_figures.py

# 3. 完整从零复现（需先配置本地 Qlib A 股日频目录与 JKP 中国 13 主题 CSV）
export QLIB_CN_DATA_DIR=/path/to/qlib_cn_day
export JKP_CHINA_CSV=/path/to/[chn]_[all_themes]_[daily]_[vw_cap].csv

python src/data/build_dataset.py
python src/training/train_stage1.py --mode vqvae
python src/training/train_stage1.py --mode continuous_ae
for v in full wo_prior wo_moe wo_stage1 autoregressive continuous_ae; do
  python src/training/train_stage2.py --variant "$v" --seeds 0
done
for m in lightgbm xgboost gru transformer; do
  python src/training/train_baselines.py --model "$m" --seeds 0 1 2 3 4
done
python src/evaluation/backtest.py
python src/analysis/interpretability.py
python src/analysis/plot_figures.py
```
