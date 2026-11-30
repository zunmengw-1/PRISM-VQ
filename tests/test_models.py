"""模型层核心不变量单元测试套件（Stage 1/2 前向、冻结码本、因果掩码、因子分解与 MoE 一致性）。"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import (  # noqa: E402
    PRISMVQConfig,
    PRISMVQModel,
    SpatialRepresentationModel,
    StructureConditionedMoE,
    VALID_VARIANTS,
)
from src.models.temporal_moe import RotaryTemporalBlock  # noqa: E402

CFG_PATH = ROOT / "configs/csi300.yaml"


@pytest.fixture(scope="module")
def cfg() -> PRISMVQConfig:
    """加载标准 CSI 300 实验配置。"""
    return PRISMVQConfig.from_yaml(CFG_PATH)


@pytest.fixture(scope="module")
def synthetic_day() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造固定种子的模拟单日横截面数据（N_t=64 只股票，T=20 天，C=158 特征，P=13 先验，H=10 标签）。"""
    gen = torch.Generator().manual_seed(1234)
    n_t = 64
    feat = torch.randn(n_t, 20, 158, generator=gen)
    # 同一交易日所有股票共享同一组 13 维 JKP 市场先验因子
    prior = torch.randn(1, 13, generator=gen).expand(n_t, -1).clone()
    fut_returns = torch.randn(n_t, 10, generator=gen)
    target_5d = fut_returns[:, 4]  # 主目标 RET_5D
    return feat, prior, fut_returns, target_5d


@pytest.fixture(scope="module")
def pretrained_stage1_states(
    cfg: PRISMVQConfig, synthetic_day: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
) -> dict[str, dict[str, torch.Tensor]]:
    """训练 2 步生成非退化 VQ-VAE 与 Continuous-AE 权重，供后续 Stage 2 单测共用。"""
    feat, prior, fut_returns, _ = synthetic_day
    states: dict[str, dict[str, torch.Tensor]] = {}
    for key, use_vq in [("vq", True), ("ae", False)]:
        torch.manual_seed(42)
        m = SpatialRepresentationModel(cfg, use_vq=use_vq).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            out = m(feat, prior, fut_returns)
            out.total_loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        states[key] = copy.deepcopy(m.state_dict())
    return states


@pytest.mark.parametrize("use_vq", [True, False])
def test_stage1_forward_backward_and_codebook_behavior(
    cfg: PRISMVQConfig,
    synthetic_day: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    use_vq: bool,
):
    """验证 Stage 1 VQ-VAE 与 Continuous-AE 均可正常前向、反传、更新参数且无 NaN。"""
    feat, prior, fut_returns, _ = synthetic_day
    torch.manual_seed(42)
    model = SpatialRepresentationModel(cfg, use_vq=use_vq).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    codebook_before = model.quantizer.embedding.weight.detach().clone() if use_vq else None
    out = model(feat, prior, fut_returns)

    # 校验输出形状与数值有限性
    assert out.z_latent.shape == (feat.size(0), cfg.stage1.vq_embed_dim)
    assert out.future_pred.shape == (feat.size(0), cfg.data.num_horizons)
    assert torch.isfinite(out.total_loss)
    if use_vq:
        assert float(out.vq_loss.detach()) > 0.0
        assert float(out.perplexity.detach()) >= 1.0
    else:
        assert float(out.vq_loss.detach()) == 0.0
        assert torch.all(out.code_indices == -1)

    # 反向传播与单步更新
    opt.zero_grad(set_to_none=True)
    out.total_loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    assert float(grad_norm) > 0.0
    opt.step()

    # VQ 模式下码本在 Stage 1 训练步后应当更新（非全死）
    if use_vq:
        assert codebook_before is not None
        assert not torch.equal(codebook_before, model.quantizer.embedding.weight.detach())


@pytest.mark.parametrize("variant", VALID_VARIANTS)
def test_stage2_all_variants_freeze_stage1_and_optimize_cleanly(
    cfg: PRISMVQConfig,
    synthetic_day: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    pretrained_stage1_states: dict[str, dict[str, torch.Tensor]],
    variant: str,
):
    """验证全部 6 种 Stage 2 变体均严格冻结 Stage 1（包括码本绝对不变）且梯度畅通。"""
    feat, prior, _, target_5d = synthetic_day
    s1_sd = None
    if variant == "continuous_ae":
        s1_sd = pretrained_stage1_states["ae"]
    elif variant != "wo_stage1":
        s1_sd = pretrained_stage1_states["vq"]

    torch.manual_seed(0)
    model = PRISMVQModel(cfg, variant=variant, stage1_state_dict=s1_sd)
    # 故意调用 model.train() 模拟每轮训练启动，核查覆写的 train() 是否牢牢锁死 Stage 1
    model.train()

    if model.uses_stage1:
        assert not model.revin.training
        assert not model.spatial_encoder.training
        if model.quantizer is not None:
            assert not model.quantizer.training
            cb_before = model.quantizer.embedding.weight.detach().clone()
            prob_before = model.quantizer.embed_prob.detach().clone()
        enc_weight_before = next(model.spatial_encoder.parameters()).detach().clone()

    # 执行 2 步完整训练优化
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-4)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = model(feat, prior)
        loss, main_loss, aux_loss = model.compute_loss(out, target_5d)
        assert torch.isfinite(loss) and torch.isfinite(main_loss) and torch.isfinite(aux_loss)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            model.trainable_parameters(), 1.0, error_if_nonfinite=True
        )
        assert float(gn) > 0.0
        opt.step()

    # 验证冻结参数与码本（含 embed_prob 缓冲区）逐比特零变化
    if model.uses_stage1:
        assert torch.equal(enc_weight_before, next(model.spatial_encoder.parameters()).detach())
        if model.quantizer is not None:
            assert torch.equal(cb_before, model.quantizer.embedding.weight.detach())
            assert torch.equal(prob_before, model.quantizer.embed_prob.detach())

    # 验证动态因子收益分解恒等式：y_pred == alpha + prior_contrib + latent_contrib
    model.eval()
    with torch.no_grad():
        out_eval = model(feat, prior)
        recon_pred = out_eval.alpha + out_eval.prior_contrib + out_eval.latent_contrib
        assert float((out_eval.y_pred - recon_pred).abs().max()) < 1e-6

        # 若为 wo_prior，剧烈扰动先验因子必须产生严格 0.0 变化
        if variant == "wo_prior":
            out_shocked = model(feat, prior + 100.0)
            assert float((out_eval.y_pred - out_shocked.y_pred).abs().max()) == 0.0
            assert float(out_eval.prior_contrib.abs().max()) == 0.0


def test_causal_temporal_block_zero_future_leakage():
    """验证自回归 RoPE 块满足严格因果性：修改 t>=12 的未来输入不得影响 t<12 的任意输出。"""
    torch.manual_seed(7)
    block = RotaryTemporalBlock(
        d_model=64, num_heads=2, dim_feedforward=128, dropout=0.0, is_causal=True
    ).eval()
    x = torch.randn(16, 21, 64)
    x_perturbed = x.clone()
    # 对时间步 12 及之后施加大幅扰动
    x_perturbed[:, 12:, :] += 50.0

    with torch.no_grad():
        y_base = block(x)
        y_pert = block(x_perturbed)

    # 历史位置 0..11 的输出必须逐元素严格不变（误差 < 1e-6）
    assert float((y_base[:, :12, :] - y_pert[:, :12, :]).abs().max()) < 1e-6
    # 位置 12 及之后应当发生明显变化
    assert float((y_base[:, 12:, :] - y_pert[:, 12:, :]).abs().max()) > 1.0


def test_moe_gating_invariants_and_exact_combination():
    """验证结构条件 MoE 满足 Top-k 稀疏性、行和为 1，且向量化组合与逐专家循环严格等价。"""
    torch.manual_seed(99)
    moe = StructureConditionedMoE(
        gate_dim=128, expert_in_dim=64, expert_out_dim=64, num_experts=4, top_k=2
    )
    x = torch.randn(100, 64)
    z = torch.randn(100, 128)

    # 1. 训练模式检查可微负载均衡损失有限性
    moe.train()
    y_tr, bal_tr, gates_tr = moe(x, z)
    assert torch.isfinite(y_tr).all() and torch.isfinite(bal_tr)
    assert torch.allclose(gates_tr.sum(dim=1), torch.ones(100), atol=1e-6)
    assert torch.all((gates_tr > 0).sum(dim=1) == 2)

    # 2. 评估模式逐元素对比向量化 einsum 与显式逐专家加权循环
    moe.eval()
    with torch.no_grad():
        y_vec, _, gates_ev = moe(x, z)
        y_loop = torch.zeros_like(y_vec)
        for idx, expert in enumerate(moe.experts):
            y_loop = y_loop + gates_ev[:, idx : idx + 1] * expert(x)
        assert float((y_vec - y_loop).abs().max()) < 1e-6


def test_precomputed_stage1_latent_exact_equivalence(
    cfg: PRISMVQConfig,
    synthetic_day: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    pretrained_stage1_states: dict[str, dict[str, torch.Tensor]],
):
    """验证离线预缓存 z_q 前向加速与实时执行冻结 Stage 1 结果逐比特一致（max_diff == 0）。"""
    feat, prior, _, _ = synthetic_day
    torch.manual_seed(0)
    model = PRISMVQModel(cfg, variant="full", stage1_state_dict=pretrained_stage1_states["vq"]).eval()
    with torch.no_grad():
        cached_z = model.extract_stage1_latent(feat)
        out_live = model(feat, prior, precomputed_z_q=None)
        out_cached = model(feat, prior, precomputed_z_q=cached_z)
        assert float((out_live.y_pred - out_cached.y_pred).abs().max()) == 0.0
        assert float((out_live.aux_loss - out_cached.aux_loss).abs().max()) == 0.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="仅在 Apple Silicon MPS 设备运行")
def test_cpu_vs_mps_numerical_parity_immune_to_mha_fastpath(
    cfg: PRISMVQConfig,
    pretrained_stage1_states: dict[str, dict[str, torch.Tensor]],
):
    """验证在默认开启 MHA fastpath 情况下，重构版 Stage 1 & Stage 2 在 CPU 与 MPS 上精确一致。"""
    # 故意保持 PyTorch 默认 MHA fastpath=True，证明显式 PreRMSNormCrossAssetBlock 天然免疫官方 Bug #1
    torch.backends.mha.set_fastpath_enabled(True)
    gen = torch.Generator().manual_seed(2026)
    feat = torch.randn(300, 20, 158, generator=gen)
    prior = torch.randn(1, 13, generator=gen).expand(300, -1).clone()

    # 1. Stage 1 跨股票编码与量化索引一致性
    s1_cpu = SpatialRepresentationModel(cfg, use_vq=True).eval()
    s1_cpu.load_state_dict(copy.deepcopy(pretrained_stage1_states["vq"]))
    s1_mps = SpatialRepresentationModel(cfg, use_vq=True).to("mps").eval()
    s1_mps.load_state_dict(copy.deepcopy(pretrained_stage1_states["vq"]))

    with torch.no_grad():
        zc_cpu, idx_cpu = s1_cpu.encode_latent(feat)
        zc_mps, idx_mps = s1_mps.encode_latent(feat.to("mps"))
        assert float((zc_cpu - zc_mps.cpu()).abs().max()) < 1e-5
        assert torch.equal(idx_cpu, idx_mps.cpu()), "CPU 与 MPS 300 只股票码字分配必须完全一致"

    # 2. Stage 2 全链路推理一致性
    torch.manual_seed(0)
    s2_cpu = PRISMVQModel(cfg, variant="full", stage1_state_dict=pretrained_stage1_states["vq"]).eval()
    s2_mps = PRISMVQModel(cfg, variant="full", stage1_state_dict=pretrained_stage1_states["vq"]).to("mps").eval()
    s2_mps.load_state_dict(copy.deepcopy(s2_cpu.state_dict()))

    with torch.no_grad():
        y_cpu = s2_cpu(feat, prior).y_pred
        y_mps = s2_mps(feat.to("mps"), prior.to("mps")).y_pred.cpu()
        assert float((y_cpu - y_mps).abs().max()) < 1e-5
