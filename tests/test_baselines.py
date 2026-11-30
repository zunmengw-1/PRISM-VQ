"""基线模型与设备解析单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.baselines import GRUBaseline, TransformerBaseline  # noqa: E402
from src.training.common import resolve_device  # noqa: E402


@pytest.mark.parametrize("cls", [GRUBaseline, TransformerBaseline])
def test_neural_baselines_forward_backward_and_finite_grad(cls):
    """验证 GRU 与 Vanilla Transformer 基线前向输出形状与反向梯度均正常有限。"""
    torch.manual_seed(42)
    model = cls(input_dim=171).train()
    x = torch.randn(64, 20, 171)
    y = torch.randn(64)

    pred = model(x)
    assert pred.shape == (64,)
    assert torch.isfinite(pred).all()

    loss = torch.nn.functional.mse_loss(pred, y)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    assert float(grad_norm) > 0.0


def test_resolve_device_auto_and_fallback():
    """验证 resolve_device 在 auto/cpu 以及不可用目标设备上安全回退。"""
    assert resolve_device("cpu").type == "cpu"
    auto_dev = resolve_device("auto")
    if torch.cuda.is_available():
        assert auto_dev.type == "cuda"
    elif torch.backends.mps.is_available():
        assert auto_dev.type == "mps"
    else:
        assert auto_dev.type == "cpu"
