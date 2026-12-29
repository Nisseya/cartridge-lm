"""Tests for fused Blackwell sm_120 rowwise FP8 Triton kernels & FP8RowwiseLinear."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rsilab.kernels.fp8_rowwise import (
    FP8RowwiseLinear,
    convert_linears_to_fp8_rowwise,
    fp8_quant_colwise_transpose,
    fp8_quant_rowwise,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).norm() / b.detach().float().norm().clamp_min(1e-12))


def test_quant_kernels_exactness_and_zero_nan() -> None:
    torch.manual_seed(0)
    for m, k in [(256, 1024), (512, 2048), (128, 5632)]:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        q, s = fp8_quant_rowwise(x)
        assert q.shape == (m, k) and q.dtype == torch.float8_e4m3fn
        assert s.shape == (m,) and s.dtype == torch.float32
        rec = q.float() * s.view(-1, 1)
        assert not torch.isnan(rec).any()
        assert _rel_err(rec, x) < 0.04

        qt, st = fp8_quant_colwise_transpose(x)
        assert qt.shape == (k, m) and qt.dtype == torch.float8_e4m3fn
        assert st.shape == (k,) and st.dtype == torch.float32
        rec_t = (qt.float() * st.view(-1, 1)).t()
        assert not torch.isnan(rec_t).any()
        assert _rel_err(rec_t, x) < 0.04


def test_fp8_rowwise_linear_fwd_bwd_and_eval_fallback() -> None:
    torch.manual_seed(7)
    m, k, n = 512, 1024, 2048
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * (k**-0.5)
    dy = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

    x_ref = x.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(True)
    y_ref = F.linear(x_ref, w_ref)
    y_ref.backward(dy)

    layer = FP8RowwiseLinear(k, n, bias=False).to(device="cuda", dtype=torch.bfloat16)
    layer.weight.data.copy_(w)
    x_fp8 = x.clone().requires_grad_(True)
    y_fp8 = layer(x_fp8)
    y_fp8.backward(dy)

    assert _rel_err(y_fp8, y_ref) < 0.05
    assert _rel_err(x_fp8.grad, x_ref.grad) < 0.05
    assert _rel_err(layer.weight.grad, w_ref.grad) < 0.05

    # Eval mode must fall back bit-exact to BF16 F.linear
    layer.eval()
    with torch.no_grad():
        y_eval = layer(x[:1])
        y_bf = F.linear(x[:1], w)
    assert torch.equal(y_eval, y_bf)


def test_convert_preserves_state_dict_and_compiles() -> None:
    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_gate_up = nn.Linear(1024, 2048, bias=False)
            self.w_down = nn.Linear(2048, 1024, bias=False)
            self.lm_head = nn.Linear(1024, 2048, bias=False)  # must stay BF16

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.w_down(F.silu(self.w_gate_up(x))))

    mod = TinyBlock().to(device="cuda", dtype=torch.bfloat16)
    keys_before = list(mod.state_dict().keys())
    n_conv = convert_linears_to_fp8_rowwise(mod, min_dim=1024)
    assert n_conv == 2
    assert isinstance(mod.w_gate_up, FP8RowwiseLinear)
    assert isinstance(mod.w_down, FP8RowwiseLinear)
    assert type(mod.lm_head) is nn.Linear
    assert list(mod.state_dict().keys()) == keys_before

    compiled = torch.compile(mod)
    x = torch.randn(128, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    loss = compiled(x).float().pow(2).mean()
    loss.backward()
    assert x.grad is not None and not torch.isnan(x.grad).any()
