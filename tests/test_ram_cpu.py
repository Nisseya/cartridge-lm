"""Unit tests for Exact-WY Householder Gated DeltaNet and MicroQwen4RamCpu."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rsilab.config import ModelConfig
from rsilab.kernels import exact_wy_gated_delta_rule
from rsilab.models import build_model


def _naive_gated_delta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    b, t, h, d = q.shape
    s = torch.zeros((b, h, d, d), device=q.device, dtype=torch.float32)
    outs = []
    for i in range(t):
        qi = q[:, i].float()
        ki = k[:, i].float()
        vi = v[:, i].float()
        ai = alpha[:, i].float().unsqueeze(-1).unsqueeze(-1)
        bi = beta[:, i].float().unsqueeze(-1)
        s = ai * s
        pred = torch.einsum("bhd,bhde->bhe", ki, s)
        s = s + torch.einsum("bhd,bhe->bhde", ki, bi * (vi - pred))
        outs.append(torch.einsum("bhd,bhde->bhe", qi, s))
    return torch.stack(outs, dim=1).to(q.dtype)


@pytest.mark.parametrize("beta_scale", [1.0, 2.0])
def test_exact_wy_matches_naive_recurrence(beta_scale: float) -> None:
    torch.manual_seed(0)
    b, t, h, d = 2, 130, 3, 32  # non-multiple of chunk_size=64 to test padding too
    q0 = F.normalize(torch.randn(b, t, h, d), p=2, dim=-1)
    k0 = F.normalize(torch.randn(b, t, h, d), p=2, dim=-1)
    v0 = torch.randn(b, t, h, d) * 0.5
    a0 = torch.sigmoid(torch.randn(b, t, h) + 2.0)
    b0 = beta_scale * torch.sigmoid(torch.randn(b, t, h))
    grad_out = torch.randn(b, t, h, d)

    qr, kr, vr, ar, br = [x.clone().detach().requires_grad_(True) for x in (q0, k0, v0, a0, b0)]
    ref = _naive_gated_delta(qr, kr, vr, ar, br)
    ref.backward(grad_out)

    qt, kt, vt, at, bt = [x.clone().detach().requires_grad_(True) for x in (q0, k0, v0, a0, b0)]
    got = exact_wy_gated_delta_rule(qt, kt, vt, at, bt, chunk_size=64)
    got.backward(grad_out)

    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
    for g_got, g_ref in [(qt.grad, qr.grad), (kt.grad, kr.grad), (vt.grad, vr.grad), (at.grad, ar.grad), (bt.grad, br.grad)]:
        assert g_got is not None and g_ref is not None
        assert torch.allclose(g_got, g_ref, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton Exact-WY test")
@pytest.mark.parametrize("beta_scale", [1.0, 2.0])
def test_exact_wy_triton_cuda_fwd_bwd_matches_naive(beta_scale: float) -> None:
    torch.manual_seed(1)
    b, t, h, d = 2, 192, 4, 64
    q0 = F.normalize(torch.randn(b, t, h, d, device="cuda"), p=2, dim=-1)
    k0 = F.normalize(torch.randn(b, t, h, d, device="cuda"), p=2, dim=-1)
    v0 = torch.randn(b, t, h, d, device="cuda") * 0.5
    a0 = torch.sigmoid(torch.randn(b, t, h, device="cuda") + 2.0)
    b0 = beta_scale * torch.sigmoid(torch.randn(b, t, h, device="cuda"))
    grad_out = torch.randn(b, t, h, d, device="cuda")

    qr, kr, vr, ar, br = [x.clone().detach().requires_grad_(True) for x in (q0, k0, v0, a0, b0)]
    ref = _naive_gated_delta(qr, kr, vr, ar, br)
    ref.backward(grad_out)

    qt, kt, vt, at, bt = [x.clone().detach().requires_grad_(True) for x in (q0, k0, v0, a0, b0)]
    got = exact_wy_gated_delta_rule(qt, kt, vt, at, bt, chunk_size=64)
    got.backward(grad_out)

    assert (got - ref).abs().max().item() < 2e-3
    for g_got, g_ref in [(qt.grad, qr.grad), (kt.grad, kr.grad), (vt.grad, vr.grad), (at.grad, ar.grad), (bt.grad, br.grad)]:
        assert g_got is not None and g_ref is not None
        assert (g_got - g_ref).abs().max().item() < 1e-2


@pytest.mark.parametrize("use_pkm,use_lora", [(False, False), (True, True)])
def test_micro_qwen4_ram_cpu_forward_backward_generate(use_pkm: bool, use_lora: bool) -> None:
    cfg = ModelConfig(
        arch="micro_qwen4_ram_cpu",
        vocab_size=128,
        n_layer=8,
        n_head=4,
        n_kv_head=2,
        d_model=64,
        max_seq_len=64,
        rope_theta=100000.0,
        extra={
            "ram_layers": 3,
            "num_loops": 3,
            "capacity_schedule": [1.0, 0.5, 0.25],
            "use_pkm": use_pkm,
            "use_lora_relay": use_lora,
            "lora_rank": 8,
            "pkm_n_keys": 16,
            "pkm_k_dim": 16,
            "d_mem": 32,
            "pkm_heads": 2,
            "pkm_top_k": 4,
            "use_chunked_ce": False,
        },
    )
    model = build_model(cfg)
    x = torch.randint(0, 128, (2, 32))
    y = torch.randint(0, 128, (2, 32))
    out = model(x, targets=y)
    assert out.loss is not None
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.tok_emb.weight.grad is not None
    assert model.estimate_flops_per_token(32) > 0

    # Test autoregressive generation
    model.eval()
    gen = model.generate(x[:1, :8], max_new_tokens=4, temperature=0.8)
    assert gen.shape == (1, 12)
