"""Unit tests for Track 1 LoopedGPT (recurrent-depth Transformer)."""

from __future__ import annotations

import torch

from rsilab.config import ModelConfig
from rsilab.models import build_model, list_models


def test_looped_gpt_registered_and_forward_backward() -> None:
    assert "looped_gpt" in list_models()

    cfg = ModelConfig(
        arch="looped_gpt",
        vocab_size=128,
        n_layer=2,
        n_head=4,
        d_model=64,
        max_seq_len=32,
        extra={
            "num_loops": 4,
            "max_loops": 8,
            "inject_input": True,
            "loop_lora_rank": 8,
            "deep_supervision": True,
            "deep_sup_weight": 0.2,
        },
    )
    model = build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))

    out = model(x, targets=y)
    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.aux_loss is not None and torch.isfinite(out.aux_loss)
    assert out.metrics["effective_depth"] == 8.0

    (out.loss + out.aux_loss).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)

    # Test-time compute scaling: can run with more loops than trained (up to max_loops)
    with torch.no_grad():
        out_extra = model(x, num_loops=6)
    assert out_extra.metrics["effective_depth"] == 12.0


def test_looped_flops_scales_with_loops() -> None:
    cfg_1 = ModelConfig(arch="looped_gpt", vocab_size=64, n_layer=2, n_head=2, d_model=64, extra={"num_loops": 1})
    cfg_4 = ModelConfig(arch="looped_gpt", vocab_size=64, n_layer=2, n_head=2, d_model=64, extra={"num_loops": 4})
    m1 = build_model(cfg_1)
    m4 = build_model(cfg_4)
    ratio = m4.estimate_flops_per_token(64) / m1.estimate_flops_per_token(64)
    assert abs(ratio - 4.0) < 1e-6
