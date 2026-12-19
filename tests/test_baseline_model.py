"""Unit tests for the model registry and BaselineGPT architecture."""

from __future__ import annotations

import torch

from rsilab.config import ModelConfig
from rsilab.models import build_model, list_models


def test_registry_contains_baseline() -> None:
    assert "baseline_gpt" in list_models()


def test_baseline_forward_backward_gqa_qknorm() -> None:
    cfg = ModelConfig(
        arch="baseline_gpt",
        vocab_size=128,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        d_model=64,
        max_seq_len=32,
        qk_norm=True,
        tie_embeddings=True,
    )
    model = build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))

    out = model(x, targets=y)
    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)

    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)

    counts = model.count_parameters()
    assert counts["total"] > 0
    assert counts["non_embedding"] < counts["total"]
    assert model.estimate_flops_per_token(16) > 0


def test_baseline_generate() -> None:
    cfg = ModelConfig(vocab_size=64, n_layer=1, n_head=2, d_model=32, max_seq_len=32)
    model = build_model(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (2, 4))
    gen = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert gen.shape == (2, 10)
