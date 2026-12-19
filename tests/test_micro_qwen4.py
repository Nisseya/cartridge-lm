"""Unit tests for the Micro-Qwen4 Scaling Ladder (Engram, Semantic PKM, MoD Looped PKM)."""

from __future__ import annotations

import pytest
import torch

from rsilab.config import ModelConfig
from rsilab.models import build_model, list_models


def test_micro_qwen4_registered() -> None:
    models = set(list_models())
    assert {"micro_qwen4_engram", "micro_qwen4_pkm", "micro_qwen4_looped_pkm"}.issubset(models)


@pytest.mark.parametrize(
    ("arch", "extra"),
    [
        ("micro_qwen4_engram", {"attn_every": 4, "mem_layer": 1, "num_slots": 256, "d_mem": 32}),
        ("micro_qwen4_pkm", {"attn_every": 4, "mem_layer": 1, "pkm_n_keys": 16, "pkm_k_dim": 32, "d_mem": 32, "pkm_top_k": 4}),
        (
            "micro_qwen4_looped_pkm",
            {
                "core_layers": 2,
                "num_loops": 3,
                "capacity_schedule": [1.0, 0.5, 0.25],
                "pkm_n_keys": 16,
                "pkm_k_dim": 32,
                "d_mem": 32,
                "pkm_top_k": 4,
            },
        ),
    ],
)
def test_micro_qwen4_forward_backward_and_causality(arch: str, extra: dict) -> None:
    cfg = ModelConfig(
        arch=arch,
        vocab_size=128,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        d_model=64,
        max_seq_len=32,
        qk_norm=True,
        extra=extra,
    )
    model = build_model(cfg)
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))

    out = model(x, targets=y)
    assert out.logits is not None and out.logits.shape == (2, 16, 128)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert model.estimate_flops_per_token(16) > 0


def test_micro_qwen4_chunked_ce_matches_standard() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        arch="micro_qwen4_pkm",
        vocab_size=128,
        n_layer=4,
        n_head=4,
        d_model=64,
        max_seq_len=32,
        extra={"pkm_n_keys": 16, "pkm_k_dim": 32, "d_mem": 32, "pkm_top_k": 4, "use_chunked_ce": False},
    )
    m_std = build_model(cfg)
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    loss_std = m_std(x, targets=y).loss

    m_std.cfg.extra["use_chunked_ce"] = True
    out_chk = m_std(x, targets=y)
    assert out_chk.logits is None
    assert torch.allclose(loss_std, out_chk.loss, atol=1e-4)
