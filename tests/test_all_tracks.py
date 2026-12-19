"""Unit tests covering Tracks 2, 3, 4, 5, 6, and 7 architectures."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from rsilab.config import ModelConfig
from rsilab.models import build_model, list_models
from rsilab.models.speculative_gpt import benchmark_head_pruning, train_speculative_head


def test_all_architectures_registered() -> None:
    models = set(list_models())
    expected = {
        "baseline_gpt",
        "looped_gpt",
        "pkm_gpt",
        "entropy_patch_gpt",
        "ttt_gpt",
        "bitnet_gpt",
        "block_diffusion_gpt",
    }
    assert expected.issubset(models)


@pytest.mark.parametrize(
    ("arch", "vocab", "extra"),
    [
        ("pkm_gpt", 128, {"pkm_n_keys": 16, "pkm_k_dim": 32, "pkm_top_k": 4, "pkm_heads": 2}),
        ("entropy_patch_gpt", 256, {"entropy_threshold": 2.0, "max_patch_len": 4, "local_dim": 32}),
        ("ttt_gpt", 128, {"hybrid_window_every": 2, "window_size": 8}),
        ("ttt_gpt", 128, {"hybrid_window_every": 0}),
        ("bitnet_gpt", 128, {"keep_ends_bf16": True, "num_experts": 0}),
        ("bitnet_gpt", 128, {"keep_ends_bf16": False, "num_experts": 4, "top_k_experts": 2}),
        ("block_diffusion_gpt", 128, {"block_size": 8}),
    ],
)
def test_track_forward_backward_and_flops(arch: str, vocab: int, extra: dict) -> None:
    cfg = ModelConfig(
        arch=arch,
        vocab_size=vocab,
        n_layer=2,
        n_head=4,
        d_model=64,
        max_seq_len=32,
        extra=extra,
    )
    model = build_model(cfg)
    x = torch.randint(0, vocab, (2, 16))
    y = torch.randint(0, vocab, (2, 16))

    out = model(x, targets=y)
    assert out.logits.shape == (2, 16, vocab)
    assert out.loss is not None and torch.isfinite(out.loss)

    total_loss = out.loss + (out.aux_loss if out.aux_loss is not None else 0.0)
    total_loss.backward()
    assert model.estimate_flops_per_token(16) > 0


def test_bitnet_quantization_stats() -> None:
    cfg = ModelConfig(arch="bitnet_gpt", vocab_size=128, n_layer=3, n_head=4, d_model=64, max_seq_len=32)
    model = build_model(cfg)
    stats = model.quantization_stats()
    assert 0.0 < stats["ternary_pct"] < 100.0
    assert stats["size_mb_compressed"] < stats["size_mb_bf16"]


def test_block_diffusion_denoising_schedule() -> None:
    cfg = ModelConfig(
        arch="block_diffusion_gpt",
        vocab_size=64,
        n_layer=2,
        n_head=4,
        d_model=64,
        max_seq_len=32,
        extra={"block_size": 8},
    )
    model = build_model(cfg)
    tokens = torch.randint(0, 64, (2, 16))
    res = model.evaluate_denoising_schedule(tokens, denoise_steps=4)
    assert res["denoise_steps"] == 4.0
    assert res["block_nll"] > 0.0


def test_track7_speculative_and_pruning() -> None:
    cfg = ModelConfig(arch="baseline_gpt", vocab_size=64, n_layer=2, n_head=4, d_model=64, max_seq_len=32)
    base = build_model(cfg)
    x = torch.randint(0, 64, (16, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    loader = DataLoader(TensorDataset(x, y), batch_size=4)

    _, spec_metrics = train_speculative_head(
        base,
        train_loader=loader,
        val_loader=loader,
        device=torch.device("cpu"),
        num_draft=3,
        steps=2,
    )
    assert spec_metrics["exact_output_match"] is True
    assert len(spec_metrics["offset_acc"]) == 3

    prune_res = benchmark_head_pruning(
        base,
        val_loader=loader,
        device=torch.device("cpu"),
        prune_ratios=[0.0, 0.25],
        eval_batches=2,
    )
    assert len(prune_res) == 2
