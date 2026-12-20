"""CPU-only unit tests for the Training Speedup Stack:
- MuonWithAuxAdam (5-step Newton-Schulz orthogonalization + hybrid param partitioning)
- WSD (Warmup-Stable-Decay) LR schedule
- Multi-Token Prediction (MTP) in MicroQwen4RamCpu
- Weight-only `init_from` transfer switching AdamW -> Muon + enabling MTP cleanly
"""

from __future__ import annotations

from pathlib import Path

import torch

from rsilab.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from rsilab.data.memmap import MultiShardMemmapDataset
from rsilab.engine import MuonWithAuxAdam, partition_muon_params, train
from rsilab.engine.muon import (
    bf16_stochastic_wd_add_,
    cast_muon_params_to_bf16,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from rsilab.engine.trainer import get_lr
from rsilab.models import build_model


def test_newton_schulz_orthogonalizes_matrix() -> None:
    torch.manual_seed(0)
    g = torch.randn(32, 64)
    q = zeropower_via_newtonschulz5(g, steps=5)
    assert q.shape == g.shape
    gram = q @ q.T
    # Singular values of quintic NS-5 cluster tightly around ~0.9-1.0 (off-diag near 0)
    off_diag = (gram - torch.diag(gram.diag())).abs().mean().item()
    assert off_diag < 0.05
    assert 0.7 < gram.diag().mean().item() < 1.2


def test_newton_schulz_batched_matches_unbatched() -> None:
    torch.manual_seed(7)
    for shape in [(4, 32, 64), (4, 64, 32), (3, 32, 32)]:
        g = torch.randn(shape)
        batched = zeropower_via_newtonschulz5_batched(g, steps=5)
        unbatched = torch.stack([zeropower_via_newtonschulz5(g[i], steps=5) for i in range(shape[0])], dim=0)
        assert torch.allclose(batched, unbatched, atol=1e-5, rtol=1e-5)


def test_wsd_lr_schedule_phases() -> None:
    cfg = ExperimentConfig(
        train=TrainConfig(
            max_steps=100,
            warmup_steps=10,
            lr=1e-3,
            min_lr_ratio=0.1,
            lr_schedule="wsd",
            wsd_decay_frac=0.2,
        )
    )
    # Warmup climbs linearly
    assert get_lr(0, cfg) < get_lr(5, cfg) < get_lr(9, cfg)
    # Stable plateau stays flat at max_lr from step 10..79
    assert abs(get_lr(10, cfg) - 1e-3) < 1e-9
    assert abs(get_lr(50, cfg) - 1e-3) < 1e-9
    assert abs(get_lr(79, cfg) - 1e-3) < 1e-9
    # Final 20% decays smoothly toward min_lr
    assert get_lr(85, cfg) < 1e-3
    assert get_lr(95, cfg) < get_lr(85, cfg)
    assert abs(get_lr(100, cfg) - 1e-4) < 1e-9


def test_muon_partition_and_step_reduces_loss() -> None:
    cfg = ModelConfig(
        arch="micro_qwen4_ram_cpu",
        vocab_size=64,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        d_model=64,
        max_seq_len=32,
        extra={
            "ram_layers": 2,
            "num_loops": 2,
            "capacity_schedule": [1.0, 0.5],
            "use_pkm": True,
            "pkm_n_keys": 8,
            "pkm_k_dim": 16,
            "d_mem": 16,
            "pkm_heads": 2,
            "pkm_top_k": 4,
            "mtp_weight": 0.3,
            "use_chunked_ce": False,
        },
    )
    torch.manual_seed(42)
    model = build_model(cfg)
    groups = partition_muon_params(model, lr=1e-3, muon_lr=2e-3, weight_decay=0.05)
    assert any(g["use_muon"] for g in groups)
    assert any(not g["use_muon"] for g in groups)

    # Verify embeddings & PKM never enter the Muon group
    muon_ids = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    assert id(model.tok_emb.weight) not in muon_ids
    assert model.pkm is not None
    assert id(model.pkm.table.weight) not in muon_ids

    opt = MuonWithAuxAdam(groups)
    x = torch.randint(0, 64, (4, 24))
    y = torch.randint(0, 64, (4, 24))

    losses = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        out = model(x, targets=y)
        assert out.loss is not None and out.aux_loss is not None
        assert "mtp_loss" in out.metrics
        (out.loss + out.aux_loss).backward()
        opt.step()
        losses.append(float(out.loss.item()))

    assert losses[-1] < losses[0] * 0.75
    # Verify state_dict round-trip
    sd = opt.state_dict()
    opt.load_state_dict(sd)


def test_init_from_switches_adamw_to_muon_and_enables_mtp(tmp_path: Path) -> None:
    """End-to-end CPU check: train 4 steps with AdamW, then branch via init_from -> Muon + WSD + MTP."""
    base_model = ModelConfig(
        arch="micro_qwen4_ram_cpu",
        vocab_size=64,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        d_model=32,
        max_seq_len=32,
        extra={
            "ram_layers": 2,
            "num_loops": 2,
            "capacity_schedule": [1.0, 0.5],
            "use_pkm": False,
            "mtp_weight": 0.0,
            "use_chunked_ce": False,
        },
    )
    data_cfg = DataConfig(
        source="synthetic_mqar",
        seq_len=32,
        num_workers=0,
        synthetic_kwargs={"num_samples": 64, "val_samples": 16, "num_kv_pairs": 4},
    )

    cfg1 = ExperimentConfig(
        model=base_model,
        data=data_cfg,
        train=TrainConfig(
            run_name="stage1_adamw",
            output_dir=str(tmp_path),
            max_steps=4,
            batch_size=4,
            lr=1e-3,
            warmup_steps=1,
            eval_interval=4,
            eval_batches=2,
            log_interval=4,
            save_interval=4,
            optimizer="adamw",
            lr_schedule="cosine",
            precision="fp32",
            device="cpu",
            use_tensorboard=False,
        ),
    )
    s1 = train(cfg1)
    ckpt = Path(s1["run_dir"]) / "best.pt"
    assert ckpt.exists()

    # Stage 2: switch optimizer AdamW -> Muon, schedule -> WSD, AND enable MTP=0.3!
    mtp_model = ModelConfig(
        arch="micro_qwen4_ram_cpu",
        vocab_size=64,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        d_model=32,
        max_seq_len=32,
        extra={**base_model.extra, "mtp_weight": 0.3},
    )
    cfg2 = ExperimentConfig(
        model=mtp_model,
        data=data_cfg,
        train=TrainConfig(
            run_name="stage2_muon_wsd_mtp",
            output_dir=str(tmp_path),
            max_steps=4,
            batch_size=4,
            lr=1e-3,
            warmup_steps=2,
            eval_interval=4,
            eval_batches=2,
            log_interval=4,
            save_interval=4,
            optimizer="muon",
            lr_schedule="wsd",
            init_from=str(ckpt),
            precision="fp32",
            device="cpu",
            use_tensorboard=False,
        ),
    )
    s2 = train(cfg2)
    assert s2["optimizer"] == "muon"
    assert s2["lr_schedule"] == "wsd"
    assert s2["best_val_loss"] < 10.0


def test_bf16_stochastic_rounding_and_multi_shard_memmap(tmp_path: Path) -> None:
    # 1. Unbiased sub-ULP BF16 stochastic rounding on CPU fallback
    torch.manual_seed(0)
    p = torch.ones(2048, dtype=torch.bfloat16)
    u = torch.ones(2048, dtype=torch.bfloat16)
    for s in range(1, 1001):
        bf16_stochastic_wd_add_(p, u, wd_mult=1.0, alpha=2e-4, seed=s)
    assert abs(p.float().mean().item() - 1.2) < 0.015

    # 2. cast_muon_params_to_bf16 leaves embeddings/PKM/norms in FP32
    mcfg = ModelConfig(
        arch="micro_qwen4_ram_cpu",
        vocab_size=64,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        d_model=32,
        max_seq_len=32,
        extra={"ram_layers": 2, "num_loops": 2, "capacity_schedule": [1.0, 0.5], "use_pkm": False},
    )
    model = build_model(mcfg)
    bf16_n, fp32_n = cast_muon_params_to_bf16(model)
    assert bf16_n > 0 and fp32_n > 0
    assert model.tok_emb.weight.dtype == torch.float32

    # 3. Extensible MultiShardMemmapDataset spanning multiple .bin files
    import numpy as np

    s0 = tmp_path / "train_000.bin"
    s1 = tmp_path / "train_001.bin"
    np.arange(500, dtype=np.uint16).tofile(s0)
    np.arange(500, 1000, dtype=np.uint16).tofile(s1)
    ds = MultiShardMemmapDataset([s0, s1], seq_len=32, deterministic_strided=True)
    assert len(ds) >= 30
    x0, y0 = ds[0]
    x_last, y_last = ds[len(ds) - 1]
    assert x0.shape == (32,) and y0.shape == (32,)
    assert int(x_last[0].item()) >= 500 and int(y_last[0].item()) == int(x_last[0].item()) + 1
