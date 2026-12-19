#!/usr/bin/env python3
"""Run standardized RTX 5080 benchmarks for Baseline + Tracks 1, 2, 3, and 4."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from rsilab.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from rsilab.engine import train
from rsilab.models import build_model
from rsilab.utils import console

OUT_DIR = "runs/bench_suite"


def make_fineweb_cfg(
    run_name: str,
    arch: str,
    n_layer: int = 6,
    d_model: int = 384,
    n_head: int = 6,
    extra: dict | None = None,
    max_steps: int = 1000,
    lr: float = 8e-4,
    compile_model: bool = False,
) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            arch=arch,
            vocab_size=50304,
            n_layer=n_layer,
            n_head=n_head,
            n_kv_head=n_head,
            d_model=d_model,
            max_seq_len=256,
            dropout=0.0,
            tie_embeddings=True,
            qk_norm=True,
            extra=extra or {},
        ),
        data=DataConfig(
            source="memmap",
            data_dir="data/fineweb-edu-25m",
            seq_len=256,
            tokenizer="gpt2",
            num_workers=2,
        ),
        train=TrainConfig(
            run_name=run_name,
            output_dir=OUT_DIR,
            seed=1337,
            max_steps=max_steps,
            batch_size=32,
            grad_accum_steps=2,  # 16,384 tok/step -> 16.4M tokens in 1000 steps
            lr=lr,
            min_lr_ratio=0.1,
            weight_decay=0.1,
            warmup_steps=60,
            precision="bf16",
            compile_model=compile_model,
            eval_interval=100,
            eval_batches=16,
            log_interval=200,
            save_interval=1000,
            use_tensorboard=False,
        ),
    )


def make_byte_cfg(
    run_name: str,
    arch: str,
    n_layer: int = 6,
    d_model: int = 384,
    n_head: int = 6,
    extra: dict | None = None,
    max_steps: int = 1000,
    lr: float = 1e-3,
) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            arch=arch,
            vocab_size=256,
            n_layer=n_layer,
            n_head=n_head,
            n_kv_head=n_head,
            d_model=d_model,
            max_seq_len=512,
            dropout=0.0,
            tie_embeddings=True,
            qk_norm=True,
            extra=extra or {},
        ),
        data=DataConfig(
            source="memmap",
            data_dir="data/fineweb-edu-bytes",
            seq_len=512,
            tokenizer="utf8-bytes",
            num_workers=2,
        ),
        train=TrainConfig(
            run_name=run_name,
            output_dir=OUT_DIR,
            seed=1337,
            max_steps=max_steps,
            batch_size=32,
            grad_accum_steps=2,  # 32,768 bytes/step -> 32.8M bytes in 1000 steps
            lr=lr,
            min_lr_ratio=0.1,
            weight_decay=0.1,
            warmup_steps=60,
            precision="bf16",
            compile_model=False,
            eval_interval=100,
            eval_batches=16,
            log_interval=200,
            save_interval=1000,
            use_tensorboard=False,
        ),
    )


def measure_ttt_kv_memory_scaling() -> list[dict[str, float]]:
    """Analytically & empirically quantify KV-cache vs O(1) Fast-Weight state across context lengths."""
    seq_lens = [256, 512, 1024, 2048, 4096, 8192, 16384]
    n_layer = 6
    n_head = 6
    head_dim = 64
    bytes_bf16 = 2
    rows: list[dict[str, float]] = []
    for t in seq_lens:
        # Standard Transformer KV cache (batch=1): 2 (K,V) * L * H * T * D * 2 bytes
        kv_mb = (2 * n_layer * n_head * t * head_dim * bytes_bf16) / (1024**2)
        # Pure DeltaNet/TTT O(1) state (batch=1): L * H * D * D * 4 bytes (fp32 state)
        ttt_mb = (n_layer * n_head * head_dim * head_dim * 4) / (1024**2)
        # Hybrid 2:1 (4 TTT layers + 2 SWA layers capped at window=64)
        hybrid_mb = (
            (4 * n_head * head_dim * head_dim * 4)
            + (2 * 2 * n_head * min(t, 64) * head_dim * bytes_bf16)
        ) / (1024**2)
        rows.append(
            {
                "seq_len": float(t),
                "transformer_kv_mb": kv_mb,
                "ttt_pure_state_mb": ttt_mb,
                "ttt_hybrid_state_mb": hybrid_mb,
            }
        )
    return rows


def run_or_load(cfg: ExperimentConfig) -> dict:
    """Reuse an already completed run with matching run_name if summary.json exists."""
    matches = sorted(Path(OUT_DIR).glob(f"*_{cfg.train.run_name}/summary.json"))
    if matches:
        data = json.loads(matches[-1].read_text(encoding="utf-8"))
        console.print(
            f"[yellow]Reusing completed run:[/yellow] {Path(data['run_dir']).name} "
            f"(best_val_loss={data['best_val_loss']:.4f})"
        )
        return data
    return train(cfg)


def main() -> None:
    results: dict[str, dict] = {}
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    # 0. Reference Baselines on FineWeb-Edu (6L full + 4L compact)
    console.rule("[bold cyan]0. FineWeb-Edu Baselines (6L & 4L)[/bold cyan]")
    results["fw_baseline_6L"] = run_or_load(make_fineweb_cfg("fw_baseline_6L", "baseline_gpt", n_layer=6))
    results["fw_baseline_4L"] = run_or_load(make_fineweb_cfg("fw_baseline_4L", "baseline_gpt", n_layer=4))

    # 1. Track 1 — Looped / Recurrent Depth on FineWeb-Edu (3Lx2 & 2Lx3 = depth 6)
    console.rule("[bold cyan]1. Track 1: LoopedGPT on FineWeb-Edu[/bold cyan]")
    results["fw_t1_looped_3Lx2"] = run_or_load(
        make_fineweb_cfg(
            "fw_t1_looped_3Lx2",
            "looped_gpt",
            n_layer=3,
            extra={"num_loops": 2, "inject_input": True, "use_adaln": True},
        )
    )
    results["fw_t1_looped_2Lx3"] = run_or_load(
        make_fineweb_cfg(
            "fw_t1_looped_2Lx3",
            "looped_gpt",
            n_layer=2,
            extra={"num_loops": 3, "inject_input": True, "use_adaln": True},
        )
    )

    # 2. Track 2 — Brain vs Hard Drive (PKM on 4L brain vs 4L & 6L dense baselines)
    console.rule("[bold cyan]2. Track 2: PKM (Brain + Sparse Cold Memory) on FineWeb-Edu[/bold cyan]")
    results["fw_t2_pkm_4L"] = run_or_load(
        make_fineweb_cfg(
            "fw_t2_pkm_4L",
            "pkm_gpt",
            n_layer=4,
            extra={
                "pkm_n_keys": 128,  # 16,384 slots per PKM layer
                "pkm_k_dim": 128,
                "pkm_v_dim": 384,
                "pkm_heads": 4,
                "pkm_top_k": 16,
                "pkm_layers": [1, 2],  # 32,768 total slots = ~12.6M cold memory params
            },
        )
    )

    # 3. Track 3 — Dynamic Entropy Patching (Byte-level vs Byte Baseline)
    console.rule("[bold cyan]3. Track 3: Dynamic Entropy Patching (Byte-Level FineWeb-Edu)[/bold cyan]")
    results["byte_baseline_6L"] = run_or_load(make_byte_cfg("byte_baseline_6L", "baseline_gpt", n_layer=6))
    results["byte_t3_entropy_patch_6L"] = run_or_load(
        make_byte_cfg(
            "byte_t3_entropy_patch_6L",
            "entropy_patch_gpt",
            n_layer=6,
            extra={
                "entropy_threshold": 1.6,
                "max_patch_len": 6,
                "local_dim": 192,
                "local_layers": 1,
                "entropy_loss_weight": 0.25,
            },
        )
    )

    # 4. Track 4 — Fast Weights / TTT (DeltaNet Pure & Hybrid 2:1 on FineWeb-Edu + MQAR)
    console.rule("[bold cyan]4. Track 4: Fast Weights / DeltaNet TTT[/bold cyan]")
    results["fw_t4_ttt_pure_6L"] = run_or_load(
        make_fineweb_cfg(
            "fw_t4_ttt_pure_6L",
            "ttt_gpt",
            n_layer=6,
            extra={"hybrid_window_every": 0},
            max_steps=400,
        )
    )
    results["fw_t4_ttt_hybrid_6L"] = run_or_load(
        make_fineweb_cfg(
            "fw_t4_ttt_hybrid_6L",
            "ttt_gpt",
            n_layer=6,
            extra={"hybrid_window_every": 3, "window_size": 64},
            max_steps=400,
        )
    )

    # Also test pure O(1) DeltaNet on MQAR synthetic benchmark (8 KV pairs, T=64)!
    mqar_ttt_cfg = ExperimentConfig(
        model=ModelConfig(
            arch="ttt_gpt",
            vocab_size=64,
            n_layer=2,
            n_head=4,
            d_model=128,
            max_seq_len=64,
            extra={"hybrid_window_every": 0},
        ),
        data=DataConfig(
            source="synthetic_mqar",
            seq_len=64,
            num_workers=2,
            synthetic_kwargs={"num_kv_pairs": 8, "train_samples": 60000, "val_samples": 2000},
        ),
        train=TrainConfig(
            run_name="mqar_t4_ttt_pure_2L",
            output_dir=OUT_DIR,
            seed=1337,
            max_steps=800,
            batch_size=128,
            lr=2.0e-3,
            weight_decay=0.05,
            warmup_steps=40,
            precision="bf16",
            compile_model=False,
            eval_interval=200,
            eval_batches=16,
            log_interval=200,
            save_interval=800,
            use_tensorboard=False,
        ),
    )
    results["mqar_t4_ttt_pure_2L"] = run_or_load(mqar_ttt_cfg)
    results["t4_memory_scaling"] = {"rows": measure_ttt_kv_memory_scaling()}

    # Quick sanity check that PKM cold params are recorded explicitly
    pkm_cfg = make_fineweb_cfg(
        "tmp",
        "pkm_gpt",
        n_layer=4,
        extra={"pkm_n_keys": 128, "pkm_k_dim": 128, "pkm_v_dim": 384, "pkm_heads": 4, "pkm_top_k": 16, "pkm_layers": [1, 2]},
    )
    pkm_m = build_model(pkm_cfg.model)
    cold_params = sum(m.values.weight.numel() for m in pkm_m.pkm_modules.values())  # type: ignore[attr-defined]
    results["fw_t2_pkm_4L"]["pkm_cold_params"] = int(cold_params)
    results["fw_t2_pkm_4L"]["pkm_active_pct"] = 100.0 * 16 / (128 * 128)
    del pkm_m
    torch.cuda.empty_cache()

    out_path = Path(OUT_DIR) / "part1_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    console.print(f"[bold green]Part 1 benchmarks complete! Saved to {out_path}[/bold green]")


if __name__ == "__main__":
    main()
