#!/usr/bin/env python3
"""Run standardized RTX 5080 benchmarks for Tracks 5, 6, and 7."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from rsilab.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from rsilab.data import build_dataloaders
from rsilab.engine import train
from rsilab.models import build_model
from rsilab.models.speculative_gpt import benchmark_head_pruning, train_speculative_head
from rsilab.utils import console, resolve_device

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
    batch_size: int = 32,
    grad_accum_steps: int = 2,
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
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            lr=lr,
            min_lr_ratio=0.1,
            weight_decay=0.1,
            warmup_steps=60,
            precision="bf16",
            compile_model=False,
            eval_interval=100,
            eval_batches=16,
            log_interval=200,
            save_interval=max_steps,
            use_tensorboard=False,
        ),
    )


def main() -> None:
    results: dict[str, dict] = {}
    dev = resolve_device("auto")

    # 5. Track 5 — BitNet 1.58-bit Ternary QAT + Structural Mixed Precision + Micro-MoE
    console.rule("[bold cyan]5. Track 5: BitNet 1.58-bit Ternary & Sparse Micro-MoE[/bold cyan]")
    bitnet_cfg = make_fineweb_cfg(
        "fw_t5_bitnet_158_6L",
        "bitnet_gpt",
        n_layer=6,
        extra={"keep_ends_bf16": True, "num_experts": 0},
        lr=1.2e-3,  # BitNet QAT benefits from slightly higher LR
    )
    results["fw_t5_bitnet_158_6L"] = train(bitnet_cfg)

    # Compute exact post-training quantization & sparsity stats from best.pt
    ckpt = torch.load(
        Path(results["fw_t5_bitnet_158_6L"]["run_dir"]) / "best.pt",
        map_location=dev.device,
        weights_only=False,
    )
    m_bit = build_model(bitnet_cfg.model).to(dev.device)
    m_bit.load_state_dict(ckpt["model_state_dict"])
    results["fw_t5_bitnet_158_6L"]["quant_stats"] = m_bit.quantization_stats()  # type: ignore[attr-defined]
    del m_bit
    torch.cuda.empty_cache()

    bitmoe_cfg = make_fineweb_cfg(
        "fw_t5_bitnet_moe_6L",
        "bitnet_gpt",
        n_layer=6,
        extra={"keep_ends_bf16": True, "num_experts": 8, "top_k_experts": 2, "moe_aux_weight": 0.01},
        lr=1.2e-3,
    )
    results["fw_t5_bitnet_moe_6L"] = train(bitmoe_cfg)
    ckpt_moe = torch.load(
        Path(results["fw_t5_bitnet_moe_6L"]["run_dir"]) / "best.pt",
        map_location=dev.device,
        weights_only=False,
    )
    m_moe = build_model(bitmoe_cfg.model).to(dev.device)
    m_moe.load_state_dict(ckpt_moe["model_state_dict"])
    results["fw_t5_bitnet_moe_6L"]["quant_stats"] = m_moe.quantization_stats()  # type: ignore[attr-defined]
    del m_moe
    torch.cuda.empty_cache()

    # 6. Track 6 — Block Diffusion (BD3-LM, block_size=16) + Test-Time Compute Denoising Sweep
    console.rule("[bold cyan]6. Track 6: Block Diffusion (BD3-LM) & Denoising Schedule[/bold cyan]")
    bd_cfg = make_fineweb_cfg(
        "fw_t6_block_diffusion_6L",
        "block_diffusion_gpt",
        n_layer=6,
        extra={"block_size": 16, "min_mask_rate": 0.1, "max_mask_rate": 1.0},
        batch_size=16,
        grad_accum_steps=4,  # Keep 16,384 tok/step while fitting 2T attention cleanly in VRAM
        lr=8e-4,
    )
    results["fw_t6_block_diffusion_6L"] = train(bd_cfg)

    # Evaluate test-time compute lever: 1, 2, 4, 8, 16 parallel denoising steps per 16-token block
    ckpt_bd = torch.load(
        Path(results["fw_t6_block_diffusion_6L"]["run_dir"]) / "best.pt",
        map_location=dev.device,
        weights_only=False,
    )
    m_bd = build_model(bd_cfg.model).to(dev.device).eval()
    m_bd.load_state_dict(ckpt_bd["model_state_dict"])
    _, val_loader = build_dataloaders(bd_cfg.data, vocab_size=bd_cfg.model.vocab_size, batch_size=16, seed=1337)
    val_x, _ = next(iter(val_loader))
    val_x = val_x.to(dev.device)
    denoise_sweep: list[dict[str, float]] = []
    for steps in [1, 2, 4, 8, 16]:
        if dev.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=dev.device.type, dtype=torch.bfloat16, enabled=dev.is_cuda):
            stat = m_bd.evaluate_denoising_schedule(val_x, denoise_steps=steps)  # type: ignore[attr-defined]
        if dev.is_cuda:
            torch.cuda.synchronize()
        stat["latency_ms_per_batch"] = (time.perf_counter() - t0) * 1000.0
        denoise_sweep.append(stat)
        console.print(
            f"  [cyan]Denoise steps={steps:2d}[/cyan] | block_nll={stat['block_nll']:.3f} | "
            f"block_ppl={stat['block_ppl']:.1f} | block_acc={stat['block_acc']*100:.2f}% | "
            f"{stat['latency_ms_per_batch']:.1f} ms"
        )
    results["t6_denoise_sweep"] = {"rows": denoise_sweep}
    del m_bd
    torch.cuda.empty_cache()

    # 7. Track 7 — Surgery & Integrated Speculative Decoding (Zero Pretraining on frozen fw_baseline_6L!)
    console.rule("[bold cyan]7. Track 7: Surgery (Speculative Head + Structured Pruning)[/bold cyan]")
    part1_path = Path(OUT_DIR) / "part1_results.json"
    part1 = json.loads(part1_path.read_text(encoding="utf-8"))
    base_dir = Path(part1["fw_baseline_6L"]["run_dir"])
    base_ckpt = torch.load(base_dir / "best.pt", map_location=dev.device, weights_only=False)
    base_cfg = ExperimentConfig.from_dict(base_ckpt["config"])
    base_model = build_model(base_cfg.model).to(dev.device).eval()
    base_model.load_state_dict(base_ckpt["model_state_dict"])

    train_loader, val_loader_base = build_dataloaders(
        base_cfg.data, vocab_size=base_cfg.model.vocab_size, batch_size=32, seed=1337
    )
    _, spec_metrics = train_speculative_head(
        base_model,  # type: ignore[arg-type]
        train_loader=train_loader,
        val_loader=val_loader_base,
        device=dev.device,
        num_draft=4,
        steps=400,
        lr=2e-3,
    )
    console.print(
        f"  [green]Speculative Graft OK[/green] | overhead={spec_metrics['adapter_overhead_pct']:.2f}% | "
        f"offset_acc={[round(a*100, 1) for a in spec_metrics['offset_acc']]}% | "
        f"E[tok/step]={spec_metrics['expected_tokens_per_step']:.2f} | "
        f"wall speedup={spec_metrics['wall_clock_speedup']:.2f}x | "
        f"exact_match={spec_metrics['exact_output_match']}"
    )
    results["t7_speculative"] = spec_metrics

    prune_rows = benchmark_head_pruning(
        base_model,  # type: ignore[arg-type]
        val_loader=val_loader_base,
        device=dev.device,
        prune_ratios=[0.0, 0.111, 0.222, 0.333, 0.5],
        eval_batches=16,
    )
    for row in prune_rows:
        console.print(
            f"  [magenta]Pruned {row['prune_ratio']*100:4.1f}%[/magenta] "
            f"({int(row['heads_pruned'])}/{int(row['total_heads'])} heads) | "
            f"val_loss={row['val_loss']:.4f} | val_ppl={row['val_ppl']:.1f}"
        )
    results["t7_pruning"] = {"rows": prune_rows}

    out_path = Path(OUT_DIR) / "part2_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    console.print(f"[bold green]Part 2 benchmarks complete! Saved to {out_path}[/bold green]")


if __name__ == "__main__":
    main()
