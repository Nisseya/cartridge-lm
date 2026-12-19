#!/usr/bin/env python3
"""Master end-to-end RTX 5080 benchmark suite across ALL 7 architectural tracks."""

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


def run_or_load(cfg: ExperimentConfig) -> dict:
    matches = sorted(Path(OUT_DIR).glob(f"*_{cfg.train.run_name}/summary.json"))
    if matches:
        data = json.loads(matches[-1].read_text(encoding="utf-8"))
        console.print(f"[yellow]Reusing:[/yellow] {Path(data['run_dir']).name} (loss={data['best_val_loss']:.4f})")
        return data
    return train(cfg)


def make_fw_cfg(
    run_name: str,
    arch: str,
    n_layer: int = 6,
    d_model: int = 384,
    n_head: int = 6,
    extra: dict | None = None,
    max_steps: int = 600,
    batch_size: int = 32,
    grad_accum_steps: int = 2,
    lr: float = 8e-4,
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
            warmup_steps=50,
            precision="bf16",
            compile_model=False,
            eval_interval=100,
            eval_batches=16,
            log_interval=200,
            save_interval=max_steps,
            use_tensorboard=False,
        ),
    )


def make_byte_cfg(
    run_name: str,
    arch: str,
    extra: dict | None = None,
    max_steps: int = 600,
) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            arch=arch,
            vocab_size=256,
            n_layer=6,
            n_head=6,
            n_kv_head=6,
            d_model=384,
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
            grad_accum_steps=2,
            lr=1e-3,
            min_lr_ratio=0.1,
            weight_decay=0.1,
            warmup_steps=50,
            precision="bf16",
            compile_model=False,
            eval_interval=100,
            eval_batches=16,
            log_interval=200,
            save_interval=max_steps,
            use_tensorboard=False,
        ),
    )


def make_mqar_cfg(
    run_name: str,
    arch: str,
    n_layer: int,
    extra: dict | None = None,
    max_steps: int = 800,
    compile_model: bool = False,
) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            arch=arch,
            vocab_size=64,
            n_layer=n_layer,
            n_head=4,
            d_model=128,
            max_seq_len=64,
            dropout=0.0,
            tie_embeddings=True,
            extra=extra or {},
        ),
        data=DataConfig(
            source="synthetic_mqar",
            seq_len=64,
            num_workers=2,
            synthetic_kwargs={"num_kv_pairs": 8, "train_samples": 60000, "val_samples": 2000},
        ),
        train=TrainConfig(
            run_name=run_name,
            output_dir=OUT_DIR,
            seed=1337,
            max_steps=max_steps,
            batch_size=128,
            grad_accum_steps=1,
            lr=2.0e-3,
            min_lr_ratio=0.1,
            weight_decay=0.05,
            warmup_steps=40,
            precision="bf16",
            compile_model=compile_model,
            eval_interval=200,
            eval_batches=16,
            log_interval=400,
            save_interval=max_steps,
            use_tensorboard=False,
        ),
    )


def measure_kv_scaling() -> list[dict[str, float]]:
    seq_lens = [256, 512, 1024, 2048, 4096, 8192, 16384]
    n_layer, n_head, head_dim = 6, 6, 64
    rows = []
    for t in seq_lens:
        kv_mb = (2 * n_layer * n_head * t * head_dim * 2) / (1024**2)
        ttt_mb = (n_layer * n_head * head_dim * head_dim * 4) / (1024**2)
        hybrid_mb = ((4 * n_head * head_dim * head_dim * 4) + (2 * 2 * n_head * min(t, 64) * head_dim * 2)) / (1024**2)
        rows.append(
            {
                "seq_len": float(t),
                "transformer_kv_mb": kv_mb,
                "ttt_pure_state_mb": ttt_mb,
                "ttt_hybrid_state_mb": hybrid_mb,
            }
        )
    return rows


def main() -> None:
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    dev = resolve_device("auto")
    p1: dict = {}
    p2: dict = {}

    # --- 0. Reference Baselines (FineWeb-Edu) ---
    console.rule("[bold cyan]0. FineWeb-Edu Baselines (6L & 4L)[/bold cyan]")
    p1["fw_baseline_6L"] = run_or_load(make_fw_cfg("fw_baseline_6L", "baseline_gpt", n_layer=6))
    p1["fw_baseline_4L"] = run_or_load(make_fw_cfg("fw_baseline_4L", "baseline_gpt", n_layer=4))

    # --- 1. Track 1: Looped / Recurrent Depth (FineWeb-Edu + MQAR) ---
    console.rule("[bold cyan]1. Track 1: LoopedGPT (FineWeb-Edu + MQAR)[/bold cyan]")
    p1["fw_t1_looped_3Lx2"] = run_or_load(
        make_fw_cfg("fw_t1_looped_3Lx2", "looped_gpt", n_layer=3, extra={"num_loops": 2, "inject_input": True, "use_adaln": True})
    )
    p1["fw_t1_looped_2Lx3"] = run_or_load(
        make_fw_cfg("fw_t1_looped_2Lx3", "looped_gpt", n_layer=2, extra={"num_loops": 3, "inject_input": True, "use_adaln": True})
    )
    p1["mqar_baseline_1L"] = run_or_load(make_mqar_cfg("mqar_baseline_1L", "baseline_gpt", n_layer=1))
    p1["mqar_looped_1Lx2_zeroinit"] = run_or_load(
        make_mqar_cfg("mqar_looped_1Lx2_zeroinit", "looped_gpt", n_layer=1, extra={"num_loops": 2, "inject_input": True, "use_adaln": True})
    )
    p1["mqar_looped_1Lx2_lora16_z"] = run_or_load(
        make_mqar_cfg("mqar_looped_1Lx2_lora16_z", "looped_gpt", n_layer=1, extra={"num_loops": 2, "inject_input": True, "use_adaln": True, "loop_lora_rank": 16})
    )
    p1["mqar_baseline_2L"] = run_or_load(make_mqar_cfg("mqar_baseline_2L", "baseline_gpt", n_layer=2))

    # --- 2. Track 2: PKM (Brain vs Hard Drive) ---
    console.rule("[bold cyan]2. Track 2: PKM (Brain + 32,768 Cold Memory Slots)[/bold cyan]")
    pkm_extra = {"pkm_n_keys": 128, "pkm_k_dim": 128, "pkm_v_dim": 384, "pkm_heads": 4, "pkm_top_k": 16, "pkm_layers": [1, 2]}
    p1["fw_t2_pkm_4L"] = run_or_load(make_fw_cfg("fw_t2_pkm_4L", "pkm_gpt", n_layer=4, extra=pkm_extra))
    pkm_m = build_model(make_fw_cfg("tmp", "pkm_gpt", n_layer=4, extra=pkm_extra).model)
    p1["fw_t2_pkm_4L"]["pkm_cold_params"] = int(sum(m.values.weight.numel() for m in pkm_m.pkm_modules.values()))  # type: ignore[attr-defined]
    p1["fw_t2_pkm_4L"]["pkm_active_pct"] = 100.0 * 16 / (128 * 128)
    del pkm_m

    # --- 3. Track 3: Dynamic Entropy Patching (Byte-level) ---
    console.rule("[bold cyan]3. Track 3: Dynamic Entropy Patching (UTF-8 Bytes)[/bold cyan]")
    p1["byte_baseline_6L"] = run_or_load(make_byte_cfg("byte_baseline_6L", "baseline_gpt"))
    p1["byte_t3_entropy_patch_6L"] = run_or_load(
        make_byte_cfg(
            "byte_t3_entropy_patch_6L",
            "entropy_patch_gpt",
            extra={"entropy_threshold": 1.6, "max_patch_len": 6, "local_dim": 192, "local_layers": 1, "entropy_loss_weight": 0.25},
        )
    )

    # --- 4. Track 4: Fast Weights / TTT (DeltaNet Pure & Hybrid + MQAR) ---
    console.rule("[bold cyan]4. Track 4: Fast Weights / DeltaNet TTT[/bold cyan]")
    p1["fw_t4_ttt_pure_6L"] = run_or_load(
        make_fw_cfg("fw_t4_ttt_pure_6L", "ttt_gpt", n_layer=6, extra={"hybrid_window_every": 0}, max_steps=600)
    )
    p1["fw_t4_ttt_hybrid_6L"] = run_or_load(
        make_fw_cfg("fw_t4_ttt_hybrid_6L", "ttt_gpt", n_layer=6, extra={"hybrid_window_every": 3, "window_size": 64}, max_steps=600)
    )
    p1["mqar_t4_ttt_pure_2L"] = run_or_load(
        make_mqar_cfg("mqar_t4_ttt_pure_2L", "ttt_gpt", n_layer=2, extra={"hybrid_window_every": 0}, max_steps=800)
    )
    p1["t4_memory_scaling"] = {"rows": measure_kv_scaling()}
    (Path(OUT_DIR) / "part1_results.json").write_text(json.dumps(p1, indent=2), encoding="utf-8")

    # --- 5. Track 5: BitNet 1.58-bit Ternary + Micro-MoE ---
    console.rule("[bold cyan]5. Track 5: BitNet 1.58-bit & Sparse Micro-MoE[/bold cyan]")
    bit_cfg = make_fw_cfg("fw_t5_bitnet_158_6L", "bitnet_gpt", n_layer=6, extra={"keep_ends_bf16": True, "num_experts": 0}, lr=1.2e-3)
    p2["fw_t5_bitnet_158_6L"] = run_or_load(bit_cfg)
    ckpt = torch.load(Path(p2["fw_t5_bitnet_158_6L"]["run_dir"]) / "best.pt", map_location=dev.device, weights_only=False)
    m_bit = build_model(bit_cfg.model).to(dev.device)
    m_bit.load_state_dict(ckpt["model_state_dict"])
    p2["fw_t5_bitnet_158_6L"]["quant_stats"] = m_bit.quantization_stats()  # type: ignore[attr-defined]
    del m_bit

    moe_cfg = make_fw_cfg(
        "fw_t5_bitnet_moe_6L",
        "bitnet_gpt",
        n_layer=6,
        extra={"keep_ends_bf16": True, "num_experts": 8, "top_k_experts": 2, "moe_aux_weight": 0.01},
        lr=1.2e-3,
    )
    p2["fw_t5_bitnet_moe_6L"] = run_or_load(moe_cfg)
    ckpt_m = torch.load(Path(p2["fw_t5_bitnet_moe_6L"]["run_dir"]) / "best.pt", map_location=dev.device, weights_only=False)
    m_moe = build_model(moe_cfg.model).to(dev.device)
    m_moe.load_state_dict(ckpt_m["model_state_dict"])
    p2["fw_t5_bitnet_moe_6L"]["quant_stats"] = m_moe.quantization_stats()  # type: ignore[attr-defined]
    del m_moe
    torch.cuda.empty_cache()

    # --- 6. Track 6: Block Diffusion (BD3-LM) + Denoising Sweep ---
    console.rule("[bold cyan]6. Track 6: Block Diffusion (BD3-LM)[/bold cyan]")
    bd_cfg = make_fw_cfg(
        "fw_t6_block_diffusion_6L",
        "block_diffusion_gpt",
        n_layer=6,
        extra={"block_size": 16, "min_mask_rate": 0.1, "max_mask_rate": 1.0},
        batch_size=16,
        grad_accum_steps=4,
    )
    p2["fw_t6_block_diffusion_6L"] = run_or_load(bd_cfg)
    ckpt_bd = torch.load(Path(p2["fw_t6_block_diffusion_6L"]["run_dir"]) / "best.pt", map_location=dev.device, weights_only=False)
    m_bd = build_model(bd_cfg.model).to(dev.device).eval()
    m_bd.load_state_dict(ckpt_bd["model_state_dict"])
    _, val_loader_bd = build_dataloaders(bd_cfg.data, vocab_size=bd_cfg.model.vocab_size, batch_size=16, seed=1337)
    val_x, _ = next(iter(val_loader_bd))
    val_x = val_x.to(dev.device)
    denoise_rows = []
    for steps in [1, 2, 4, 8, 16]:
        if dev.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=dev.device.type, dtype=torch.bfloat16, enabled=dev.is_cuda):
            stat = m_bd.evaluate_denoising_schedule(val_x, denoise_steps=steps)  # type: ignore[attr-defined]
        if dev.is_cuda:
            torch.cuda.synchronize()
        stat["latency_ms_per_batch"] = (time.perf_counter() - t0) * 1000.0
        denoise_rows.append(stat)
        console.print(f"  Denoise steps={steps:2d} | nll={stat['block_nll']:.3f} | ppl={stat['block_ppl']:.1f} | acc={stat['block_acc']*100:.1f}% | {stat['latency_ms_per_batch']:.1f} ms")
    p2["t6_denoise_sweep"] = {"rows": denoise_rows}
    del m_bd
    torch.cuda.empty_cache()

    # --- 7. Track 7: Surgery & Speculative Decoding (Zero Pretraining on frozen fw_baseline_6L) ---
    console.rule("[bold cyan]7. Track 7: Surgery (Speculative Head + Head Pruning)[/bold cyan]")
    base_ckpt = torch.load(Path(p1["fw_baseline_6L"]["run_dir"]) / "best.pt", map_location=dev.device, weights_only=False)
    base_cfg = ExperimentConfig.from_dict(base_ckpt["config"])
    base_model = build_model(base_cfg.model).to(dev.device).eval()
    base_model.load_state_dict(base_ckpt["model_state_dict"])
    train_l, val_l = build_dataloaders(base_cfg.data, vocab_size=base_cfg.model.vocab_size, batch_size=32, seed=1337)
    _, spec_metrics = train_speculative_head(base_model, train_l, val_l, dev.device, num_draft=4, steps=400, lr=2e-3)  # type: ignore[arg-type]
    console.print(
        f"  Speculative OK | overhead={spec_metrics['adapter_overhead_pct']:.2f}% | "
        f"offset_acc={[round(a*100,1) for a in spec_metrics['offset_acc']]}% | "
        f"E[tok/step]={spec_metrics['expected_tokens_per_step']:.2f} | speedup={spec_metrics['wall_clock_speedup']:.2f}x"
    )
    p2["t7_speculative"] = spec_metrics

    prune_rows = benchmark_head_pruning(base_model, val_l, dev.device, prune_ratios=[0.0, 0.111, 0.222, 0.333, 0.5], eval_batches=16)  # type: ignore[arg-type]
    for r in prune_rows:
        console.print(f"  Pruned {r['prune_ratio']*100:4.1f}% | val_loss={r['val_loss']:.4f} | val_ppl={r['val_ppl']:.1f}")
    p2["t7_pruning"] = {"rows": prune_rows}

    (Path(OUT_DIR) / "part2_results.json").write_text(json.dumps(p2, indent=2), encoding="utf-8")
    console.print("[bold green]ALL 7 TRACKS BENCHMARK SUITE COMPLETE![/bold green]")


if __name__ == "__main__":
    main()
