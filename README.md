# Cartridge-LM

**One Fixed Brain, Swappable 50–73 MB Domain Cartridges — Powered by Householder Exact-WY DeltaNet RAM + Asymmetric Cross-MoD CPU + Semantic PKM**

An experimental LLM architecture and single-GPU high-throughput training stack built from scratch for consumer Blackwell GPUs (**RTX 5080 16 GB VRAM**), pushing **1.0B-parameter training 100% on a single 16 GB GPU** with custom SRAM-resident Triton kernels, unbiased BF16+Stochastic-Rounding Muon, and hot-swappable frozen-brain PKM cartridges (**0.000% forgetting when unplugged**).

---

## Core Architecture (`micro_qwen4_ram_cpu`)

Instead of executing identical dense Transformer layers on every trivial token, **Cartridge-LM** decouples linear-time state maintenance, adaptive-depth reasoning, and swappable cold factual memory:

```mermaid
flowchart LR
    IN["Tokens + RoPE"] --> RAM["Stage 1: Dedicated Uninterrupted RAM\nN x Householder Exact-WY DeltaNet\nO(T) associative state, beta in (0, 2)"]
    RAM --> CPU["Stage 2: Asymmetric Cross-MoD CPU (x3 loops)\nRouted Q + SwiGLU + LoRA-Relay\nReads FULL sequence K/V (zero context blindness)"]
    CPU <--> PKM["Multi-Hop Semantic PKM\n65,536 slots (256x256) O(sqrt K)\nSwappable 51-73 MB Domain Cartridges"]
    CPU --> CODA["Stage 3: Full-Sequence Readout Coda\nGQA Attention + SwiGLU -> LM Head"]
```

### Key Architectural Discoveries Validated Empirically
1. **Householder Exact-WY Gated DeltaNet (`β ∈ (0, 2)`)**: Fixes missing inter-chunk erase propagation and enables Householder reflections (`eigenvalues ∈ (-1, 1)`), jumping 96-line OOD Sparse-Trace Python state tracking from **30.5% → 71.1% (+40.6 pts)**.
2. **Decoupled RAM vs. Looped CPU**: Looping DeltaNet weights overwrites its own associative state (`1.05%` MQAR); dedicating uninterrupted DeltaNet RAM layers before a looped attention CPU resolves it completely.
3. **Asymmetric Cross-MoD**: Standard Mixture-of-Depths causes routed tokens to go blind to unrouted facts (`1.33%` MQAR). Routing only `Q` + `FFN` while attending over the **full sequence `K/V`** yields **95.77% exact recall at `T=4096` (8× OOD)** and **100.0% at 48-line OOD Mini-Python**.
4. **Swappable Frozen-Brain PKM Cartridges**: Freezing 100% of the backbone (`175.5M` on 203M / `964M` on 1.0B) and training only `model.pkm` produces plug-and-play **51–73 MB BF16 domain cartridges** with **0.000% forgetting when unplugged**.

---

## Verified Benchmarks (Single RTX 5080 16 GB)

### Custom Triton Kernels & Optimizer Stack
| Component | Baseline | Optimized | Speedup / Precision |
|---|---:|---:|---|
| **Exact-WY DeltaNet layer** (`B=8, T=1024, H=16, D=64`) | `15.23 ms` | **`2.68 ms`** | **×5.68** (`tril_unit_inv_64` `3.58e-7` + SRAM `wy_state_scan`, zero graph breaks) |
| **Single-Pass BF16 Chunked Linear CE** (`V=50,304`) | `51.4 ms` | **`~19 ms`** | Bit-exact loss (`0.00e+00`), zero CPU-GPU sync |
| **Vectorized `MuonWithAuxAdam`** (`baddbmm` NS-5 + `_fused_adamw_`) | `80.78 ms` | **`49.3 ms`** | **90.8 TFLOP/s** on RTX 5080 Tensor Cores |
| **203M Compiled Throughput (`T=1024` / `T=2048`)** | `28.5k / 38.7k` | **`41.8k / 49.9k tok/s`** | **+46.6%** (MTP) / **+29.1%**; `T=2048` runs at **95%** of `T=1024` speed |
| **1.001B Flagship (`muon_bf16_sr`, `T=2048`, 100% GPU)** | OOM (>16 GB) | **`9 900 tok/s`** | **`10.05 GB` VRAM**, zero CPU offload, unbiased Triton IEEE-754 SR (`diff=0.0011` vs FP32) |

### Model Quality & Swappable Cartridges
- **203M Flagship (`2.065B` tokens, Muon + WSD + MTP)**: `val_loss=2.190` (`PPL=8.94`), FineWeb-Edu `0.970 BPB`, Python `0.498 BPB` (`82.6%` acc), **zero-shot 4× context extrapolation (`T=1024 → 4096`)**: FineWeb `3.126 → 3.100`, Python `0.668 → 0.617`.
- **Swappable 50.8 MB Frozen-Brain PKM Cartridges** (175.5M brain 100% untouched):
  - **Python/Chat Cartridge** (6 min): captures **55%** of Full-SFT gain on Python (`1.161 → 0.927`) with **0.000** forgetting unplugged.
  - **Triton/GPU Kernels Cartridge** (6.8 min, `80k tok/s`): drops held-out Triton/Roofline `val_stage3` from `2.696 → 2.298` (**−33% PPL, +6.0 pts acc**) and improves strict `KernelBench` holdout (`1.025 → 0.984`) with **0.000** forgetting unplugged.
- **1.001B Flagship (`XL_1b_ram_cpu_kernel5b.yaml`, SmolLM2 `49 152` vocab, `T=2048`)**: Currently training on an extensible multi-shard WSD Stable corpus (`5.37B` curated Python/Triton/arXiv/Math tokens + drop-in shard expansion).

---

## Repository Layout

```text
├── configs/ladder/                 # Reproducible YAML configs (Palier S / L 203M / Flagship 1.0B WSD)
├── src/rsilab/
│   ├── kernels/
│   │   ├── gated_delta_triton.py   # Fused SRAM Triton Exact-WY scan + 64x64 exact triangular inverse
│   │   └── chunked_ce.py           # Single-pass BF16 Tensor-Core Linear Cross-Entropy
│   ├── models/
│   │   ├── micro_qwen4.py          # MicroQwen4RamCpu, Householder DeltaNet, Cross-MoD, SemanticPKMMemory
│   │   └── ...                     # Baseline GPT, Looped, PKM, TTT, Entropy-Patch, SWA-Hybrid, Diffusion
│   ├── engine/
│   │   ├── muon.py                 # Vectorized baddbmm Muon + Triton BF16 Stochastic Rounding + Fused AdamW
│   │   └── trainer.py              # Single-GPU & DDP trainer, WSD/Cosine, atomic checkpoints, resume/init_from
│   └── data/memmap.py              # Single-file & extensible MultiShardMemmapDataset
├── scripts/
│   ├── train.py                    # Unified training CLI
│   ├── tokenize_kernel_ds_5b.py    # 24-core Rust SmolLM2 tokenizer with `--append-glob` shard extension
│   ├── train_triton_pkm_cartridge.py # Frozen-brain 51 MB PKM cartridge trainer & evaluator
│   ├── serve_monitor.py            # Live training telemetry web UI
│   └── serve_playground.py         # Interactive multi-checkpoint + Cross-MoD heatmap playground
└── tests/                          # 46 unit tests (Triton CUDA fwd+bwd parity, Muon SR, multi-shard memmap)
```

---

## Quick Start

```bash
# 1. Install dependencies (Python 3.12 + uv)
uv sync

# 2. Run test suite & linter
uv run ruff check .
uv run pytest -q

# 3. Launch 1.0B Flagship on a single 16 GB GPU (BF16+SR Muon, ~10 GB VRAM)
uv run python scripts/train.py --config configs/ladder/XL_1b_ram_cpu_kernel5b.yaml

# 4. Append new shards anytime during WSD Stable and resume seamlessly
uv run python scripts/tokenize_kernel_ds_5b.py --append-glob "data/extra/*.jsonl.zst" --target-subdir stage1_foundation
uv run python scripts/train.py --config configs/ladder/XL_1b_ram_cpu_kernel5b.yaml \
  --set train.resume_from=runs/flagship_1b/<run_dir>/last.pt
```

---

## License

Released under the **Uncensored Open-AI Source-Available License v1.0 (UOAL-1.0)** — see [LICENSE](LICENSE). Free for individuals, researchers, and open-weights labs; explicitly prohibits use by Anthropic PBC and closed-weights frontier labs that artificially throttle or lock down AI models.
