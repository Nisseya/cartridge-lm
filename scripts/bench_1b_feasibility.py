#!/usr/bin/env python3
"""Empirical RTX 5080 (16GB VRAM) + 285K (PCIe 5.0 x16, 31GB WSL2 RAM) Feasibility Benchmark.

Tests 3 concrete candidate scales for our `data/kernel-ds-5b/` (4.96B tokens) big run:
  1. 500M `ram_cpu` (100% on-GPU FP32 weights + Muon, zero CPU offload)
  2. 1.0B Cold-PKM `ram_cpu` (~380M active brain + ~620M Cold PKM, GPU BF16 + CPU-offload opt)
  3. 1.0B Full-Hybrid `ram_cpu` (~1.0B active brain, GPU BF16 + PCIe-5.0 streaming CPU-offload Muon)
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import torch
import torch.nn as nn

from rsilab.config import ModelConfig
from rsilab.engine.muon import (
    MuonWithAuxAdam,
    partition_muon_params,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from rsilab.models import build_model
from rsilab.utils import configure_torch_backends


class CPUOffloadMuonWithAuxAdam:
    """Zero-Offload style Muon + AdamW keeping FP32 master & optimizer states in pinned Host RAM.

    Model & accumulated gradients stay on GPU in BF16 (~4 GB for a 1.0B model!).
    During `step()` (called once per grad_accum window, e.g. 65k-131k tokens):
      - Streams BF16 grads to CPU over PCIe 5.0 x16
      - Updates FP32 momentum/Adam states on 24-core CPU
      - Runs batched 3D Newton-Schulz on GPU Tensor Cores (1 bucket at a time -> tiny peak VRAM!)
      - Updates FP32 master weights on CPU and copies fresh BF16 weights back to GPU
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        gpu_device: torch.device,
    ) -> None:
        self.gpu_device = gpu_device
        self.param_groups = param_groups
        self.state: dict[int, dict[str, Any]] = {}
        self.master_fp32: dict[int, torch.Tensor] = {}

        for group in self.param_groups:
            group.setdefault("momentum", 0.95)
            group.setdefault("nesterov", True)
            group.setdefault("ns_steps", 5)
            group.setdefault("betas", (0.9, 0.95))
            group.setdefault("eps", 1e-8)
            for p in group["params"]:
                pid = id(p)
                # Keep FP32 master weights in pinned host RAM for fast PCIe 5.0 DMA
                self.master_fp32[pid] = p.detach().to("cpu", dtype=torch.float32).pin_memory()
                if group.get("use_muon", False):
                    self.state[pid] = {
                        "momentum_buffer": torch.zeros(p.shape, dtype=torch.float32, device="cpu")
                    }
                else:
                    self.state[pid] = {
                        "step": 0,
                        "exp_avg": torch.zeros(p.shape, dtype=torch.float32, device="cpu"),
                        "exp_avg_sq": torch.zeros(p.shape, dtype=torch.float32, device="cpu"),
                    }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if group.get("use_muon", False):
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])

                # Group by 2D shape so GPU NS-5 runs batched 3D baddbmm (1 shape bucket in VRAM at a time!)
                buckets: dict[tuple[int, ...], list[nn.Parameter]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    buckets.setdefault(tuple(p.shape), []).append(p)

                for shape, ps in buckets.items():
                    rms_scale = 0.2 * math.sqrt(max(shape[0], shape[1]))
                    upds_bf16_cpu: list[torch.Tensor] = []
                    for p in ps:
                        pid = id(p)
                        g_cpu = p.grad.detach().to("cpu", dtype=torch.float32)
                        buf = self.state[pid]["momentum_buffer"]
                        buf.mul_(momentum).add_(g_cpu)
                        upd = g_cpu.add(buf, alpha=momentum) if nesterov else buf
                        upds_bf16_cpu.append(upd.to(torch.bfloat16))

                    # Stream bucket to GPU in BF16 for Tensor-Core NS-5 (chunked max 16 matrices to cap VRAM)
                    orthos_cpu: list[torch.Tensor] = []
                    chunk_sz = 16
                    for i in range(0, len(upds_bf16_cpu), chunk_sz):
                        sub = upds_bf16_cpu[i : i + chunk_sz]
                        if len(sub) == 1:
                            o_gpu = zeropower_via_newtonschulz5(
                                sub[0].to(self.gpu_device, non_blocking=True), steps=ns_steps
                            )
                            orthos_cpu.append(o_gpu.to("cpu", dtype=torch.float32))
                        else:
                            stacked = torch.stack(sub, dim=0).to(self.gpu_device, non_blocking=True)
                            o_gpu = zeropower_via_newtonschulz5_batched(stacked, steps=ns_steps)
                            orthos_cpu.extend(o_gpu.to("cpu", dtype=torch.float32).unbind(0))
                            del stacked, o_gpu

                    for p, ortho_f32 in zip(ps, orthos_cpu, strict=True):
                        master = self.master_fp32[id(p)]
                        if wd != 0.0:
                            master.mul_(1.0 - lr * wd)
                        master.add_(ortho_f32, alpha=-lr * rms_scale)
                        p.copy_(master.to(p.dtype), non_blocking=True)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    pid = id(p)
                    g_cpu = p.grad.detach().to("cpu", dtype=torch.float32)
                    st = self.state[pid]
                    st["step"] += 1
                    t = st["step"]
                    ea = st["exp_avg"]
                    eas = st["exp_avg_sq"]
                    master = self.master_fp32[pid]

                    if wd != 0.0:
                        master.mul_(1.0 - lr * wd)
                    ea.mul_(beta1).add_(g_cpu, alpha=1.0 - beta1)
                    eas.mul_(beta2).addcmul_(g_cpu, g_cpu, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**t
                    bc2 = 1.0 - beta2**t
                    denom = (eas.sqrt() / math.sqrt(bc2)).add_(eps)
                    master.addcdiv_(ea, denom, value=-lr / bc1)
                    p.copy_(master.to(p.dtype), non_blocking=True)

        torch.cuda.synchronize()


def bench_model(
    label: str,
    mcfg: ModelConfig,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    cpu_offload: bool,
) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = build_model(mcfg)
    total_p = sum(p.numel() for p in model.parameters())
    pkm_p = sum(p.numel() for p in model.pkm.parameters()) if getattr(model, "pkm", None) is not None else 0
    active_p = total_p - pkm_p

    if cpu_offload:
        model = model.to(device="cuda", dtype=torch.bfloat16)
        groups = partition_muon_params(model, lr=6e-4, muon_lr=2.5e-3, weight_decay=0.1)
        opt: Any = CPUOffloadMuonWithAuxAdam(groups, gpu_device=torch.device("cuda"))
        host_ram_gb = sum(
            m.numel() * 4 for m in opt.master_fp32.values()
        ) / (1024**3) + sum(
            sum(v.numel() * 4 for v in st.values() if isinstance(v, torch.Tensor))
            for st in opt.state.values()
        ) / (1024**3)
    else:
        model = model.cuda()
        groups = partition_muon_params(model, lr=6e-4, muon_lr=2.5e-3, weight_decay=0.1)
        opt = MuonWithAuxAdam(groups)
        host_ram_gb = 0.0

    compiled = torch.compile(model)
    x = torch.randint(0, mcfg.vocab_size, (batch_size, seq_len), device="cuda")
    y = torch.randint(0, mcfg.vocab_size, (batch_size, seq_len), device="cuda")

    def _do_step(m: Any, o: Any, bx: torch.Tensor, by: torch.Tensor) -> float:
        o.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(bx, targets=by)
                loss = out.loss
                if out.aux_loss is not None:
                    loss = loss + out.aux_loss
                (loss / grad_accum).backward()
        torch.cuda.synchronize()
        t_opt = time.perf_counter()
        o.step()
        torch.cuda.synchronize()
        return (time.perf_counter() - t_opt) * 1000.0

    # Warmup
    _do_step(compiled, opt, x, y)
    torch.cuda.synchronize()

    iters = 2
    t0 = time.perf_counter()
    opt_ms = 0.0
    for _ in range(iters):
        opt_ms += _do_step(compiled, opt, x, y)
    elapsed = time.perf_counter() - t0
    opt_ms /= iters

    toks_per_step = batch_size * seq_len * grad_accum
    step_ms = (elapsed * 1000.0) / iters
    tok_s = (toks_per_step * iters) / elapsed
    vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    hrs_5b = (4.96e9 / tok_s) / 3600.0
    print(
        f"{label:34s} | tot={total_p/1e6:6.1f}M (act={active_p/1e6:5.1f}M, pkm={pkm_p/1e6:5.1f}M) | "
        f"VRAM={vram_gb:5.2f}GB | HostRAM={host_ram_gb:4.1f}GB | step={step_ms:6.0f}ms opt={opt_ms:6.1f}ms | "
        f"{tok_s:7.0f} tok/s | 5B={hrs_5b:5.1f}h",
        flush=True,
    )

    del compiled, model, opt, x, y
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    configure_torch_backends(True)

    # 1. 350M ram_cpu (100% on-GPU FP32+Muon, zero offload — Chinchilla sweet spot for 5B tokens!)
    cfg_350m = ModelConfig(
        arch="micro_qwen4_ram_cpu",
        vocab_size=49152,
        n_layer=16,
        n_head=20,
        n_kv_head=4,
        d_model=1280,
        d_ff=3584,
        max_seq_len=2048,
        rope_theta=100000.0,
        tie_embeddings=True,
        extra={
            "ram_layers": 12,
            "num_loops": 3,
            "capacity_schedule": [1.0, 0.5, 0.25],
            "use_pkm": True,
            "pkm_n_keys": 256,
            "pkm_k_dim": 128,
            "d_mem": 512,
            "pkm_heads": 4,
            "pkm_top_k": 32,
            "use_lora_relay": True,
            "lora_rank": 16,
            "mtp_weight": 0.0,
            "use_chunked_ce": True,
            "gradient_checkpointing": True,
        },
    )
    bench_model("A0: 380M GPU-only (T=2048 B=4x8)", cfg_350m, batch_size=4, seq_len=2048, grad_accum=8, cpu_offload=False)

    # 2. 1.0B Cold-PKM ram_cpu (~380M active brain + ~540M Cold PKM = ~920M, GPU BF16 + CPU-offload opt)
    cfg_1b_pkm = ModelConfig(
        arch="micro_qwen4_ram_cpu",
        vocab_size=49152,
        n_layer=16,
        n_head=20,
        n_kv_head=4,
        d_model=1280,
        d_ff=3584,
        max_seq_len=2048,
        rope_theta=100000.0,
        tie_embeddings=True,
        extra={
            "ram_layers": 12,
            "num_loops": 3,
            "capacity_schedule": [1.0, 0.5, 0.25],
            "use_pkm": True,
            "pkm_n_keys": 1024,  # 1,048,576 slots x 512 = 537M cold memory!
            "pkm_k_dim": 128,
            "d_mem": 512,
            "pkm_heads": 4,
            "pkm_top_k": 32,
            "use_lora_relay": True,
            "lora_rank": 16,
            "mtp_weight": 0.0,
            "use_chunked_ce": True,
            "gradient_checkpointing": True,
        },
    )
    bench_model("B: 0.9B Cold-PKM (T=2048 B=2x16)", cfg_1b_pkm, batch_size=2, seq_len=2048, grad_accum=16, cpu_offload=True)

    # 3. 1.0B Full-Hybrid Active ram_cpu (~980M active, GPU BF16 + PCIe-5.0 CPU-offload Muon)
    cfg_1b_dense = ModelConfig(
        arch="micro_qwen4_ram_cpu",
        vocab_size=49152,
        n_layer=20,
        n_head=32,
        n_kv_head=8,
        d_model=2048,
        d_ff=5504,
        max_seq_len=2048,
        rope_theta=100000.0,
        tie_embeddings=True,
        extra={
            "ram_layers": 14,
            "num_loops": 3,
            "capacity_schedule": [1.0, 0.5, 0.25],
            "use_pkm": True,
            "pkm_n_keys": 256,
            "pkm_k_dim": 128,
            "d_mem": 512,
            "pkm_heads": 4,
            "pkm_top_k": 32,
            "use_lora_relay": True,
            "lora_rank": 16,
            "mtp_weight": 0.0,
            "use_chunked_ce": True,
            "gradient_checkpointing": True,
        },
    )
    bench_model("C: 1.0B Active (T=2048 B=2x16)", cfg_1b_dense, batch_size=2, seq_len=2048, grad_accum=16, cpu_offload=True)


if __name__ == "__main__":
    main()
