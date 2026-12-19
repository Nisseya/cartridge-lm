#!/usr/bin/env python3
"""Hardware diagnostic and quick RTX 5080 BF16 / SDPA sanity benchmark."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from rich.table import Table

from rsilab.utils import (
    configure_torch_backends,
    console,
    ensure_c_compiler,
    ensure_triton_cache,
    resolve_device,
)


def main() -> None:
    configure_torch_backends(enable_tf32=True)
    dev = resolve_device("auto")

    table = Table(title="rsilab Environment & Hardware Diagnostics")
    table.add_column("Component", style="bold cyan")
    table.add_column("Status / Value")

    table.add_row("PyTorch", torch.__version__)
    table.add_row("CUDA (PyTorch build)", str(torch.version.cuda))
    table.add_row("Device", dev.name)
    if dev.is_cuda and dev.capability is not None:
        table.add_row("Compute Capability", f"sm_{dev.capability[0]}{dev.capability[1]}")
        table.add_row("VRAM", f"{dev.vram_gb:.2f} GB")
        table.add_row("BF16 Supported", str(dev.bf16_supported))

    cc = ensure_c_compiler()
    ensure_triton_cache()
    table.add_row(
        "C Compiler (torch.compile/Triton)",
        cc if cc else "Missing",
    )

    if dev.is_cuda:
        # BF16 GEMM benchmark (4096x4096)
        a = torch.randn(4096, 4096, device=dev.device, dtype=torch.bfloat16)
        b = torch.randn(4096, 4096, device=dev.device, dtype=torch.bfloat16)
        for _ in range(5):
            _ = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters):
            _ = a @ b
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        tflops = (2 * 4096**3) / dt / 1e12
        table.add_row("BF16 GEMM (4096³)", f"{tflops:.1f} TFLOPS ({dt * 1e3:.2f} ms)")

        # Causal SDPA benchmark (B=8, H=12, T=1024, D=64)
        q = torch.randn(8, 12, 1024, 64, device=dev.device, dtype=torch.bfloat16)
        k = torch.randn(8, 12, 1024, 64, device=dev.device, dtype=torch.bfloat16)
        v = torch.randn(8, 12, 1024, 64, device=dev.device, dtype=torch.bfloat16)
        for _ in range(5):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
        dt_attn = (time.perf_counter() - t0) / 30
        table.add_row("Causal SDPA (B8 H12 T1024 D64)", f"OK ({dt_attn * 1e3:.2f} ms)")

    console.print(table)


if __name__ == "__main__":
    main()
