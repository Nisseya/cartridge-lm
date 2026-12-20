#!/usr/bin/env python3
"""Procedural generator of verified GPU (Triton/PyTorch) & Data Science optimization reasoning blocks.

Every single emitted block is:
  1. Generated parametrically (varying shapes, dtypes, tiling configs, edge cases)
  2. Executed & numerically verified (`allclose`) in `verify_sandbox.py` on local hardware (RTX 5080 / CPU)
  3. Benchmarked for real latency, speedup, and effective memory bandwidth (GB/s)
  4. Formatted in the canonical `<|block_start|>...<|verify|>...<|block_end|>` schema!
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from schema import (
    DEFAULT_DATA_ROOT,
    DatasetRecord,
    ZstdShardWriter,
    content_hash,
    format_reasoning_block,
)
from verify_sandbox import verify_pair


@dataclass
class ProceduralTask:
    name: str
    domain: str  # triton_kernel | ds_opt
    pattern: str
    mode: str  # gpu | cpu_ds
    problem: str
    analysis: str
    plan: str
    ref_code: str
    opt_code: str
    test_configs: list[dict[str, Any]]
    bench_config: dict[str, Any]
    bench_bytes: int = 0
    atol: float = 1e-2
    rtol: float = 1e-2


def build_gpu_tasks() -> list[ProceduralTask]:
    tasks: list[ProceduralTask] = []

    # 1. Fused Online Softmax across shapes & dtypes
    for m, n, dt in [(2048, 1024, "bfloat16"), (4096, 2048, "bfloat16"), (1024, 4096, "float16"), (2048, 3072, "float32")]:
        bpe = 4 if dt == "float32" else 2
        nbytes = 2 * m * n * bpe
        tasks.append(
            ProceduralTask(
                name=f"triton_fused_softmax_{m}x{n}_{dt}",
                domain="triton_kernel",
                pattern="online_softmax_fused",
                mode="gpu",
                problem=(
                    f"Optimize row-wise Softmax on a 2D tensor X of shape ({m}, {n}) in torch.{dt} on GPU.\n"
                    f"Reference: `torch.softmax(x, dim=-1)` (or naive 3-pass max/exp/div in PyTorch)."
                ),
                analysis=(
                    f"1. Roofline: Reading X ({m}x{n}x{bpe}B) and writing Y moves {nbytes/1e6:.2f} MB over HBM, "
                    f"while performing ~5 FLOPs/element -> Arithmetic Intensity ≈ {5/(2*bpe):.2f} FLOPs/Byte (strictly memory-bound).\n"
                    f"2. Naive PyTorch materializes intermediate tensors (x - max, exp, sum), multiplying HBM traffic by 3-4x.\n"
                    f"3. Keeping one full row inside SRAM (registers/shared memory) reduces HBM traffic to the theoretical minimum: 1 read + 1 write."
                ),
                plan=(
                    f"1. Launch 1 Triton program per row (grid=(M,)), with BLOCK_SIZE = next_power_of_2(N).\n"
                    f"2. Load the row once in coalesced vector accesses, cast to FP32 for numerical stability.\n"
                    f"3. Compute row max, exponentiate, sum, divide entirely in registers, cast back to {dt}, and store once."
                ),
                ref_code=f"""
import torch
def make_inputs(m, n):
    torch.manual_seed(42)
    return (torch.randn(m, n, device="cuda", dtype=torch.{dt}),)
def reference_fn(x):
    x_f = x.float()
    x_max = x_f.max(dim=-1, keepdim=True).values
    exp_x = torch.exp(x_f - x_max)
    return (exp_x / exp_x.sum(dim=-1, keepdim=True)).to(x.dtype)
""",
                opt_code="""
import torch
import triton
import triton.language as tl

@triton.jit
def _softmax_kernel(x_ptr, y_ptr, stride_x, stride_y, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    x = tl.load(x_ptr + row_idx * stride_x + col_offsets, mask=mask, other=-float("inf")).to(tl.float32)
    x_minus_max = x - tl.max(x, axis=0)
    num = tl.exp(x_minus_max)
    denom = tl.sum(num, axis=0)
    out = num / denom
    tl.store(y_ptr + row_idx * stride_y + col_offsets, out, mask=mask)

def optimized_fn(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(n)
    num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
    _softmax_kernel[(m,)](x, y, x.stride(0), y.stride(0), n, BLOCK_SIZE=block, num_warps=num_warps)
    return y
""",
                test_configs=[{"m": 17, "n": 131}, {"m": 64, "n": 777}, {"m": m, "n": n}],
                bench_config={"m": m, "n": n},
                bench_bytes=nbytes,
                atol=1e-2 if bpe == 2 else 1e-4,
                rtol=1e-2 if bpe == 2 else 1e-4,
            )
        )

    # 2. Fused RMSNorm
    for m, d, dt in [(4096, 1024, "bfloat16"), (4096, 2048, "bfloat16"), (2048, 4096, "float16"), (2048, 1536, "float32")]:
        bpe = 4 if dt == "float32" else 2
        nbytes = (2 * m * d + d) * bpe
        tasks.append(
            ProceduralTask(
                name=f"triton_fused_rmsnorm_{m}x{d}_{dt}",
                domain="triton_kernel",
                pattern="fused_norm",
                mode="gpu",
                problem=(
                    f"Optimize RMSNorm(x, weight, eps=1e-6) for x of shape ({m}, {d}) in torch.{dt} on GPU.\n"
                    f"Reference: `x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype) * weight`."
                ),
                analysis=(
                    f"1. Roofline: RMSNorm transfers ~{nbytes/1e6:.2f} MB (read x, read weight, write y) for ~4 FLOPs/elem -> memory-bound.\n"
                    f"2. Unfused PyTorch launches separate kernels for cast, square, mean, rsqrt, multiply, and weight scaling, "
                    f"writing temporary tensors back to HBM at every step.\n"
                    f"3. Fusing all stages into one Triton kernel cuts HBM traffic by ~3x and eliminates kernel launch overhead."
                ),
                plan=(
                    f"1. Assign 1 Triton program per row (grid=(M,)), BLOCK_SIZE = next_power_of_2(D).\n"
                    f"2. Load x and weight once with masked coalesced loads; compute mean(x^2) in FP32.\n"
                    f"3. Multiply x * rsqrt(var + eps) * weight in registers and write y directly in {dt}."
                ),
                ref_code=f"""
import torch
def make_inputs(m, d):
    torch.manual_seed(7)
    x = torch.randn(m, d, device="cuda", dtype=torch.{dt})
    w = torch.randn(d, device="cuda", dtype=torch.{dt})
    return (x, w)
def reference_fn(x, w):
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (xf * rrms).to(x.dtype) * w
""",
                opt_code="""
import torch
import triton
import triton.language as tl

@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, stride_x, stride_y, d_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < d_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / d_cols
    rrms = tl.rsqrt(mean_sq + eps)
    y = x * rrms * w
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)

def optimized_fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, d = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(d)
    num_warps = 4 if block <= 1024 else 8
    _rmsnorm_kernel[(m,)](x, w, y, x.stride(0), y.stride(0), d, 1e-6, BLOCK_SIZE=block, num_warps=num_warps)
    return y
""",
                test_configs=[{"m": 19, "n_dummy": 0, "d": 127} if False else {"m": 19, "d": 127}, {"m": 128, "d": 1024}, {"m": m, "d": d}],
                bench_config={"m": m, "d": d},
                bench_bytes=nbytes,
                atol=2e-2 if bpe == 2 else 1e-4,
                rtol=2e-2 if bpe == 2 else 1e-4,
            )
        )

    # 3. Fused SwiGLU (silu(gate) * up)
    for m, d, dt in [(4096, 2048, "bfloat16"), (4096, 4096, "bfloat16"), (2048, 5504, "float16")]:
        bpe = 2
        nbytes = 3 * m * d * bpe  # read gate, read up, write out
        tasks.append(
            ProceduralTask(
                name=f"triton_fused_swiglu_{m}x{d}_{dt}",
                domain="triton_kernel",
                pattern="fused_activation",
                mode="gpu",
                problem=(
                    f"Optimize SwiGLU activation `F.silu(gate) * up` on tensors of shape ({m}, {d}) in torch.{dt} on GPU."
                ),
                analysis=(
                    f"1. Roofline: SwiGLU reads gate + up and writes out -> {nbytes/1e6:.2f} MB minimum HBM traffic, "
                    f"only ~4 FLOPs/elem -> strictly memory-bandwidth bound.\n"
                    f"2. Unfused PyTorch materializes `silu(gate)` to HBM then re-reads it to multiply by `up` (+66% wasted traffic)."
                ),
                plan=(
                    "1. Flatten tensors to 1D contiguous arrays and tile with BLOCK_SIZE=1024 elements per program.\n"
                    "2. Load gate and up in a single pass, compute `gate * sigmoid(gate) * up` in FP32 registers, and store once."
                ),
                ref_code=f"""
import torch
import torch.nn.functional as F
def make_inputs(m, d):
    torch.manual_seed(11)
    g = torch.randn(m, d, device="cuda", dtype=torch.{dt})
    u = torch.randn(m, d, device="cuda", dtype=torch.{dt})
    return (g, u)
def reference_fn(g, u):
    return F.silu(g) * u
""",
                opt_code="""
import torch
import triton
import triton.language as tl

@triton.jit
def _swiglu_kernel(g_ptr, u_ptr, o_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = (g * tl.sigmoid(g)) * u
    tl.store(o_ptr + offs, out, mask=mask)

def optimized_fn(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    assert g.is_contiguous() and u.is_contiguous()
    out = torch.empty_like(g)
    n = g.numel()
    grid = (triton.cdiv(n, 1024),)
    _swiglu_kernel[grid](g, u, out, n, BLOCK_SIZE=1024, num_warps=4)
    return out
""",
                test_configs=[{"m": 31, "d": 513}, {"m": m, "d": d}],
                bench_config={"m": m, "d": d},
                bench_bytes=nbytes,
                atol=2e-2,
                rtol=2e-2,
            )
        )

    # 4. Fused Residual Add + RMSNorm (dual output: new_residual, normed)
    for m, d, dt in [(4096, 1024, "bfloat16"), (4096, 2048, "bfloat16")]:
        bpe = 2
        nbytes = (4 * m * d + d) * bpe  # read x, read res, read w, write new_res, write y
        tasks.append(
            ProceduralTask(
                name=f"triton_fused_add_rmsnorm_{m}x{d}_{dt}",
                domain="triton_kernel",
                pattern="fused_norm",
                mode="gpu",
                problem=(
                    f"Fuse residual addition and RMSNorm: `new_res = x + residual; y = rmsnorm(new_res, weight)` "
                    f"for shape ({m}, {d}) in torch.{dt}."
                ),
                analysis=(
                    f"1. In every Transformer/DeltaNet block, residual add is immediately followed by RMSNorm.\n"
                    f"2. Unfused execution writes `new_res` to HBM and immediately reads it back for RMSNorm (+{2*m*d*bpe/1e6:.1f} MB wasted).\n"
                    f"3. Fusing both ops keeps `new_res` hot in registers while computing variance and scaled output."
                ),
                plan=(
                    "1. Launch 1 program per row, load `x`, `residual`, and `weight` once.\n"
                    "2. Compute `h = x + residual` in FP32, store `h` to `new_res_ptr`, immediately compute `mean(h^2)` and store normed output."
                ),
                ref_code=f"""
import torch
def make_inputs(m, d):
    torch.manual_seed(19)
    x = torch.randn(m, d, device="cuda", dtype=torch.{dt})
    r = torch.randn(m, d, device="cuda", dtype=torch.{dt})
    w = torch.randn(d, device="cuda", dtype=torch.{dt})
    return (x, r, w)
def reference_fn(x, r, w):
    h = x + r
    hf = h.float()
    y = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype) * w
    return (h, y)
""",
                opt_code="""
import torch
import triton
import triton.language as tl

@triton.jit
def _add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, h_ptr, y_ptr, stride, d_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < d_cols
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    h = x + r
    tl.store(h_ptr + row * stride + cols, h, mask=mask)
    rrms = tl.rsqrt(tl.sum(h * h, axis=0) / d_cols + eps)
    tl.store(y_ptr + row * stride + cols, h * rrms * w, mask=mask)

def optimized_fn(x: torch.Tensor, r: torch.Tensor, w: torch.Tensor):
    m, d = x.shape
    h = torch.empty_like(x)
    y = torch.empty_like(x)
    block = triton.next_power_of_2(d)
    _add_rmsnorm_kernel[(m,)](x, r, w, h, y, x.stride(0), d, 1e-6, BLOCK_SIZE=block, num_warps=4 if block <= 1024 else 8)
    return (h, y)
""",
                test_configs=[{"m": 23, "d": 255}, {"m": m, "d": d}],
                bench_config={"m": m, "d": d},
                bench_bytes=nbytes,
                atol=2e-2,
                rtol=2e-2,
            )
        )

    # 5. Fused Online Cross-Entropy Loss (forward)
    for m, v in [(2048, 4096), (2048, 8192)]:
        nbytes = (m * v * 2) + (m * 8) + (m * 4)
        tasks.append(
            ProceduralTask(
                name=f"triton_fused_cross_entropy_{m}x{v}",
                domain="triton_kernel",
                pattern="fused_activation",
                mode="gpu",
                problem=(
                    f"Compute per-token Cross-Entropy loss for logits of shape ({m}, {v}) in torch.bfloat16 "
                    f"and targets of shape ({m},) without materializing an FP32 softmax matrix."
                ),
                analysis=(
                    f"1. Standard `F.cross_entropy` casts the full ({m}, {v}) logits to FP32 and allocates an intermediate log-softmax tensor.\n"
                    f"2. With online logsumexp in a single Triton kernel, each row is streamed in chunks of BLOCK_SIZE, keeping memory O(1) per row."
                ),
                plan=(
                    "1. Launch 1 program per token row.\n"
                    "2. Loop over vocabulary chunks of BLOCK_SIZE=2048 maintaining running `(m_i, l_i)` for online logsumexp.\n"
                    "3. Compute `loss = log(l_i) + m_i - logit[target]` in FP32 and store scalar loss per token."
                ),
                ref_code="""
import torch
import torch.nn.functional as F
def make_inputs(m, v):
    torch.manual_seed(3)
    logits = torch.randn(m, v, device="cuda", dtype=torch.bfloat16)
    targets = torch.randint(0, v, (m,), device="cuda", dtype=torch.long)
    return (logits, targets)
def reference_fn(logits, targets):
    return F.cross_entropy(logits.float(), targets, reduction="none")
""",
                opt_code="""
import torch
import triton
import triton.language as tl

@triton.jit
def _ce_fwd_kernel(logits_ptr, targets_ptr, loss_ptr, stride_m, vocab_size, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    target = tl.load(targets_ptr + row)
    m_i = -float("inf")
    l_i = 0.0
    row_ptr = logits_ptr + row * stride_m
    for off in range(0, vocab_size, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < vocab_size
        x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        block_max = tl.max(x, axis=0)
        new_m = tl.maximum(m_i, block_max)
        l_i = l_i * tl.exp(m_i - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
        m_i = new_m
    target_logit = tl.load(row_ptr + target).to(tl.float32)
    loss = tl.log(l_i) + m_i - target_logit
    tl.store(loss_ptr + row, loss)

def optimized_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    m, v = logits.shape
    loss = torch.empty(m, device=logits.device, dtype=torch.float32)
    _ce_fwd_kernel[(m,)](logits, targets, loss, logits.stride(0), v, BLOCK_SIZE=2048, num_warps=8)
    return loss
""",
                test_configs=[{"m": 32, "v": 1003}, {"m": m, "v": v}],
                bench_config={"m": m, "v": v},
                bench_bytes=nbytes,
                atol=2e-2,
                rtol=2e-2,
            )
        )

    return tasks


def build_ds_tasks() -> list[ProceduralTask]:
    tasks: list[ProceduralTask] = []

    # 1. Pairwise squared Euclidean distance: Python loops -> BLAS GEMM identity
    tasks.append(
        ProceduralTask(
            name="ds_pairwise_l2_blas",
            domain="ds_opt",
            pattern="numpy_vectorization",
            mode="cpu_ds",
            problem=(
                "Optimize pairwise squared Euclidean distance matrix computation between X (N, D) and Y (M, D) "
                "using NumPy without allocating an (N, M, D) 3D broadcast tensor."
            ),
            analysis=(
                "1. Naive nested loops execute in O(N*M) Python bytecode iterations (~1000x overhead).\n"
                "2. Naive 3D broadcasting `((X[:, None, :] - Y[None, :, :])**2).sum(-1)` allocates O(N*M*D) RAM and blows up L3 cache.\n"
                "3. Algebraic identity `||x - y||^2 = ||x||^2 + ||y||^2 - 2 x·y^T` turns the kernel into a single BLAS SGEMM/DGEMM (compute-bound, O(N*M) memory)."
            ),
            plan=(
                "1. Precompute row squared norms `xx = np.einsum('ij,ij->i', X, X)` and `yy = np.einsum('ij,ij->i', Y, Y)`.\n"
                "2. Compute `D2 = xx[:, None] + yy[None, :] - 2.0 * (X @ Y.T)`.\n"
                "3. Clamp tiny negative floating-point cancellations with `np.maximum(D2, 0.0)`."
            ),
            ref_code="""
import numpy as np
def make_inputs(n, m, d):
    rng = np.random.default_rng(0)
    return (rng.standard_normal((n, d)), rng.standard_normal((m, d)))
def reference_fn(x, y):
    n, m = len(x), len(y)
    out = np.empty((n, m), dtype=np.float64)
    for i in range(n):
        for j in range(m):
            diff = x[i] - y[j]
            out[i, j] = float(np.dot(diff, diff))
    return out
""",
            opt_code="""
import numpy as np
def optimized_fn(x, y):
    xx = np.einsum("ij,ij->i", x, x)[:, None]
    yy = np.einsum("ij,ij->i", y, y)[None, :]
    d2 = xx + yy - 2.0 * (x @ y.T)
    return np.maximum(d2, 0.0)
""",
            test_configs=[{"n": 15, "m": 20, "d": 8}, {"n": 40, "m": 30, "d": 16}],
            bench_config={"n": 180, "m": 180, "d": 32},
            atol=1e-5,
            rtol=1e-5,
        )
    )

    # 2. GroupBy Mean: Python dict loop -> np.bincount O(N) C loop
    tasks.append(
        ProceduralTask(
            name="ds_groupby_mean_bincount",
            domain="ds_opt",
            pattern="numpy_vectorization",
            mode="cpu_ds",
            problem=(
                "Optimize grouped mean aggregation over integer group IDs `groups` in [0, K-1] and float values `vals` of length N."
            ),
            analysis=(
                "1. Iterating over N elements in Python to accumulate sums/counts incurs per-element interpreter dispatch and hash lookups.\n"
                "2. Since group IDs are dense integers in [0, K-1], `np.bincount(groups, weights=vals)` performs a single contiguous C-level linear pass."
            ),
            plan=(
                "1. Compute weighted sums with `np.bincount(groups, weights=vals, minlength=k)`.\n"
                "2. Compute counts with `np.bincount(groups, minlength=k)`.\n"
                "3. Divide safely with `np.divide(sums, counts, out=np.zeros(k), where=counts > 0)`."
            ),
            ref_code="""
import numpy as np
def make_inputs(n, k):
    rng = np.random.default_rng(1)
    return (rng.integers(0, k, size=n), rng.standard_normal(n), k)
def reference_fn(groups, vals, k):
    sums = np.zeros(k, dtype=np.float64)
    cnts = np.zeros(k, dtype=np.int64)
    for g, v in zip(groups, vals):
        sums[g] += v
        cnts[g] += 1
    out = np.zeros(k, dtype=np.float64)
    for i in range(k):
        if cnts[i] > 0:
            out[i] = sums[i] / cnts[i]
    return out
""",
            opt_code="""
import numpy as np
def optimized_fn(groups, vals, k):
    sums = np.bincount(groups, weights=vals, minlength=k)
    cnts = np.bincount(groups, minlength=k)
    out = np.zeros(k, dtype=np.float64)
    np.divide(sums, cnts, out=out, where=cnts > 0)
    return out
""",
            test_configs=[{"n": 500, "k": 17}, {"n": 2000, "k": 50}],
            bench_config={"n": 100_000, "k": 256},
            atol=1e-6,
            rtol=1e-6,
        )
    )

    # 3. Rolling Window Mean: O(N*W) loop -> O(N) prefix-sum cumsum
    tasks.append(
        ProceduralTask(
            name="ds_rolling_mean_cumsum",
            domain="ds_opt",
            pattern="numpy_vectorization",
            mode="cpu_ds",
            problem=(
                "Optimize a sliding window mean of width W over a 1D time-series array `x` of length N."
            ),
            analysis=(
                "1. Naive slicing `x[i:i+w].mean()` has O(N * W) complexity and re-reads every element W times.\n"
                "2. Prefix sums (`np.cumsum`) reduce the algorithmic complexity from O(N * W) to O(N) with a single vectorized subtraction."
            ),
            plan=(
                "1. Pad a leading 0.0 and compute `cs = np.cumsum(x, dtype=np.float64)`.\n"
                "2. Compute all window sums in O(N) via `(cs[w:] - cs[:-w]) / w`."
            ),
            ref_code="""
import numpy as np
def make_inputs(n, w):
    rng = np.random.default_rng(2)
    return (rng.standard_normal(n), w)
def reference_fn(x, w):
    n = len(x)
    out = np.empty(n - w + 1, dtype=np.float64)
    for i in range(n - w + 1):
        out[i] = x[i : i + w].mean()
    return out
""",
            opt_code="""
import numpy as np
def optimized_fn(x, w):
    cs = np.empty(len(x) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(x, out=cs[1:])
    return (cs[w:] - cs[:-w]) / w
""",
            test_configs=[{"n": 200, "w": 15}, {"n": 1000, "w": 64}],
            bench_config={"n": 50_000, "w": 128},
            atol=1e-6,
            rtol=1e-6,
        )
    )

    # 4. Sparse Matrix-Vector Top-K Cosine Similarity (SciPy CSR)
    tasks.append(
        ProceduralTask(
            name="ds_sparse_cosine_csr",
            domain="ds_opt",
            pattern="scipy_sparse_opt",
            mode="cpu_ds",
            problem=(
                "Compute cosine similarity between a query vector `q` (D,) and a sparse corpus matrix `X` (N, D) "
                "with ~98% zeros without dense O(N*D) Python loops."
            ),
            analysis=(
                "1. Dense loops process 98% zeros, wasting both memory bandwidth and CPU cycles.\n"
                "2. Representing `X` in `scipy.sparse.csr_matrix` skips all zeros in C++ SpMV (`X @ q`), "
                "reducing work from O(N*D) to O(nnz)."
            ),
            plan=(
                "1. Row-normalize CSR matrix once using `np.sqrt(X.multiply(X).sum(axis=1))`.\n"
                "2. Normalize query `q_norm = q / (np.linalg.norm(q) + 1e-12)`.\n"
                "3. Execute single SpMV `X @ q_norm / (row_norms + 1e-12)`."
            ),
            ref_code="""
import numpy as np
from scipy import sparse
def make_inputs(n, d, density):
    rng = np.random.default_rng(5)
    x = sparse.random(n, d, density=density, format="csr", random_state=5, dtype=np.float64)
    q = rng.standard_normal(d)
    return (x, q)
def reference_fn(x_csr, q):
    x_dense = x_csr.toarray()
    qn = np.linalg.norm(q) + 1e-12
    out = np.empty(len(x_dense), dtype=np.float64)
    for i in range(len(x_dense)):
        rn = np.linalg.norm(x_dense[i]) + 1e-12
        out[i] = float(np.dot(x_dense[i], q)) / (rn * qn)
    return out
""",
            opt_code="""
import numpy as np
def optimized_fn(x_csr, q):
    qn = np.linalg.norm(q) + 1e-12
    row_norms = np.sqrt(np.asarray(x_csr.multiply(x_csr).sum(axis=1)).ravel()) + 1e-12
    dots = x_csr @ q
    return dots / (row_norms * qn)
""",
            test_configs=[{"n": 50, "d": 200, "density": 0.05}],
            bench_config={"n": 1500, "d": 2000, "density": 0.02},
            atol=1e-6,
            rtol=1e-6,
        )
    )

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and hardware-verify procedural optimization blocks.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_ROOT / "raw" / "procedural_verified")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--skip-ds", action="store_true")
    parser.add_argument("--min-speedup", type=float, default=1.05)
    args = parser.parse_args()

    tasks: list[ProceduralTask] = []
    if not args.skip_gpu:
        tasks.extend(build_gpu_tasks())
    if not args.skip_ds:
        tasks.extend(build_ds_tasks())

    t0 = time.perf_counter()
    passed = 0
    failed = 0
    results_summary: list[dict[str, Any]] = []

    with ZstdShardWriter(args.out_dir, prefix="procedural_verified") as writer:
        for task in tasks:
            vr = verify_pair(
                ref_code=task.ref_code,
                opt_code=task.opt_code,
                test_configs=task.test_configs,
                bench_config=task.bench_config,
                mode=task.mode,
                bench_bytes=task.bench_bytes,
                atol=task.atol,
                rtol=task.rtol,
            )
            status = "PASS" if (vr.ok and vr.speedup >= args.min_speedup) else "FAIL/SLOW"
            print(f"  [{status:9s}] {task.name:38s} | {vr.to_verify_line()}", flush=True)
            results_summary.append({"name": task.name, "status": status, **vr.to_dict()})
            if vr.ok and vr.speedup >= args.min_speedup:
                passed += 1
                block_text = format_reasoning_block(
                    domain=task.domain,
                    pattern=task.pattern,
                    problem=f"{task.problem}\n\nReference implementation:\n```python\n{task.ref_code.strip()}\n```",
                    analysis=task.analysis,
                    plan=task.plan,
                    solution=f"```python\n{task.opt_code.strip()}\n```",
                    verify=vr.to_verify_line(),
                    hw=vr.gpu_name.replace(" ", "_") or "local",
                    speedup=f"{vr.speedup:.2f}x",
                    verified=True,
                )
                rec = DatasetRecord(
                    id=f"proc_{content_hash(task.name + block_text)}",
                    text=block_text,
                    source="rtx5080:procedural_verified",
                    stage="stage3_verified",
                    domain=task.domain,
                    kind="reasoning_block",
                    license="MIT",
                    verified=True,
                    overlaps_kernelbench=False,
                    cold_memory_eligible=True,
                    meta={"task": task.name, **vr.to_dict()},
                )
                rec.finalize()
                writer.write(rec)
            else:
                failed += 1

        stats_p = writer.write_stats({"passed": passed, "failed": failed, "tasks": results_summary})
        print(
            f"\n[procedural] DONE in {time.perf_counter()-t0:.1f}s -> "
            f"{passed}/{len(tasks)} verified blocks | stats: {stats_p}",
            flush=True,
        )


if __name__ == "__main__":
    main()
