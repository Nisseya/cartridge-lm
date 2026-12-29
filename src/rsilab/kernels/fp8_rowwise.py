"""Fused Blackwell (`sm_120`) / Hopper (`sm_90`) Rowwise FP8 Triton Kernels & Drop-in `FP8RowwiseLinear`.

Replaces eager multi-pass PyTorch quantization and `.t().contiguous()` copies with two
register-fused Triton kernels:
  1. `fp8_quant_rowwise(X)`           : 1-pass SRAM rowwise `amax / 448` -> `(X_fp8 [M, K], scale [M])`
  2. `fp8_quant_colwise_transpose(X)` : L2-fused colwise `amax / 448` + in-register `tl.trans` -> `(X_T_fp8 [K, M], scale [K])`

Zero `.t().contiguous()` copies in forward or backward! Registered as `torch.library.custom_op`
so `torch.compile(model)` traces cleanly through `FP8RowwiseLinear` without graph breaks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

_E4M3_MAX: float = 448.0
_FP8_EXCLUDE = ("lm_head", "pkm", "engram", "router", "lora", "alpha", "beta", "gate_proj", "mtp")


# ---------------------------------------------------------------------------
# Kernel 1: Fused Rowwise FP8 Quantization (1-pass SRAM for K <= 4096, 2-pass tiled for K > 4096)
# ---------------------------------------------------------------------------


@triton.jit
def _fp8_quant_rowwise_1pass_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    n_cols,
    stride_x,
    stride_q,
    FP8_MAX: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    amax = tl.maximum(amax, 1e-12)
    scale = amax * (1.0 / FP8_MAX)
    inv_scale = FP8_MAX / amax

    q = tl.clamp(x * inv_scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(q_ptr + row * stride_q + cols, q, mask=mask)
    tl.store(s_ptr + row, scale)


@triton.jit
def _fp8_quant_rowwise_tiled_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    n_cols,
    stride_x,
    stride_q,
    FP8_MAX: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    row_x = x_ptr + row * stride_x
    row_q = q_ptr + row * stride_q

    # Pass 1: find row amax across tiles
    amax = 1e-12
    for off in range(0, n_cols, BLOCK_K):
        cols = off + tl.arange(0, BLOCK_K)
        mask = cols < n_cols
        x = tl.load(row_x + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))

    scale = amax * (1.0 / FP8_MAX)
    inv_scale = FP8_MAX / amax
    tl.store(s_ptr + row, scale)

    # Pass 2: quantize & store (row hits L2 cache)
    for off in range(0, n_cols, BLOCK_K):
        cols = off + tl.arange(0, BLOCK_K)
        mask = cols < n_cols
        x = tl.load(row_x + cols, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        tl.store(row_q + cols, q, mask=mask)


# ---------------------------------------------------------------------------
# Kernel 2: Fused Column-wise FP8 Quantization + In-Register Transpose
# Input:  X [M, K] row-major BF16/FP16/FP32
# Output: Q_T [K, M] row-major float8_e4m3fn (so Q_T.T is [M, K] col-major!)
#         scale [K] float32
# ---------------------------------------------------------------------------


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 128}, num_warps=8, num_stages=2),
    ],
    key=["M", "K"],
)
@triton.jit
def _fp8_quant_colwise_transpose_kernel(
    x_ptr,
    qt_ptr,
    s_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_qtk,
    stride_qtm,
    FP8_MAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K

    # Pass 1: column-wise amax over M rows
    col_amax = tl.full((BLOCK_K,), 1e-12, dtype=tl.float32)
    for m_start in range(0, M, BLOCK_M):
        m_offs = m_start + tl.arange(0, BLOCK_M)
        mask = (m_offs[:, None] < M) & k_mask[None, :]
        x = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        col_amax = tl.maximum(col_amax, tl.max(tl.abs(x), axis=0))

    scale = col_amax * (1.0 / FP8_MAX)
    inv_scale = FP8_MAX / col_amax
    tl.store(s_ptr + k_offs, scale, mask=k_mask)

    # Pass 2: quantize + transpose in registers + coalesced store along M
    for m_start in range(0, M, BLOCK_M):
        m_offs = m_start + tl.arange(0, BLOCK_M)
        in_mask = (m_offs[:, None] < M) & k_mask[None, :]
        x = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=in_mask,
            other=0.0,
        ).to(tl.float32)
        q = tl.clamp(x * inv_scale[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
        q_t = tl.trans(q)  # [BLOCK_K, BLOCK_M]
        out_mask = k_mask[:, None] & (m_offs[None, :] < M)
        tl.store(
            qt_ptr + k_offs[:, None] * stride_qtk + m_offs[None, :] * stride_qtm,
            q_t,
            mask=out_mask,
        )


# ---------------------------------------------------------------------------
# torch.library.custom_op wrappers (100% torch.compile safe, zero graph breaks)
# ---------------------------------------------------------------------------


@torch.library.custom_op("rsilab::fp8_quant_rowwise", mutates_args=())
def fp8_quant_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    m, k = x_c.shape
    q = torch.empty((m, k), device=x_c.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((m,), device=x_c.device, dtype=torch.float32)
    if k <= 4096:
        block_k = triton.next_power_of_2(k)
        num_warps = 4 if block_k <= 1024 else 8
        _fp8_quant_rowwise_1pass_kernel[(m,)](
            x_c, q, s, k, x_c.stride(0), q.stride(0), FP8_MAX=_E4M3_MAX, BLOCK_K=block_k, num_warps=num_warps
        )
    else:
        _fp8_quant_rowwise_tiled_kernel[(m,)](
            x_c, q, s, k, x_c.stride(0), q.stride(0), FP8_MAX=_E4M3_MAX, BLOCK_K=2048, num_warps=8
        )
    return q, s


@fp8_quant_rowwise.register_fake
def _fp8_quant_rowwise_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    return (
        torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn),
        torch.empty((m,), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("rsilab::fp8_quant_colwise_t", mutates_args=())
def fp8_quant_colwise_transpose(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    m, k = x_c.shape
    qt = torch.empty((k, m), device=x_c.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((k,), device=x_c.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(k, meta["BLOCK_K"]),)
    _fp8_quant_colwise_transpose_kernel[grid](
        x_c,
        qt,
        s,
        m,
        k,
        x_c.stride(0),
        x_c.stride(1),
        qt.stride(0),
        qt.stride(1),
        FP8_MAX=_E4M3_MAX,
    )
    return qt, s


@fp8_quant_colwise_transpose.register_fake
def _fp8_quant_colwise_transpose_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    return (
        torch.empty((k, m), device=x.device, dtype=torch.float8_e4m3fn),
        torch.empty((k,), device=x.device, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# Autograd Function & Drop-in nn.Linear Subclass
# ---------------------------------------------------------------------------


class _FP8RowwiseLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        use_fast_accum_bwd: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        n = weight.shape[0]
        x_2d = x.reshape(-1, k)

        x_q, s_x = fp8_quant_rowwise(x_2d)
        w_q, s_w = fp8_quant_rowwise(weight)

        out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        out = torch._scaled_mm(
            x_q,
            w_q.t(),
            scale_a=s_x.view(-1, 1),
            scale_b=s_w.view(1, -1),
            out_dtype=out_dtype,
            use_fast_accum=True,
        )
        if bias is not None:
            out = out + bias.to(out_dtype)

        ctx.save_for_backward(x_2d, weight)
        ctx.has_bias = bias is not None
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.orig_shape = orig_shape
        ctx.n = n
        ctx.use_fast_accum_bwd = use_fast_accum_bwd
        return out.to(x.dtype).reshape(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        g_2d = grad_out.reshape(-1, ctx.n)
        out_x_dtype = ctx.x_dtype if ctx.x_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        out_w_dtype = ctx.w_dtype if ctx.w_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        fa = ctx.use_fast_accum_bwd

        # 1. grad_x = g_2d @ weight  -> (M, N) @ (N, K) = (M, K)
        g_q, s_g = fp8_quant_rowwise(g_2d)
        wt_q, s_wt = fp8_quant_colwise_transpose(weight)  # [K, N] row-major -> .t() is [N, K] col-major!
        grad_x = torch._scaled_mm(
            g_q,
            wt_q.t(),
            scale_a=s_g.view(-1, 1),
            scale_b=s_wt.view(1, -1),
            out_dtype=out_x_dtype,
            use_fast_accum=fa,
        )

        # 2. grad_w = g_2d^T @ x_2d  -> (N, M) @ (M, K) = (N, K)
        gt_q, s_gt = fp8_quant_colwise_transpose(g_2d)  # [N, M] row-major
        xt_q, s_xt = fp8_quant_colwise_transpose(x_2d)  # [K, M] row-major -> .t() is [M, K] col-major!
        grad_w = torch._scaled_mm(
            gt_q,
            xt_q.t(),
            scale_a=s_gt.view(-1, 1),
            scale_b=s_xt.view(1, -1),
            out_dtype=out_w_dtype,
            use_fast_accum=fa,
        )

        grad_bias = g_2d.sum(dim=0).to(ctx.w_dtype) if ctx.has_bias else None
        return grad_x.to(ctx.x_dtype).reshape(ctx.orig_shape), grad_w.to(ctx.w_dtype), grad_bias, None


class FP8RowwiseLinear(nn.Linear):
    """Drop-in `nn.Linear` using fused Blackwell sm_120 rowwise FP8 Triton kernels."""

    use_fast_accum_bwd: bool = False

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (
            self.training
            and input.is_cuda
            and self.weight.is_cuda
            and self.in_features % 16 == 0
            and self.out_features % 16 == 0
            and (input.numel() // self.in_features) % 16 == 0
            and (input.numel() // self.in_features) >= 64
        ):
            return _FP8RowwiseLinearFn.apply(input, self.weight, self.bias, self.use_fast_accum_bwd)
        return F.linear(input, self.weight, self.bias)


def convert_linears_to_fp8_rowwise(
    model: nn.Module,
    *,
    min_dim: int = 1024,
    use_fast_accum_bwd: bool = False,
) -> int:
    """In-place upgrade large hidden `nn.Linear` modules to `FP8RowwiseLinear`.

    Preserves 100% identical `state_dict()` keys and BF16 master weights.
    Excludes `lm_head`, `pkm`, `router`, `lora`, `alpha`, `beta`, `gate_proj`, `mtp`.
    """
    converted = 0
    for full_name, module in list(model.named_modules()):
        if not full_name:
            continue
        lname = full_name.lower()
        if any(ex in lname for ex in _FP8_EXCLUDE):
            continue
        if (
            type(module) is nn.Linear
            and module.in_features >= min_dim
            and module.out_features >= min_dim
            and module.in_features % 16 == 0
            and module.out_features % 16 == 0
        ):
            module.__class__ = FP8RowwiseLinear
            module.use_fast_accum_bwd = use_fast_accum_bwd
            converted += 1
    return converted
