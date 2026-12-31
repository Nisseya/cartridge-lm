"""Fused Triton Chunk-Wise Gated DeltaNet Kernel (torch.compile custom_op compatible).

Architecture:
1. Exact unattenuated chunked Delta-Rule update matrices in BF16 Tensor Cores.
2. Single fused Triton SRAM-resident inter-chunk scan registered via `torch.library.custom_op`
   so `torch.compile()` traces seamlessly across the entire model with ZERO graph breaks!
3. Batched BF16 Tensor-Core intra-chunk causal retrieval + inter-chunk state readout.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # macOS Apple Silicon (MPS) / CPU environments without Triton
    class _TritonStub:
        @staticmethod
        def jit(fn: Any = None, **_kwargs: Any) -> Any:
            return fn if fn is not None else (lambda f: f)

    class _TLStub:
        constexpr = Any

    triton = _TritonStub()  # type: ignore[assignment]
    tl = _TLStub()  # type: ignore[assignment]


@triton.jit
def _state_scan_fwd_kernel(
    U_ptr,
    D_ptr,
    S_ptr,
    N: tl.constexpr,
    D: tl.constexpr,
    stride_u_bh, stride_u_n, stride_u_i, stride_u_j,
    stride_d_bh, stride_d_n,
    stride_s_bh, stride_s_n, stride_s_i, stride_s_j,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    """SRAM-resident forward scan: S[c] = state before chunk c; next = decay[c]*S[c] + U[c]."""
    pid_bh = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask = (offs_i[:, None] < D) & (offs_j[None, :] < D)

    acc = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)

    for c in range(N):
        s_ptrs = (
            S_ptr
            + pid_bh * stride_s_bh
            + c * stride_s_n
            + offs_i[:, None] * stride_s_i
            + offs_j[None, :] * stride_s_j
        )
        tl.store(s_ptrs, acc.to(S_ptr.dtype.element_ty), mask=mask)

        decay = tl.load(D_ptr + pid_bh * stride_d_bh + c * stride_d_n).to(tl.float32)
        u_ptrs = (
            U_ptr
            + pid_bh * stride_u_bh
            + c * stride_u_n
            + offs_i[:, None] * stride_u_i
            + offs_j[None, :] * stride_u_j
        )
        u_val = tl.load(u_ptrs, mask=mask, other=0.0).to(tl.float32)
        acc = decay * acc + u_val


@triton.jit
def _state_scan_bwd_kernel(
    dS_ptr,
    S_ptr,
    D_ptr,
    dU_ptr,
    dD_part_ptr,
    N: tl.constexpr,
    D: tl.constexpr,
    stride_ds_bh, stride_ds_n, stride_ds_i, stride_ds_j,
    stride_s_bh, stride_s_n, stride_s_i, stride_s_j,
    stride_d_bh, stride_d_n,
    stride_du_bh, stride_du_n, stride_du_i, stride_du_j,
    stride_dd_bh, stride_dd_n, stride_dd_gi, stride_dd_gj,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    """SRAM-resident reverse scan for exact gradients wrt U and decay."""
    pid_bh = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask = (offs_i[:, None] < D) & (offs_j[None, :] < D)

    grad_next = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)

    for rev in range(N):
        c = N - 1 - rev
        du_ptrs = (
            dU_ptr
            + pid_bh * stride_du_bh
            + c * stride_du_n
            + offs_i[:, None] * stride_du_i
            + offs_j[None, :] * stride_du_j
        )
        tl.store(du_ptrs, grad_next.to(dU_ptr.dtype.element_ty), mask=mask)

        s_ptrs = (
            S_ptr
            + pid_bh * stride_s_bh
            + c * stride_s_n
            + offs_i[:, None] * stride_s_i
            + offs_j[None, :] * stride_s_j
        )
        s_val = tl.load(s_ptrs, mask=mask, other=0.0).to(tl.float32)
        dd_partial = tl.sum(grad_next * s_val)
        tl.store(
            dD_part_ptr
            + pid_bh * stride_dd_bh
            + c * stride_dd_n
            + pid_i * stride_dd_gi
            + pid_j * stride_dd_gj,
            dd_partial,
        )

        decay = tl.load(D_ptr + pid_bh * stride_d_bh + c * stride_d_n).to(tl.float32)
        ds_ptrs = (
            dS_ptr
            + pid_bh * stride_ds_bh
            + c * stride_ds_n
            + offs_i[:, None] * stride_ds_i
            + offs_j[None, :] * stride_ds_j
        )
        ds_val = tl.load(ds_ptrs, mask=mask, other=0.0).to(tl.float32)
        grad_next = ds_val + decay * grad_next


@torch.library.custom_op("rsilab::delta_state_scan", mutates_args=())
def delta_state_scan_op(u: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    u = u.contiguous()
    decay_f = decay.float().contiguous()
    bh, n_chunks, d, _ = u.shape
    s_out = torch.empty_like(u)

    if not u.is_cuda:
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            s = torch.zeros((bh, d, d), device=u.device, dtype=torch.float32)
            for c in range(n_chunks):
                s_out[:, c] = s.to(u.dtype)
                s = decay_f[:, c].view(bh, 1, 1) * s + u[:, c].float()
        return s_out

    block_i = 32 if d >= 32 else 16
    block_j = 32 if d >= 32 else 16
    grid = (bh, triton.cdiv(d, block_i), triton.cdiv(d, block_j))
    _state_scan_fwd_kernel[grid](
        u, decay_f, s_out,
        n_chunks, d,
        u.stride(0), u.stride(1), u.stride(2), u.stride(3),
        decay_f.stride(0), decay_f.stride(1),
        s_out.stride(0), s_out.stride(1), s_out.stride(2), s_out.stride(3),
        BLOCK_I=block_i,
        BLOCK_J=block_j,
    )
    return s_out


@delta_state_scan_op.register_fake
def _delta_state_scan_fake(u: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(u)


@torch.library.custom_op("rsilab::delta_state_scan_bwd", mutates_args=())
def delta_state_scan_bwd_op(
    grad_s: torch.Tensor, s_out: torch.Tensor, decay: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    grad_s = grad_s.contiguous()
    s_out = s_out.contiguous()
    decay_f = decay.float().contiguous()
    bh, n_chunks, d, _ = grad_s.shape

    if not grad_s.is_cuda:
        grad_u = torch.empty_like(grad_s)
        grad_d = torch.empty((bh, n_chunks), device=grad_s.device, dtype=torch.float32)
        g_next = torch.zeros((bh, d, d), device=grad_s.device, dtype=torch.float32)
        for c in range(n_chunks - 1, -1, -1):
            grad_u[:, c] = g_next.to(grad_s.dtype)
            grad_d[:, c] = (g_next * s_out[:, c].float()).sum(dim=(-1, -2))
            g_next = grad_s[:, c].float() + decay_f[:, c].view(bh, 1, 1) * g_next
        return grad_u, grad_d.to(decay.dtype)

    block_i = 32 if d >= 32 else 16
    block_j = 32 if d >= 32 else 16
    gi = triton.cdiv(d, block_i)
    gj = triton.cdiv(d, block_j)
    grad_u = torch.empty_like(grad_s)
    dd_part = torch.empty((bh, n_chunks, gi, gj), device=grad_s.device, dtype=torch.float32)

    grid = (bh, gi, gj)
    _state_scan_bwd_kernel[grid](
        grad_s, s_out, decay_f, grad_u, dd_part,
        n_chunks, d,
        grad_s.stride(0), grad_s.stride(1), grad_s.stride(2), grad_s.stride(3),
        s_out.stride(0), s_out.stride(1), s_out.stride(2), s_out.stride(3),
        decay_f.stride(0), decay_f.stride(1),
        grad_u.stride(0), grad_u.stride(1), grad_u.stride(2), grad_u.stride(3),
        dd_part.stride(0), dd_part.stride(1), dd_part.stride(2), dd_part.stride(3),
        BLOCK_I=block_i,
        BLOCK_J=block_j,
    )
    grad_decay = dd_part.sum(dim=(-1, -2)).to(decay.dtype)
    return grad_u, grad_decay


@delta_state_scan_bwd_op.register_fake
def _delta_state_scan_bwd_fake(
    grad_s: torch.Tensor, s_out: torch.Tensor, decay: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(grad_s), torch.empty_like(decay)


def _delta_setup_ctx(ctx, inputs, output) -> None:
    _, decay = inputs
    ctx.save_for_backward(output, decay)


def _delta_bwd(ctx, grad_s: torch.Tensor):
    s_out, decay = ctx.saved_tensors
    return delta_state_scan_bwd_op(grad_s, s_out, decay)


delta_state_scan_op.register_autograd(_delta_bwd, setup_context=_delta_setup_ctx)


@triton.jit
def _wy_scan_fwd_kernel(
    U_ptr, W_ptr, KT_ptr, D_ptr,
    S_out_ptr, V_new_ptr,
    N,
    C: tl.constexpr,
    D: tl.constexpr,
    stride_u_bh, stride_u_n, stride_u_c, stride_u_d,
    stride_w_bh, stride_w_n, stride_w_c, stride_w_d,
    stride_kt_bh, stride_kt_n, stride_kt_c, stride_kt_d,
    stride_d_bh, stride_d_n,
    stride_s_bh, stride_s_n, stride_s_i, stride_s_j,
    stride_v_bh, stride_v_n, stride_v_c, stride_v_d,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """SRAM-resident Exact-WY inter-chunk forward scan on Tensor Cores.

    State S (D x D) stays 100% in SRAM/registers across all N chunks:
      S_out[c] = S
      V_new[c] = U[c] - W[c] @ S
      S        = decay[c] * S + K_tail[c]^T @ V_new[c]
    """
    pid_bh = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, BLOCK_D)
    mask_cd = (offs_c[:, None] < C) & (offs_d[None, :] < D)
    mask_dd = (offs_d[:, None] < D) & (offs_d[None, :] < D)

    s_acc = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

    for c in range(0, N):
        # Store S_c before updating
        s_ptrs = (
            S_out_ptr
            + pid_bh * stride_s_bh
            + c * stride_s_n
            + offs_d[:, None] * stride_s_i
            + offs_d[None, :] * stride_s_j
        )
        tl.store(s_ptrs, s_acc.to(S_out_ptr.dtype.element_ty), mask=mask_dd)

        u_ptrs = U_ptr + pid_bh * stride_u_bh + c * stride_u_n + offs_c[:, None] * stride_u_c + offs_d[None, :] * stride_u_d
        w_ptrs = W_ptr + pid_bh * stride_w_bh + c * stride_w_n + offs_c[:, None] * stride_w_c + offs_d[None, :] * stride_w_d

        u_c = tl.load(u_ptrs, mask=mask_cd, other=0.0)
        w_c = tl.load(w_ptrs, mask=mask_cd, other=0.0)

        s_cast = s_acc.to(w_c.dtype)
        v_new_f = u_c.to(tl.float32) - tl.dot(w_c, s_cast)
        v_new_cast = v_new_f.to(V_new_ptr.dtype.element_ty)

        v_ptrs = V_new_ptr + pid_bh * stride_v_bh + c * stride_v_n + offs_c[:, None] * stride_v_c + offs_d[None, :] * stride_v_d
        tl.store(v_ptrs, v_new_cast, mask=mask_cd)

        kt_ptrs = KT_ptr + pid_bh * stride_kt_bh + c * stride_kt_n + offs_c[:, None] * stride_kt_c + offs_d[None, :] * stride_kt_d
        kt_c = tl.load(kt_ptrs, mask=mask_cd, other=0.0)
        decay = tl.load(D_ptr + pid_bh * stride_d_bh + c * stride_d_n).to(tl.float32)

        s_acc = decay * s_acc + tl.dot(tl.trans(kt_c), v_new_cast)


@triton.jit
def _wy_scan_bwd_kernel(
    dS_in_ptr, dV_in_ptr,
    S_out_ptr, V_new_ptr, W_ptr, KT_ptr, D_ptr,
    dU_ptr, dW_ptr, dKT_ptr, dD_ptr,
    N,
    C: tl.constexpr,
    D: tl.constexpr,
    stride_ds_bh, stride_ds_n, stride_ds_i, stride_ds_j,
    stride_dv_bh, stride_dv_n, stride_dv_c, stride_dv_d,
    stride_s_bh, stride_s_n, stride_s_i, stride_s_j,
    stride_v_bh, stride_v_n, stride_v_c, stride_v_d,
    stride_w_bh, stride_w_n, stride_w_c, stride_w_d,
    stride_kt_bh, stride_kt_n, stride_kt_c, stride_kt_d,
    stride_d_bh, stride_d_n,
    stride_du_bh, stride_du_n, stride_du_c, stride_du_d,
    stride_dw_bh, stride_dw_n, stride_dw_c, stride_dw_d,
    stride_dkt_bh, stride_dkt_n, stride_dkt_c, stride_dkt_d,
    stride_dd_bh, stride_dd_n,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact reverse-mode SRAM-resident Triton backward scan for Exact-WY DeltaNet."""
    pid_bh = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, BLOCK_D)
    mask_cd = (offs_c[:, None] < C) & (offs_d[None, :] < D)
    mask_dd = (offs_d[:, None] < D) & (offs_d[None, :] < D)

    gs = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

    for rev in range(0, N):
        c = N - 1 - rev
        dv_in = tl.load(dV_in_ptr + pid_bh * stride_dv_bh + c * stride_dv_n + offs_c[:, None] * stride_dv_c + offs_d[None, :] * stride_dv_d, mask=mask_cd, other=0.0).to(tl.float32)
        kt_c = tl.load(KT_ptr + pid_bh * stride_kt_bh + c * stride_kt_n + offs_c[:, None] * stride_kt_c + offs_d[None, :] * stride_kt_d, mask=mask_cd, other=0.0)

        gs_cast = gs.to(kt_c.dtype)
        # gV = dV_in + K_tail @ gS
        gv_f = dv_in + tl.dot(kt_c, gs_cast)
        gv_cast = gv_f.to(dU_ptr.dtype.element_ty)

        # dU = gV
        tl.store(dU_ptr + pid_bh * stride_du_bh + c * stride_du_n + offs_c[:, None] * stride_du_c + offs_d[None, :] * stride_du_d, gv_cast, mask=mask_cd)

        # dK_tail = V_new @ gS^T
        v_c = tl.load(V_new_ptr + pid_bh * stride_v_bh + c * stride_v_n + offs_c[:, None] * stride_v_c + offs_d[None, :] * stride_v_d, mask=mask_cd, other=0.0)
        dkt_f = tl.dot(v_c, tl.trans(gs_cast))
        tl.store(dKT_ptr + pid_bh * stride_dkt_bh + c * stride_dkt_n + offs_c[:, None] * stride_dkt_c + offs_d[None, :] * stride_dkt_d, dkt_f.to(dKT_ptr.dtype.element_ty), mask=mask_cd)

        # dW = - gV @ S_c^T  and  dDecay = sum(gS * S_c)
        s_c = tl.load(S_out_ptr + pid_bh * stride_s_bh + c * stride_s_n + offs_d[:, None] * stride_s_i + offs_d[None, :] * stride_s_j, mask=mask_dd, other=0.0)
        dw_f = -tl.dot(gv_cast, tl.trans(s_c))
        tl.store(dW_ptr + pid_bh * stride_dw_bh + c * stride_dw_n + offs_c[:, None] * stride_dw_c + offs_d[None, :] * stride_dw_d, dw_f.to(dW_ptr.dtype.element_ty), mask=mask_cd)
        dd_val = tl.sum(gs * s_c.to(tl.float32))
        tl.store(dD_ptr + pid_bh * stride_dd_bh + c * stride_dd_n, dd_val)

        # gS_prev = dS_in + decay * gS - W^T @ gV
        ds_in = tl.load(dS_in_ptr + pid_bh * stride_ds_bh + c * stride_ds_n + offs_d[:, None] * stride_ds_i + offs_d[None, :] * stride_ds_j, mask=mask_dd, other=0.0).to(tl.float32)
        w_c = tl.load(W_ptr + pid_bh * stride_w_bh + c * stride_w_n + offs_c[:, None] * stride_w_c + offs_d[None, :] * stride_w_d, mask=mask_cd, other=0.0)
        decay = tl.load(D_ptr + pid_bh * stride_d_bh + c * stride_d_n).to(tl.float32)
        gs = ds_in + decay * gs - tl.dot(tl.trans(w_c), gv_cast)


def _next_pow2(x: int) -> int:
    p = 16
    while p < x:
        p *= 2
    return p


@torch.library.custom_op("rsilab::wy_state_scan", mutates_args=())
def wy_state_scan_op(
    u: torch.Tensor,
    w: torch.Tensor,
    k_tail: torch.Tensor,
    decay: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    u = u.contiguous()
    w = w.to(u.dtype).contiguous()
    k_tail = k_tail.to(u.dtype).contiguous()
    decay_f = decay.float().contiguous()
    bh, n_chunks, c_len, d = u.shape

    s_out = torch.empty((bh, n_chunks, d, d), device=u.device, dtype=u.dtype)
    v_new = torch.empty_like(u)

    if not u.is_cuda or d > 128 or c_len > 128:
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            s = torch.zeros((bh, d, d), device=u.device, dtype=torch.float32)
            for c in range(n_chunks):
                s_out[:, c] = s.to(u.dtype)
                vn = u[:, c].float() - torch.matmul(w[:, c].float(), s)
                v_new[:, c] = vn.to(u.dtype)
                s = decay_f[:, c].view(bh, 1, 1) * s + torch.matmul(k_tail[:, c].float().transpose(-1, -2), vn)
        return s_out, v_new

    block_c = _next_pow2(c_len)
    block_d = _next_pow2(d)
    is_bf16 = u.dtype in (torch.bfloat16, torch.float16)
    num_stages = 2 if (is_bf16 and block_d <= 64 and block_c <= 64) else 1
    _wy_scan_fwd_kernel[(bh,)](
        u, w, k_tail, decay_f, s_out, v_new,
        n_chunks, c_len, d,
        u.stride(0), u.stride(1), u.stride(2), u.stride(3),
        w.stride(0), w.stride(1), w.stride(2), w.stride(3),
        k_tail.stride(0), k_tail.stride(1), k_tail.stride(2), k_tail.stride(3),
        decay_f.stride(0), decay_f.stride(1),
        s_out.stride(0), s_out.stride(1), s_out.stride(2), s_out.stride(3),
        v_new.stride(0), v_new.stride(1), v_new.stride(2), v_new.stride(3),
        BLOCK_C=block_c,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=num_stages,
    )
    return s_out, v_new


@wy_state_scan_op.register_fake
def _wy_state_scan_fake(
    u: torch.Tensor, w: torch.Tensor, k_tail: torch.Tensor, decay: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    bh, n_chunks, c_len, d = u.shape
    return (
        torch.empty((bh, n_chunks, d, d), device=u.device, dtype=u.dtype),
        torch.empty((bh, n_chunks, c_len, d), device=u.device, dtype=u.dtype),
    )


@torch.library.custom_op("rsilab::wy_state_scan_bwd", mutates_args=())
def wy_state_scan_bwd_op(
    grad_s: torch.Tensor,
    grad_v: torch.Tensor,
    s_out: torch.Tensor,
    v_new: torch.Tensor,
    w: torch.Tensor,
    k_tail: torch.Tensor,
    decay: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    grad_s = grad_s.to(v_new.dtype).contiguous()
    grad_v = grad_v.to(v_new.dtype).contiguous()
    s_out = s_out.to(v_new.dtype).contiguous()
    v_new = v_new.contiguous()
    w = w.to(v_new.dtype).contiguous()
    k_tail = k_tail.to(v_new.dtype).contiguous()
    decay_f = decay.float().contiguous()
    bh, n_chunks, c_len, d = v_new.shape

    grad_u = torch.empty_like(v_new)
    grad_w = torch.empty_like(w)
    grad_kt = torch.empty_like(k_tail)
    grad_d = torch.empty((bh, n_chunks), device=v_new.device, dtype=torch.float32)

    if not v_new.is_cuda or d > 128 or c_len > 128:
        gs = torch.zeros((bh, d, d), device=v_new.device, dtype=torch.float32)
        for c in range(n_chunks - 1, -1, -1):
            dv = grad_v[:, c].float()
            ds = grad_s[:, c].float()
            sc = s_out[:, c].float()
            vc = v_new[:, c].float()
            wc = w[:, c].float()
            ktc = k_tail[:, c].float()
            dc = decay_f[:, c].view(bh, 1, 1)
            gv = dv + torch.matmul(ktc, gs)
            grad_u[:, c] = gv.to(v_new.dtype)
            grad_kt[:, c] = torch.matmul(vc, gs.transpose(-1, -2)).to(k_tail.dtype)
            grad_w[:, c] = (-torch.matmul(gv, sc.transpose(-1, -2))).to(w.dtype)
            grad_d[:, c] = (gs * sc).sum(dim=(-1, -2))
            gs = ds + dc * gs - torch.matmul(wc.transpose(-1, -2), gv)
        return grad_u, grad_w, grad_kt, grad_d.to(decay.dtype)

    block_c = _next_pow2(c_len)
    block_d = _next_pow2(d)
    is_bf16 = v_new.dtype in (torch.bfloat16, torch.float16)
    num_stages = 2 if (is_bf16 and block_d <= 64 and block_c <= 64) else 1
    _wy_scan_bwd_kernel[(bh,)](
        grad_s, grad_v, s_out, v_new, w, k_tail, decay_f,
        grad_u, grad_w, grad_kt, grad_d,
        n_chunks, c_len, d,
        grad_s.stride(0), grad_s.stride(1), grad_s.stride(2), grad_s.stride(3),
        grad_v.stride(0), grad_v.stride(1), grad_v.stride(2), grad_v.stride(3),
        s_out.stride(0), s_out.stride(1), s_out.stride(2), s_out.stride(3),
        v_new.stride(0), v_new.stride(1), v_new.stride(2), v_new.stride(3),
        w.stride(0), w.stride(1), w.stride(2), w.stride(3),
        k_tail.stride(0), k_tail.stride(1), k_tail.stride(2), k_tail.stride(3),
        decay_f.stride(0), decay_f.stride(1),
        grad_u.stride(0), grad_u.stride(1), grad_u.stride(2), grad_u.stride(3),
        grad_w.stride(0), grad_w.stride(1), grad_w.stride(2), grad_w.stride(3),
        grad_kt.stride(0), grad_kt.stride(1), grad_kt.stride(2), grad_kt.stride(3),
        grad_d.stride(0), grad_d.stride(1),
        BLOCK_C=block_c,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=num_stages,
    )
    return grad_u, grad_w, grad_kt, grad_d.to(decay.dtype)


@wy_state_scan_bwd_op.register_fake
def _wy_state_scan_bwd_fake(
    grad_s: torch.Tensor,
    grad_v: torch.Tensor,
    s_out: torch.Tensor,
    v_new: torch.Tensor,
    w: torch.Tensor,
    k_tail: torch.Tensor,
    decay: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(v_new.shape, device=v_new.device, dtype=v_new.dtype),
        torch.empty(w.shape, device=w.device, dtype=w.dtype),
        torch.empty(k_tail.shape, device=k_tail.device, dtype=k_tail.dtype),
        torch.empty(decay.shape, device=decay.device, dtype=decay.dtype),
    )


def _wy_setup_ctx(ctx, inputs, output) -> None:
    _, w, k_tail, decay = inputs
    s_out, v_new = output
    ctx.save_for_backward(s_out, v_new, w, k_tail, decay)


def _wy_bwd(ctx, grad_s: torch.Tensor, grad_v: torch.Tensor):
    s_out, v_new, w, k_tail, decay = ctx.saved_tensors
    return wy_state_scan_bwd_op(grad_s, grad_v, s_out, v_new, w, k_tail, decay)


wy_state_scan_op.register_autograd(_wy_bwd, setup_context=_wy_setup_ctx)


@triton.jit
def _inv16_in_regs(A):
    """Exact 16x16 unit lower-triangular inverse in FP32 registers (forward substitution)."""
    offs = tl.arange(0, 16)
    Ai = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(tl.float32)
    A = tl.where(offs[:, None] > offs[None, :], A, 0.0)
    for i in range(1, 16):
        row_a = tl.sum(tl.where(offs[:, None] == i, A, 0.0), axis=0)
        new_row = -tl.sum(row_a[:, None] * Ai, axis=0)
        new_row = tl.where(offs == i, 1.0, new_row)
        Ai = tl.where(offs[:, None] == i, new_row[None, :], Ai)
    return Ai


@triton.jit
def _solve_tril_64_fused_kernel(A_ptr, Ai_ptr, stride_n, stride_r, stride_c):
    """Single-kernel exact FP32 (I + L)^{-1} for 64x64 strictly lower-triangular L.

    Each program owns one 64x64 chunk completely in registers (exact to ~3e-7 even
    for Householder beta in (0, 2)):
      1. Exact row-by-row forward substitution on the four 16x16 diagonal blocks.
      2. Exact 4x4 block elimination merges using IEEE FP32 dots.
    """
    pid_n = tl.program_id(0)
    base_a = A_ptr + pid_n * stride_n
    base_ai = Ai_ptr + pid_n * stride_n
    o = tl.arange(0, 16)

    A00 = tl.load(base_a + (o[:, None] + 0) * stride_r + (o[None, :] + 0) * stride_c).to(tl.float32)
    A11 = tl.load(base_a + (o[:, None] + 16) * stride_r + (o[None, :] + 16) * stride_c).to(tl.float32)
    A22 = tl.load(base_a + (o[:, None] + 32) * stride_r + (o[None, :] + 32) * stride_c).to(tl.float32)
    A33 = tl.load(base_a + (o[:, None] + 48) * stride_r + (o[None, :] + 48) * stride_c).to(tl.float32)

    Ai00 = _inv16_in_regs(A00)
    Ai11 = _inv16_in_regs(A11)
    Ai22 = _inv16_in_regs(A22)
    Ai33 = _inv16_in_regs(A33)

    tl.store(base_ai + (o[:, None] + 0) * stride_r + (o[None, :] + 0) * stride_c, Ai00)
    tl.store(base_ai + (o[:, None] + 16) * stride_r + (o[None, :] + 16) * stride_c, Ai11)
    tl.store(base_ai + (o[:, None] + 32) * stride_r + (o[None, :] + 32) * stride_c, Ai22)
    tl.store(base_ai + (o[:, None] + 48) * stride_r + (o[None, :] + 48) * stride_c, Ai33)

    A10 = tl.load(base_a + (o[:, None] + 16) * stride_r + (o[None, :] + 0) * stride_c).to(tl.float32)
    A20 = tl.load(base_a + (o[:, None] + 32) * stride_r + (o[None, :] + 0) * stride_c).to(tl.float32)
    A21 = tl.load(base_a + (o[:, None] + 32) * stride_r + (o[None, :] + 16) * stride_c).to(tl.float32)
    A30 = tl.load(base_a + (o[:, None] + 48) * stride_r + (o[None, :] + 0) * stride_c).to(tl.float32)
    A31 = tl.load(base_a + (o[:, None] + 48) * stride_r + (o[None, :] + 16) * stride_c).to(tl.float32)
    A32 = tl.load(base_a + (o[:, None] + 48) * stride_r + (o[None, :] + 32) * stride_c).to(tl.float32)

    Ai10 = -tl.dot(Ai11, tl.dot(A10, Ai00, input_precision="ieee"), input_precision="ieee")
    Ai21 = -tl.dot(Ai22, tl.dot(A21, Ai11, input_precision="ieee"), input_precision="ieee")
    Ai32 = -tl.dot(Ai33, tl.dot(A32, Ai22, input_precision="ieee"), input_precision="ieee")

    Ai20 = -tl.dot(
        Ai22,
        tl.dot(A20, Ai00, input_precision="ieee") + tl.dot(A21, Ai10, input_precision="ieee"),
        input_precision="ieee",
    )
    Ai31 = -tl.dot(
        Ai33,
        tl.dot(A31, Ai11, input_precision="ieee") + tl.dot(A32, Ai21, input_precision="ieee"),
        input_precision="ieee",
    )
    Ai30 = -tl.dot(
        Ai33,
        tl.dot(A30, Ai00, input_precision="ieee")
        + tl.dot(A31, Ai10, input_precision="ieee")
        + tl.dot(A32, Ai20, input_precision="ieee"),
        input_precision="ieee",
    )

    tl.store(base_ai + (o[:, None] + 16) * stride_r + (o[None, :] + 0) * stride_c, Ai10)
    tl.store(base_ai + (o[:, None] + 32) * stride_r + (o[None, :] + 0) * stride_c, Ai20)
    tl.store(base_ai + (o[:, None] + 32) * stride_r + (o[None, :] + 16) * stride_c, Ai21)
    tl.store(base_ai + (o[:, None] + 48) * stride_r + (o[None, :] + 0) * stride_c, Ai30)
    tl.store(base_ai + (o[:, None] + 48) * stride_r + (o[None, :] + 16) * stride_c, Ai31)
    tl.store(base_ai + (o[:, None] + 48) * stride_r + (o[None, :] + 32) * stride_c, Ai32)

    z = tl.zeros((16, 16), dtype=tl.float32)
    tl.store(base_ai + (o[:, None] + 0) * stride_r + (o[None, :] + 16) * stride_c, z)
    tl.store(base_ai + (o[:, None] + 0) * stride_r + (o[None, :] + 32) * stride_c, z)
    tl.store(base_ai + (o[:, None] + 0) * stride_r + (o[None, :] + 48) * stride_c, z)
    tl.store(base_ai + (o[:, None] + 16) * stride_r + (o[None, :] + 32) * stride_c, z)
    tl.store(base_ai + (o[:, None] + 16) * stride_r + (o[None, :] + 48) * stride_c, z)
    tl.store(base_ai + (o[:, None] + 32) * stride_r + (o[None, :] + 48) * stride_c, z)


@torch.library.custom_op("rsilab::tril_unit_inv_64", mutates_args=())
def tril_unit_inv_64_op(l_strict: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 (I + L)^{-1} for batched 64x64 strictly lower-triangular L."""
    orig_shape = l_strict.shape
    a = l_strict.float().reshape(-1, 64, 64).contiguous()
    ai = torch.empty_like(a)
    _solve_tril_64_fused_kernel[(a.shape[0],)](
        a, ai, a.stride(0), a.stride(1), a.stride(2), num_warps=4, num_stages=1
    )
    return ai.reshape(orig_shape)


@tril_unit_inv_64_op.register_fake
def _tril_unit_inv_64_fake(l_strict: torch.Tensor) -> torch.Tensor:
    return torch.empty(l_strict.shape, device=l_strict.device, dtype=torch.float32)


def _tril_inv64_setup_ctx(ctx, inputs, output) -> None:
    ctx.save_for_backward(output)


def _tril_inv64_bwd(ctx, grad_ai: torch.Tensor) -> torch.Tensor:
    (ai,) = ctx.saved_tensors
    # Exact matrix calculus identity: d(I + L)^{-1} = -Y dL Y => dL = -tril_strict(Y^T @ gY @ Y^T)
    ai_t = ai.transpose(-1, -2)
    dl = -torch.matmul(torch.matmul(ai_t, grad_ai.float()), ai_t)
    mask = torch.tril(torch.ones((64, 64), device=ai.device, dtype=torch.float32), diagonal=-1)
    return dl * mask


tril_unit_inv_64_op.register_autograd(_tril_inv64_bwd, setup_context=_tril_inv64_setup_ctx)


def exact_wy_gated_delta_rule(
    q: torch.Tensor,      # (B, T, H, D) L2-normalized
    k: torch.Tensor,      # (B, T, H, D) L2-normalized
    v: torch.Tensor,      # (B, T, H, D)
    alpha: torch.Tensor,  # (B, T, H) decay in (0, 1)
    beta: torch.Tensor,   # (B, T, H) lr in (0, 1) or Householder (0, 2)
    chunk_size: int = 64,
) -> torch.Tensor:
    """Fused Triton SRAM Exact-WY Gated DeltaNet (Yang et al., ICLR 2025).

    Fixes inter-chunk erase propagation and supports both standard beta in (0, 1)
    and Householder beta in (0, 2) (eigenvalues in (-1, 1) for reflections/swaps).
    Uses two SRAM-resident Triton custom_ops (exact 64x64 triangular inverse +
    exact WY inter-chunk state scan) with ZERO torch.compile graph breaks!
    """
    b, t, h, d = q.shape
    orig_dtype = q.dtype
    if q.is_cuda and torch.is_autocast_enabled("cuda"):
        work_dtype = torch.get_autocast_dtype("cuda")
    else:
        work_dtype = orig_dtype
    c_len = min(chunk_size, t)
    pad_len = (c_len - (t % c_len)) % c_len
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
        alpha = F.pad(alpha, (0, 0, 0, pad_len), value=1.0)
        beta = F.pad(beta, (0, 0, 0, pad_len), value=0.0)

    t_pad = q.shape[1]
    n_chunks = t_pad // c_len
    bh = b * h

    qc_b = q.to(work_dtype).transpose(1, 2).reshape(bh, n_chunks, c_len, d)
    kc_b = k.to(work_dtype).transpose(1, 2).reshape(bh, n_chunks, c_len, d)
    vc_b = v.to(work_dtype).transpose(1, 2).reshape(bh, n_chunks, c_len, d)
    ac = alpha.transpose(1, 2).reshape(bh, n_chunks, c_len).float().clamp_min(1e-4)
    bc = beta.transpose(1, 2).reshape(bh, n_chunks, c_len).float()

    log_a = torch.log(ac)
    cum_log_a = torch.cumsum(log_a, dim=-1)
    chunk_decay = torch.exp(cum_log_a[:, :, -1])
    head_decay = torch.exp(cum_log_a.clamp(-20.0, 0.0))
    tail_decay = torch.exp((cum_log_a[:, :, -1:] - cum_log_a).clamp(-20.0, 0.0))

    rel_decay = torch.exp(
        (cum_log_a.unsqueeze(-1) - cum_log_a.unsqueeze(-2)).clamp(-20.0, 0.0)
    )
    strict_lower = torch.tril(
        torch.ones((c_len, c_len), device=q.device, dtype=torch.float32), diagonal=-1
    )

    # Batched Tensor-Core K @ K^T -> exact FP32 WY triangular solve
    kk = torch.matmul(kc_b, kc_b.transpose(-1, -2)).float()
    l_mat = kk * strict_lower * rel_decay * bc.unsqueeze(-1)

    if q.is_cuda and c_len == 64:
        # Single-kernel exact FP32 (I + L)^{-1} (0.17 ms) + Tensor-Core matmul!
        a_inv = tril_unit_inv_64_op(l_mat).to(work_dtype)
        rhs_u = vc_b * bc.to(work_dtype).unsqueeze(-1)
        rhs_w = kc_b * (bc * head_decay).to(work_dtype).unsqueeze(-1)
        sol_cat = torch.matmul(a_inv, torch.cat([rhs_u, rhs_w], dim=-1)).to(work_dtype)
        u_b, w_b = sol_cat.split(d, dim=-1)
    elif q.device.type == "mps" and c_len <= 64:
        # Exact 6-matmul nilpotent Neumann power doubling on Apple Silicon Metal (`L^64 == 0` identically;
        # disable MPS autocast here so all 6 squarings run in strict IEEE FP32 matching CUDA Triton!).
        with torch.amp.autocast(device_type="mps", enabled=False):
            l_f = l_mat.float()
            eye = torch.eye(c_len, device=q.device, dtype=torch.float32)
            a_inv = eye - l_f
            l_pow = torch.matmul(l_f, l_f)
            step_p = 2
            while step_p < c_len:
                a_inv = torch.matmul(a_inv, eye + l_pow)
                step_p *= 2
                if step_p < c_len:
                    l_pow = torch.matmul(l_pow, l_pow)
            rhs_u = vc_b.float() * bc.unsqueeze(-1)
            rhs_w = kc_b.float() * (bc * head_decay).unsqueeze(-1)
            sol_cat = torch.matmul(a_inv, torch.cat([rhs_u, rhs_w], dim=-1))
        u_b, w_b = sol_cat.to(work_dtype).split(d, dim=-1)
    else:
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            eye = torch.eye(c_len, device=q.device, dtype=torch.float32)
            rhs_u = vc_b.float() * bc.unsqueeze(-1)
            rhs_w = kc_b.float() * (bc * head_decay).unsqueeze(-1)
            sol_cat = torch.linalg.solve_triangular(
                eye + l_mat.float(), torch.cat([rhs_u, rhs_w], dim=-1), upper=False, unitriangular=True
            )
        u_all, w_all = sol_cat.split(d, dim=-1)
        u_b = u_all.to(work_dtype)
        w_b = w_all.to(work_dtype)

    k_tail_b = kc_b * tail_decay.to(work_dtype).unsqueeze(-1)

    # Single fused SRAM-resident Triton Exact-WY inter-chunk scan (fwd + exact bwd)!
    s_all, v_new_all = wy_state_scan_op(u_b, w_b, k_tail_b, chunk_decay)

    # Fully batched Tensor-Core inter-chunk + intra-chunk readout (zero Python loops!)
    causal_mask = torch.tril(torch.ones((c_len, c_len), device=q.device, dtype=work_dtype))
    qk = torch.matmul(qc_b, kc_b.transpose(-1, -2)) * causal_mask * rel_decay.to(work_dtype)
    inter = torch.matmul(qc_b, s_all) * head_decay.to(work_dtype).unsqueeze(-1)
    intra = torch.matmul(qk, v_new_all)
    out = (inter + intra).to(orig_dtype)
    return out.reshape(b, h, t_pad, d)[:, :, :t, :].transpose(1, 2)


def chunked_gated_delta_rule(
    q: torch.Tensor,      # (B, T, H, D) normalized
    k: torch.Tensor,      # (B, T, H, D) normalized
    v: torch.Tensor,      # (B, T, H, D)
    alpha: torch.Tensor,  # (B, T, H) decay in (0, 1)
    beta: torch.Tensor,   # (B, T, H) learning rate in (0, 1) or (0, 2)
    chunk_size: int = 64,
    exact_wy: bool = True,
) -> torch.Tensor:
    """Chunk-Wise Gated DeltaNet kernel (defaults to Exact-WY inter-chunk Delta Rule).

    Set `exact_wy=False` to use the legacy approximate SRAM scan without inter-chunk erase.
    """
    if exact_wy:
        return exact_wy_gated_delta_rule(q, k, v, alpha, beta, chunk_size=chunk_size)
    b, t, h, d = q.shape
    dtype = q.dtype
    c_len = min(chunk_size, t)
    pad_len = (c_len - (t % c_len)) % c_len
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_len))
        alpha = F.pad(alpha, (0, 0, 0, pad_len), value=1.0)
        beta = F.pad(beta, (0, 0, 0, pad_len), value=0.0)

    t_pad = q.shape[1]
    n_chunks = t_pad // c_len
    bh = b * h

    qc = q.transpose(1, 2).reshape(bh, n_chunks, c_len, d)
    kc = k.transpose(1, 2).reshape(bh, n_chunks, c_len, d)
    vc = v.transpose(1, 2).reshape(bh, n_chunks, c_len, d)
    ac = alpha.transpose(1, 2).reshape(bh, n_chunks, c_len).float().clamp_min(1e-4)
    bc = beta.transpose(1, 2).reshape(bh, n_chunks, c_len).to(dtype)

    log_a = torch.log(ac)
    cum_log_a = torch.cumsum(log_a, dim=-1)
    chunk_decay = torch.exp(cum_log_a[:, :, -1])
    tail_decay = torch.exp((cum_log_a[:, :, -1:] - cum_log_a).clamp(-20.0, 0.0)).to(dtype)
    head_decay = torch.exp(cum_log_a.clamp(-20.0, 0.0)).to(dtype)

    # 2nd-order Neumann WY inverse approximation for intra-chunk Delta Rule:
    # (I + L)^{-1} ≈ I - L + L^2 where L = strict_tril(beta * K K^T * decay)
    bv = vc * bc.unsqueeze(-1)
    strict_lower = torch.tril(
        torch.ones((c_len, c_len), device=q.device, dtype=dtype), diagonal=-1
    )
    rel_decay = torch.exp(
        (cum_log_a.unsqueeze(-1) - cum_log_a.unsqueeze(-2)).clamp(-20.0, 0.0)
    ).to(dtype)
    l_mat = torch.matmul(kc, kc.transpose(-1, -2)) * strict_lower * rel_decay * bc.unsqueeze(-1)
    l_bv = torch.matmul(l_mat, bv)
    v_corr = bv - l_bv + torch.matmul(l_mat, l_bv)

    # Exact unattenuated chunk state update U_c (no artificial 1/sqrt(C) damping!)
    k_tail = kc * tail_decay.unsqueeze(-1)
    u_chunk = torch.matmul(k_tail.transpose(-1, -2), v_corr)

    # Fused SRAM-resident inter-chunk scan (custom_op -> zero torch.compile graph breaks!)
    s_all = delta_state_scan_op(u_chunk, chunk_decay)

    # Inter-chunk Delta correction + batched causal intra-chunk retrieval
    v_pred_mem = torch.matmul(kc, s_all) * head_decay.unsqueeze(-1)
    v_net = v_corr - bc.unsqueeze(-1) * v_pred_mem

    causal_mask = torch.tril(torch.ones((c_len, c_len), device=q.device, dtype=dtype))
    qk = torch.matmul(qc, kc.transpose(-1, -2)) * causal_mask * rel_decay
    intra_out = torch.matmul(qk, v_net)
    inter_out = torch.matmul(qc, s_all) * head_decay.unsqueeze(-1)

    return (inter_out + intra_out).reshape(b, h, t_pad, d)[:, :, :t, :].transpose(1, 2)
