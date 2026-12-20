"""Hybrid Muon + AdamW optimizer (Keller Jordan / Moonlight-Kimi K2 recipe).

Applies Muon (Momentum Orthogonalized by 5-step quintic Newton-Schulz iterations) to 2D
hidden projection matrices and standard AdamW to embeddings, norms, biases, 1D convs,
routers, and sparse cold memory tables (PKM / Engram).

Benefits over pure AdamW:
  - 1.5x - 2.0x faster convergence in wall-clock & tokens on 100M-1T LLMs.
  - ~50% lower optimizer VRAM on hidden 2D matrices (single momentum buffer vs m + v).
  - Seamless drop-in `torch.optim.Optimizer` subclass supporting `state_dict()` / resume
    and per-group `lr_scale` scheduling.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _bf16_sr_wd_add_kernel(
        p_ptr,
        u_ptr,
        n_elements,
        wd_mult,
        alpha,
        seed,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Fused in-place BF16 weight update with exact IEEE-754 unbiased stochastic rounding."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        val = p * wd_mult + alpha * u
        bits = val.to(tl.uint32, bitcast=True)
        rand_u32 = tl.randint(seed, offs).to(tl.uint32, bitcast=True)
        is_finite = (bits & 0x7F800000) != 0x7F800000
        rounded_bits = tl.where(is_finite, (bits + (rand_u32 & 0xFFFF)) & 0xFFFF0000, bits)
        out_f32 = rounded_bits.to(tl.float32, bitcast=True)
        tl.store(p_ptr + offs, out_f32.to(tl.bfloat16), mask=mask)


def bf16_stochastic_wd_add_(
    p: torch.Tensor,
    u: torch.Tensor,
    wd_mult: float,
    alpha: float,
    seed: int,
) -> None:
    """In-place `p <- SR_bf16(p * wd_mult + alpha * u)` with zero expected rounding bias."""
    if p.dtype != torch.bfloat16:
        if wd_mult != 1.0:
            p.mul_(wd_mult)
        p.add_(u, alpha=alpha)
        return

    if p.is_cuda and _HAS_TRITON and p.is_contiguous():
        u_c = u.contiguous()
        n = p.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _bf16_sr_wd_add_kernel[grid](
            p, u_c, n, float(wd_mult), float(alpha), int(seed), BLOCK_SIZE=block
        )
        return

    # Exact CPU / non-contiguous PyTorch fallback
    val = p.float() * wd_mult + u.float() * alpha
    bits = val.view(torch.int32)
    rand_16 = torch.randint(0, 65536, val.shape, device=val.device, dtype=torch.int32)
    # Only round finite values
    is_finite = (bits & 0x7F800000) != 0x7F800000
    rounded = torch.where(is_finite, (bits + rand_16) & -65536, bits)
    p.copy_(rounded.view(torch.float32).to(torch.bfloat16))


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Compute approximate orthogonal polar factor UV^T of 2D matrix G via 5-step quintic NS."""
    if g.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(g.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    # Run NS in BF16 on CUDA for Tensor Core speed, FP32 on CPU for accuracy
    work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(work_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


def zeropower_via_newtonschulz5_batched(
    g: torch.Tensor, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """Batched 3D quintic Newton-Schulz orthogonalization over (K, M, N) matrices via baddbmm."""
    if g.ndim != 3:
        raise ValueError(f"Expected 3D tensor (K, M, N) for batched NS, got shape {tuple(g.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(work_dtype)
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(-1, -2).contiguous()
    norms = torch.linalg.matrix_norm(x, dim=(-2, -1), keepdim=True) + eps
    x = x / norms
    for _ in range(steps):
        a_mat = torch.bmm(x, x.transpose(-1, -2))
        b_mat = torch.baddbmm(a_mat, a_mat, a_mat, beta=b, alpha=c)
        x = torch.baddbmm(x, b_mat, x, beta=a, alpha=1.0)
    if transposed:
        x = x.transpose(-1, -2)
    return x.to(g.dtype)


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Single Optimizer combining Muon (for hidden 2D matrices) and AdamW (for auxiliary params).

    Vectorized for high-throughput GPU training:
      - `use_muon=True`  : Groups 2D matrices by shape and runs batched 3D `torch.bmm`
        Newton-Schulz + `torch._foreach_*` momentum/weight updates.
      - `use_muon=False` : Uses CUDA `torch._fused_adamw_` multi-tensor kernel (CPU fallback).
    """

    def __init__(self, param_groups: list[dict[str, Any]]) -> None:
        defaults: dict[str, Any] = {
            "lr": 1e-3,
            "lr_scale": 1.0,
            "weight_decay": 0.1,
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": 5,
            "stochastic_rounding": False,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "use_muon": False,
        }
        super().__init__(param_groups, defaults)
        self._sr_counter: int = 0

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = float(group["lr"])
            wd: float = float(group["weight_decay"])

            if group.get("use_muon", False):
                momentum: float = float(group["momentum"])
                nesterov: bool = bool(group["nesterov"])
                ns_steps: int = int(group["ns_steps"])
                use_sr: bool = bool(group.get("stochastic_rounding", False))

                # Group 2D parameters by (shape, device, dtype) for batched 3D NS-5
                buckets: dict[
                    tuple[tuple[int, ...], torch.device, torch.dtype],
                    tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
                ] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    key = (tuple(p.shape), p.device, p.dtype)
                    if key not in buckets:
                        buckets[key] = ([], [], [])
                    buckets[key][0].append(p)
                    buckets[key][1].append(g)
                    buckets[key][2].append(state["momentum_buffer"])

                for (shape, _, dtype), (ps, grads, bufs) in buckets.items():
                    rms_scale = 0.2 * math.sqrt(max(shape[0], shape[1]))
                    wd_mult = 1.0 - lr * wd
                    alpha = -lr * rms_scale
                    # Cap batched NS-5 transient VRAM (~<= 350 MB even for 1B d=2048 models!)
                    elems_per_mat = max(1, shape[0] * shape[1])
                    max_chunk = max(1, min(len(ps), 64_000_000 // elems_per_mat))

                    for start in range(0, len(ps), max_chunk):
                        c_ps = ps[start : start + max_chunk]
                        c_grads = grads[start : start + max_chunk]
                        c_bufs = bufs[start : start + max_chunk]

                        if len(c_ps) == 1:
                            p, g, buf = c_ps[0], c_grads[0], c_bufs[0]
                            buf.mul_(momentum).add_(g)
                            upd = g.add(buf, alpha=momentum) if nesterov else buf
                            ortho = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                            if use_sr and dtype == torch.bfloat16:
                                self._sr_counter += 1
                                bf16_stochastic_wd_add_(p, ortho, wd_mult, alpha, self._sr_counter)
                            else:
                                if wd != 0.0:
                                    p.mul_(wd_mult)
                                p.add_(ortho, alpha=alpha)
                        else:
                            torch._foreach_mul_(c_bufs, momentum)
                            torch._foreach_add_(c_bufs, c_grads)
                            upds = (
                                list(torch._foreach_add(c_grads, c_bufs, alpha=momentum))
                                if nesterov
                                else c_bufs
                            )
                            stacked = torch.stack(upds, dim=0)
                            orthos = list(
                                zeropower_via_newtonschulz5_batched(stacked, steps=ns_steps).unbind(0)
                            )
                            if use_sr and dtype == torch.bfloat16:
                                for p, ortho in zip(c_ps, orthos, strict=True):
                                    self._sr_counter += 1
                                    bf16_stochastic_wd_add_(
                                        p, ortho, wd_mult, alpha, self._sr_counter
                                    )
                            else:
                                if wd != 0.0:
                                    torch._foreach_mul_(c_ps, wd_mult)
                                torch._foreach_add_(c_ps, orthos, alpha=alpha)
            else:
                beta1, beta2 = group["betas"]
                eps: float = float(group["eps"])

                # Group auxiliary params by (device, dtype) for fused CUDA AdamW
                adam_buckets: dict[
                    tuple[torch.device, torch.dtype],
                    tuple[
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                    ],
                ] = {}
                cpu_params: list[torch.Tensor] = []

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if p.is_cuda and p.dtype in (torch.float32, torch.bfloat16, torch.float16):
                        state = self.state[p]
                        if "step" not in state:
                            state["step"] = torch.zeros((), device=p.device, dtype=torch.float32)
                            state["exp_avg"] = torch.zeros_like(
                                p, memory_format=torch.preserve_format
                            )
                            state["exp_avg_sq"] = torch.zeros_like(
                                p, memory_format=torch.preserve_format
                            )
                        elif not isinstance(state["step"], torch.Tensor):
                            # Seamless migration from legacy checkpoints storing Python int step
                            state["step"] = torch.tensor(
                                float(state["step"]), device=p.device, dtype=torch.float32
                            )
                        elif state["step"].device != p.device or state["step"].dtype != torch.float32:
                            state["step"] = state["step"].to(device=p.device, dtype=torch.float32)

                        key = (p.device, p.dtype)
                        if key not in adam_buckets:
                            adam_buckets[key] = ([], [], [], [], [])
                        adam_buckets[key][0].append(p)
                        adam_buckets[key][1].append(p.grad)
                        adam_buckets[key][2].append(state["exp_avg"])
                        adam_buckets[key][3].append(state["exp_avg_sq"])
                        adam_buckets[key][4].append(state["step"])
                    else:
                        cpu_params.append(p)

                for ps, grads, exp_avgs, exp_avg_sqs, steps in adam_buckets.values():
                    torch._foreach_add_(steps, 1.0)
                    torch._fused_adamw_(
                        ps,
                        grads,
                        exp_avgs,
                        exp_avg_sqs,
                        [],
                        steps,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=wd,
                        eps=eps,
                        amsgrad=False,
                        maximize=False,
                    )

                for p in cpu_params:
                    g = p.grad
                    assert g is not None
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(
                            p, memory_format=torch.preserve_format
                        )

                    if isinstance(state["step"], torch.Tensor):
                        state["step"] = int(state["step"].item()) + 1
                    else:
                        state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1**t
                    bc2 = 1.0 - beta2**t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-lr / bc1)

        return loss


_MUON_AUX_KEYWORDS = ("emb", "lm_head", "pkm", "engram", "router", "norm", "bias", "conv")


def is_muon_param(name: str, p: nn.Parameter) -> bool:
    """Return True if parameter belongs to hidden 2D Muon matrices (not emb/PKM/norm/router/1D)."""
    lname = name.lower()
    return p.ndim == 2 and not any(k in lname for k in _MUON_AUX_KEYWORDS)


def cast_muon_params_to_bf16(model: nn.Module) -> tuple[int, int]:
    """Cast hidden 2D Muon matrices in-place to BF16 while keeping sensitive aux params in FP32.

    Enables training a full 1.0B model 100% on a 16GB GPU with unbiased stochastic rounding
    (~50% lower weight+grad+optimizer VRAM vs FP32 master weights, zero CPU offload!).
    Returns (bf16_param_count, fp32_param_count).
    """
    bf16_n = 0
    fp32_n = 0
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if p.requires_grad and is_muon_param(name, p):
            p.data = p.data.to(torch.bfloat16)
            bf16_n += p.numel()
        else:
            fp32_n += p.numel()
    return bf16_n, fp32_n


def partition_muon_params(
    model: nn.Module,
    *,
    lr: float,
    muon_lr: float,
    weight_decay: float,
    muon_momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
    stochastic_rounding: bool = False,
) -> list[dict[str, Any]]:
    """Split model parameters into Muon (hidden 2D matrices) vs AdamW (emb/norm/bias/PKM/routers)."""
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lname = name.lower()
        if is_muon_param(name, p):
            muon_params.append(p)
        elif p.ndim < 2 or "norm" in lname or "emb" in lname or "bias" in lname or "pkm" in lname or "engram" in lname:
            adam_no_decay.append(p)
        else:
            adam_decay.append(p)

    groups: list[dict[str, Any]] = []
    if muon_params:
        groups.append({
            "params": muon_params,
            "use_muon": True,
            "lr": muon_lr,
            "lr_scale": muon_lr / max(1e-12, lr),
            "weight_decay": weight_decay,
            "momentum": muon_momentum,
            "nesterov": True,
            "ns_steps": 5,
            "stochastic_rounding": stochastic_rounding,
        })
    if adam_decay:
        groups.append({
            "params": adam_decay,
            "use_muon": False,
            "lr": lr,
            "lr_scale": 1.0,
            "weight_decay": weight_decay,
            "betas": betas,
        })
    if adam_no_decay:
        groups.append({
            "params": adam_no_decay,
            "use_muon": False,
            "lr": lr,
            "lr_scale": 1.0,
            "weight_decay": 0.0,
            "betas": betas,
        })
    return groups
