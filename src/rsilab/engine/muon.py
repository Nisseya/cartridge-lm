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


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Single Optimizer combining Muon (for hidden 2D matrices) and AdamW (for auxiliary params).

    Each param group must specify `use_muon: bool`:
      - `use_muon=True`  : Muon update (Nesterov momentum + NS-5 orthogonalization + RMS match)
      - `use_muon=False` : Standard decoupled AdamW update
    """

    def __init__(self, param_groups: list[dict[str, Any]]) -> None:
        defaults: dict[str, Any] = {
            "lr": 1e-3,
            "lr_scale": 1.0,
            "weight_decay": 0.1,
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": 5,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "use_muon": False,
        }
        super().__init__(param_groups, defaults)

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

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    upd = g.add(buf, alpha=momentum) if nesterov else buf

                    # Orthogonalize 2D matrix via 5-step Newton-Schulz
                    ortho = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                    # Moonlight / Kimi K2 RMS scaling: matches AdamW update RMS (~0.2)
                    rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group["betas"]
                eps: float = float(group["eps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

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


def partition_muon_params(
    model: nn.Module,
    *,
    lr: float,
    muon_lr: float,
    weight_decay: float,
    muon_momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
) -> list[dict[str, Any]]:
    """Split model parameters into Muon (hidden 2D matrices) vs AdamW (emb/norm/bias/PKM/routers)."""
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []
    seen: set[int] = set()

    # Substrings excluded from Muon (embeddings, output head, sparse cold tables, routers, 1D params)
    aux_keywords = ("emb", "lm_head", "pkm", "engram", "router", "norm", "bias", "conv")

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lname = name.lower()
        is_aux = p.ndim != 2 or any(k in lname for k in aux_keywords)
        if not is_aux:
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
