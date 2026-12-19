#!/usr/bin/env python3
"""Deep ~12-14 min architectural exploration on RTX 5080:
Decoupled "Dedicated DeltaNet RAM + Recurrent Cross-MoD CPU" at T=512 -> 1024/2048/4096 OOD!

Tests 5 architectures at d=256, n_head=8 (~5.0M - 6.3M params):
  1. baseline_8L       : 8x Full Attention + RoPE(theta=10k)
  2. qwen4_hybrid_8L   : 6x Dedicated DeltaNet + 2x Full Attention RoPE(theta=10k) (3:1)
  3. ram_cpu_cross_mod : NEW OPTION 1 — 4x Dedicated DeltaNet RAM (O(T), NEVER looped!)
                         + 1x Recurrent Cross-MoD Reasoning CPU (3 loops [1.0, 0.5, 0.25],
                           top-k Q+FFN attending to FULL sequence K/V!) + 1x Attn Coda
  4. ram_cpu_nope      : BONUS 1 — Same Decoupled RAM-CPU, but ZERO RoPE (NoPE) in Attention!
                         Tests whether eliminating RoPE yields flat 8x length extrapolation (T=4096)!
  5. ram_cpu_ttc       : BONUS 2 — Same Dedicated DeltaNet RAM + Universal Test-Time Compute
                         Cross-MoD CPU (trained with random K in {2,3,4} loops, evaluated at K=3, 6, 8!)

On 2 long-context 100%-verifiable benchmarks:
  - Benchmark 1: Hard MQAR (48 KV pairs, train T=512 -> zero-shot OOD T=1024, 2048, 4096!)
  - Benchmark 2: Rich Mini-Python v2 (6 vars, arithmetic, if/else, tuple swap, for-loops;
                 verified 100% by Python exec(); train 24 lines T=512 -> OOD 48 lines T=1024
                 & 96 lines T=2048!)
  + Live Cross-MoD Router inspection on Python tokens (which syntax triggers 3 loops?).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from rsilab.data.synthetic import IGNORE_INDEX, MQARDataset
from rsilab.models.layers import RMSNorm, RotaryEmbedding, SwiGLU, apply_rotary_emb
from rsilab.models.micro_qwen4 import Qwen4HybridBlock
from rsilab.utils import configure_torch_backends, console, resolve_device

OUT_PATH = Path("runs/exploration_ram_cpu.json")


# ---------------------------------------------------------------------------
# 1. Rich Mini-Python v2 Dataset (24 lines T=512 -> 48 lines T=1024 -> 96 lines T=2048)
# ---------------------------------------------------------------------------
class MiniPythonV2Dataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Verifiable Mini-Python v2 with 6 variables, if/else, tuple swaps, and for-loops.

    Verified 100% against real Python `exec()`!
    """

    VARS = ["a", "b", "c", "d", "e", "f"]
    VOCAB = [
        "<pad>", *VARS,
        "=", "+", "-", "*", ">", "<", ",",
        "if", "else", "for", "_", "in", "range",
        ":", ";", "#", "print", "(", ")", "->",
        *[str(i) for i in range(16)],
    ]
    TOK2ID = {tok: i for i, tok in enumerate(VOCAB)}
    ID2TOK = {i: tok for i, tok in enumerate(VOCAB)}

    def __init__(
        self,
        num_samples: int = 80_000,
        seq_len: int = 512,
        n_lines: int = 24,
        eval_final_only: bool = False,
        seed: int = 1337,
    ) -> None:
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.n_lines = n_lines
        self.eval_final_only = eval_final_only
        self.seed = seed
        self.vocab_size = len(self.VOCAB)

    def __len__(self) -> int:
        return self.num_samples

    def _generate(self, rng: np.random.Generator) -> tuple[list[str], list[tuple[int, str]], str, int]:
        env = {v: int(rng.integers(0, 16)) for v in self.VARS}
        toks: list[str] = []
        targets: list[tuple[int, str]] = []
        py_lines: list[str] = []

        for v in self.VARS:
            toks.extend([v, "=", str(env[v]), ";"])
            py_lines.append(f"{v} = {env[v]}")

        for _ in range(self.n_lines):
            kind = int(rng.integers(0, 5))
            dst = self.VARS[int(rng.integers(0, 6))]
            if kind == 0:
                # dst = src op const
                src = self.VARS[int(rng.integers(0, 6))]
                op = ["+", "-", "*"][int(rng.integers(0, 3))]
                c = int(rng.integers(1, 8))
                toks.extend([dst, "=", src, op, str(c), "#"])
                if op == "+":
                    env[dst] = (env[src] + c) % 16
                elif op == "-":
                    env[dst] = (env[src] - c) % 16
                else:
                    env[dst] = (env[src] * c) % 16
                py_lines.append(f"{dst} = ({src} {op} {c}) % 16")
                if not self.eval_final_only:
                    targets.append((len(toks) - 1, str(env[dst])))
                toks.extend([str(env[dst]), ";"])
            elif kind == 1:
                # dst = s1 op s2
                s1 = self.VARS[int(rng.integers(0, 6))]
                s2 = self.VARS[int(rng.integers(0, 6))]
                op = ["+", "-"][int(rng.integers(0, 2))]
                toks.extend([dst, "=", s1, op, s2, "#"])
                env[dst] = (env[s1] + env[s2]) % 16 if op == "+" else (env[s1] - env[s2]) % 16
                py_lines.append(f"{dst} = ({s1} {op} {s2}) % 16")
                if not self.eval_final_only:
                    targets.append((len(toks) - 1, str(env[dst])))
                toks.extend([str(env[dst]), ";"])
            elif kind == 2:
                # if u > v : dst = dst + c1 else : dst = dst + c2
                u = self.VARS[int(rng.integers(0, 6))]
                v = self.VARS[int(rng.integers(0, 6))]
                cmp_op = ">" if int(rng.integers(0, 2)) == 0 else "<"
                c1 = int(rng.integers(1, 8))
                c2 = int(rng.integers(1, 8))
                toks.extend([
                    "if", u, cmp_op, v, ":", dst, "=", dst, "+", str(c1),
                    "else", ":", dst, "=", dst, "+", str(c2), "#",
                ])
                cond = (env[u] > env[v]) if cmp_op == ">" else (env[u] < env[v])
                env[dst] = (env[dst] + (c1 if cond else c2)) % 16
                py_lines.append(f"{dst} = ({dst} + ({c1} if {u} {cmp_op} {v} else {c2})) % 16")
                if not self.eval_final_only:
                    targets.append((len(toks) - 1, str(env[dst])))
                toks.extend([str(env[dst]), ";"])
            elif kind == 3:
                # Tuple swap: u , v = v , u # new_u new_v ;
                u_i, v_i = rng.choice(6, size=2, replace=False)
                u, v = self.VARS[int(u_i)], self.VARS[int(v_i)]
                toks.extend([u, ",", v, "=", v, ",", u, "#"])
                env[u], env[v] = env[v], env[u]
                py_lines.append(f"{u}, {v} = {v}, {u}")
                if not self.eval_final_only:
                    targets.append((len(toks) - 1, str(env[u])))
                toks.append(str(env[u]))
                if not self.eval_final_only:
                    targets.append((len(toks) - 1, str(env[v])))
                toks.extend([str(env[v]), ";"])
            else:
                # Bounded for-loop: for _ in range ( k ) : dst = dst + src # new_dst ;
                src = self.VARS[int(rng.integers(0, 6))]
                k = int(rng.integers(2, 5))  # 2, 3, or 4 iterations
                toks.extend(["for", "_", "in", "range", "(", str(k), ")", ":", dst, "=", dst, "+", src, "#"])
                for _step in range(k):
                    env[dst] = (env[dst] + env[src]) % 16
                py_lines.append(f"for _ in range({k}):\n    {dst} = ({dst} + {src}) % 16")
                if not self.eval_final_only:
                    targets.append((len(toks) - 1, str(env[dst])))
                toks.extend([str(env[dst]), ";"])

        target_var = self.VARS[int(rng.integers(0, 6))]
        toks.extend(["print", "(", target_var, ")", "->"])
        targets.append((len(toks) - 1, str(env[target_var])))
        toks.append(str(env[target_var]))
        py_lines.append(f"_result = {target_var}")
        return toks, targets, "\n".join(py_lines), env[target_var]

    def verify_with_python_exec(self, n_checks: int = 100) -> None:
        for i in range(n_checks):
            rng = np.random.default_rng(self.seed + i * 10007)
            _, _, code, ans = self._generate(rng)
            ns: dict[str, Any] = {}
            exec(code, {}, ns)
            assert ns["_result"] == ans, f"Mismatch {ns['_result']} != {ans}\n{code}"

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 10007)
        toks, target_list, _, _ = self._generate(rng)
        ids = [self.TOK2ID[t] for t in toks]
        seq = np.zeros(self.seq_len + 1, dtype=np.int64)
        targets = np.full(self.seq_len, IGNORE_INDEX, dtype=np.int64)
        n = min(len(ids), self.seq_len + 1)
        seq[:n] = ids[:n]
        for pos, val_str in target_list:
            if pos < self.seq_len:
                targets[pos] = self.TOK2ID[val_str]
        return torch.from_numpy(seq[:-1]), torch.from_numpy(targets)


# ---------------------------------------------------------------------------
# 2. Cross-MoD Reasoning Block (with optional NoPE + AdaLN loop conditioning!)
# ---------------------------------------------------------------------------
class CrossMoDReasoningBlock(nn.Module):
    """Asymmetric Cross-MoD Attention + SwiGLU block.

    - Supports BOTH full-sequence pass (q_positions=None) and routed top-k pass (q_positions!=None).
    - When routed, ONLY selected hard tokens compute Q and SwiGLU FFN, while K and V come from
      the FULL sequence `h_kv` with strict causal masking (zero context blindness!).
    - Supports optional `use_rope=False` (NoPE) for infinite context extrapolation!
    - Supports optional `adaln` (6 * d_model) per-loop conditioning.
    """

    def __init__(self, d_model: int, n_head: int, d_ff: int, use_rope: bool = True) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.use_rope = use_rope

        self.norm1 = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=0.0)

    def forward(
        self,
        h_q: torch.Tensor,
        h_kv: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_kv: torch.Tensor,
        sin_kv: torch.Tensor,
        q_positions: torch.Tensor | None = None,
        adaln: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, tq, c = h_q.shape
        tk = h_kv.shape[1]

        if adaln is not None:
            s1, b1, g1, s2, b2, g2 = adaln.unbind(dim=0)
            q_in = self.norm1(h_q) * (1.0 + s1) + b1
            gate1 = 1.0 + g1
        else:
            q_in = self.norm1(h_q)
            gate1 = None

        kv_in = self.norm_kv(h_kv)
        q = self.q_norm(self.q_proj(q_in).view(b, tq, self.n_head, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(kv_in).view(b, tk, self.n_head, self.head_dim)).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, tk, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q, _ = apply_rotary_emb(q, q, cos_q, sin_q)
            _, k = apply_rotary_emb(k, k, cos_kv, sin_kv)

        if q_positions is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            kv_pos = torch.arange(tk, device=h_q.device).view(1, 1, 1, tk)
            q_pos = q_positions.view(b, 1, tq, 1)
            mask = kv_pos <= q_pos
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        out = self.o_proj(out.transpose(1, 2).contiguous().view(b, tq, c))
        h_q = h_q + (gate1 * out if gate1 is not None else out)

        if adaln is not None:
            ff_in = self.norm2(h_q) * (1.0 + s2) + b2
            h_q = h_q + (1.0 + g2) * self.ffn(ff_in)
        else:
            h_q = h_q + self.ffn(self.norm2(h_q))
        return h_q


# ---------------------------------------------------------------------------
# 3. The 5 Architectures at Matched Scale (d=256, n_head=8, d_ff=688)
# ---------------------------------------------------------------------------
@dataclass
class ArchSpec:
    vocab_size: int
    d_model: int = 256
    n_head: int = 8
    d_ff: int = 688
    max_seq_len: int = 4096


class RamCpuModel(nn.Module):
    """Supports all 5 architectures for clean apples-to-apples exploration."""

    def __init__(self, arch: str, spec: ArchSpec) -> None:
        super().__init__()
        self.arch = arch
        self.spec = spec
        self.tok_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.rope = RotaryEmbedding(spec.d_model // spec.n_head, spec.max_seq_len, theta=10000.0)
        self.final_norm = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)

        if arch == "baseline_8L":
            self.blocks = nn.ModuleList([
                Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=True, qk_norm=True)
                for _ in range(8)
            ])
        elif arch == "qwen4_hybrid_8L":
            # Exact Micro-Qwen4 3:1 ratio: 6 DeltaNet + 2 Full Attention (layers 3 & 7)
            self.blocks = nn.ModuleList([
                Qwen4HybridBlock(
                    spec.d_model, spec.n_head, spec.n_head, spec.d_ff,
                    use_attention=((i + 1) % 4 == 0), qk_norm=True,
                )
                for i in range(8)
            ])
        elif arch in ("ram_cpu_cross_mod", "ram_cpu_nope"):
            use_rope = arch == "ram_cpu_cross_mod"
            # Stage 1: 4x Dedicated (NON-looped!) O(T) DeltaNet RAM layers
            self.ram_blocks = nn.ModuleList([
                Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True)
                for _ in range(4)
            ])
            # Stage 2: 1x Recurrent Cross-MoD Reasoning CPU (looped 3x: [1.0, 0.5, 0.25])
            self.cpu_block = CrossMoDReasoningBlock(spec.d_model, spec.n_head, spec.d_ff, use_rope=use_rope)
            self.routers = nn.ModuleList([nn.Linear(spec.d_model, 1) for _ in range(2)])
            self.step_emb = nn.Embedding(3, spec.d_model)
            nn.init.zeros_(self.step_emb.weight)
            self.loop_mod = nn.Parameter(torch.zeros(3, 6, spec.d_model))
            self.ram_gate = nn.Parameter(torch.full((3,), 0.15))
            # Stage 3: 1x Final Readout Coda (Full Attention, RoPE or NoPE)
            self.coda = CrossMoDReasoningBlock(spec.d_model, spec.n_head, spec.d_ff, use_rope=use_rope)
        elif arch == "ram_cpu_ttc":
            # Stage 1: 4x Dedicated O(T) DeltaNet RAM layers
            self.ram_blocks = nn.ModuleList([
                Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True)
                for _ in range(4)
            ])
            # Stage 2: Universal Test-Time Compute Cross-MoD CPU (NoPE + arbitrary K loops!)
            self.cpu_block = CrossMoDReasoningBlock(spec.d_model, spec.n_head, spec.d_ff, use_rope=False)
            self.router_shared = nn.Linear(spec.d_model, 1)
            self.ram_gate = nn.Parameter(torch.tensor(0.20))
            self.loop_norm = RMSNorm(spec.d_model)
            # Stage 3: Final Readout Coda (NoPE)
            self.coda = CrossMoDReasoningBlock(spec.d_model, spec.n_head, spec.d_ff, use_rope=False)
        else:
            raise ValueError(arch)

        self.lm_head.weight = self.tok_emb.weight

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int | None = None,
        return_routing: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        _, t = x.shape
        x_in = self.tok_emb(x)
        cos, sin = self.rope(t, x_in.dtype)
        routed_indices: list[torch.Tensor] = []

        if self.arch in ("baseline_8L", "qwen4_hybrid_8L"):
            h = x_in
            for blk in self.blocks:
                h = blk(h, cos, sin)
        elif self.arch in ("ram_cpu_cross_mod", "ram_cpu_nope"):
            # Stage 1: Dedicated O(T) State-RAM
            h = x_in
            for blk in self.ram_blocks:
                h = blk(h, cos, sin)
            h_ram = h

            # Stage 2: Recurrent Cross-MoD CPU (3 loops: 100% -> 50% -> 25%)
            caps = [1.0, 0.5, 0.25]
            for k, cap in enumerate(caps):
                mod = self.loop_mod[k].to(h.dtype)
                if k == 0:
                    h = self.cpu_block(h, h, cos, sin, cos, sin, q_positions=None, adaln=mod)
                else:
                    t_cap = max(1, int(round(t * cap)))
                    r = self.routers[k - 1](h).squeeze(-1)
                    _, idx = torch.topk(r, k=t_cap, dim=1, sorted=False)
                    idx, _ = torch.sort(idx, dim=1)
                    if return_routing:
                        routed_indices.append(idx.detach().cpu())
                    w = torch.sigmoid(torch.gather(r, 1, idx)).unsqueeze(-1).to(h.dtype)
                    idx_e = idx.unsqueeze(-1).expand(-1, -1, self.spec.d_model)
                    h_sub = torch.gather(h, 1, idx_e)
                    ram_sub = torch.gather(h_ram, 1, idx_e)
                    cos_s = cos[0, 0][idx].unsqueeze(1)
                    sin_s = sin[0, 0][idx].unsqueeze(1)
                    hw = h_sub + self.ram_gate[k].to(h.dtype) * ram_sub + self.step_emb.weight[k].to(h.dtype)
                    # Cross-attend to FULL sequence h (zero context blindness!)
                    hw = self.cpu_block(hw, h, cos_s, sin_s, cos, sin, q_positions=idx, adaln=mod)
                    h = h.scatter_add(1, idx_e, w * (hw - h_sub))

            # Stage 3: Coda
            h = self.coda(h, h, cos, sin, cos, sin, q_positions=None)
        elif self.arch == "ram_cpu_ttc":
            k_loops = num_loops if num_loops is not None else 3
            h = x_in
            for blk in self.ram_blocks:
                h = blk(h, cos, sin)
            h_ram = h

            for k in range(k_loops):
                if k == 0:
                    h = self.cpu_block(h, h, cos, sin, cos, sin, q_positions=None)
                else:
                    cap = 0.5 if k == 1 else 0.25
                    t_cap = max(1, int(round(t * cap)))
                    r = self.router_shared(h).squeeze(-1)
                    _, idx = torch.topk(r, k=t_cap, dim=1, sorted=False)
                    idx, _ = torch.sort(idx, dim=1)
                    w = torch.sigmoid(torch.gather(r, 1, idx)).unsqueeze(-1).to(h.dtype)
                    idx_e = idx.unsqueeze(-1).expand(-1, -1, self.spec.d_model)
                    h_sub = torch.gather(h, 1, idx_e)
                    ram_sub = torch.gather(h_ram, 1, idx_e)
                    cos_s = cos[0, 0][idx].unsqueeze(1)
                    sin_s = sin[0, 0][idx].unsqueeze(1)
                    hw = self.loop_norm(h_sub) + self.ram_gate.to(h.dtype) * ram_sub
                    hw = self.cpu_block(hw, h, cos_s, sin_s, cos, sin, q_positions=idx)
                    h = h.scatter_add(1, idx_e, w * (hw - h_sub))

            h = self.coda(h, h, cos, sin, cos, sin, q_positions=None)

        logits = self.lm_head(self.final_norm(h))
        if return_routing:
            return logits, routed_indices
        return logits


# ---------------------------------------------------------------------------
# 4. Training, Exact Evaluation & Python Cross-MoD Router Inspector
# ---------------------------------------------------------------------------
def train_arch(
    arch: str,
    spec: ArchSpec,
    train_ds: Dataset,
    device: torch.device,
    steps: int,
    batch_size: int = 32,
    lr: float = 1.2e-3,
    random_ttc_loops: tuple[int, int] | None = None,
) -> tuple[RamCpuModel, float]:
    torch.manual_seed(42)
    model = RamCpuModel(arch, spec).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    it = iter(loader)

    t0 = time.perf_counter()
    model.train()
    warmup = min(60, steps // 10)
    for step in range(steps):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        if step < warmup:
            cur_lr = lr * (step + 1) / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        k_loops = None
        if arch == "ram_cpu_ttc" and random_ttc_loops is not None:
            k_loops = int(torch.randint(random_ttc_loops[0], random_ttc_loops[1] + 1, (1,)).item())

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x, num_loops=k_loops)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE_INDEX)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if steps >= 200 and (step + 1) % 400 == 0:
            console.print(
                f"  [dim]{arch:18s} step {step + 1:4d}/{steps} | loss {loss.item():.4f} | "
                f"{time.perf_counter() - t0:5.1f}s[/dim]"
            )

    return model, time.perf_counter() - t0


@torch.no_grad()
def eval_acc(
    model: RamCpuModel,
    ds: Dataset,
    device: torch.device,
    batch_size: int = 32,
    num_loops: int | None = None,
) -> float:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x, num_loops=num_loops)
        mask = y != IGNORE_INDEX
        preds = logits.argmax(dim=-1)
        correct += int((preds[mask] == y[mask]).sum().item())
        total += int(mask.sum().item())
    return 100.0 * correct / max(1, total)


@torch.no_grad()
def inspect_python_router(model: RamCpuModel, ds: MiniPythonV2Dataset, device: torch.device, n_seqs: int = 64) -> dict[str, Any]:
    """Check which Python tokens (e.g. '#', '->', 'if', '*', ';') trigger Loop 2 & Loop 3!"""
    model.eval()
    tot: Counter[str] = Counter()
    l2: Counter[str] = Counter()
    l3: Counter[str] = Counter()

    for i in range(n_seqs):
        x, _ = ds[i]
        x_b = x.unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, routed = model(x_b, return_routing=True)
        in_l2 = set(routed[0][0].tolist())
        in_l3 = set(routed[1][0].tolist())
        for pos, tid in enumerate(x.tolist()):
            tok = ds.ID2TOK[tid]
            if tok == "<pad>":
                continue
            tot[tok] += 1
            if pos in in_l2:
                l2[tok] += 1
            if pos in in_l3:
                l3[tok] += 1

    rates = []
    for tok, cnt in tot.items():
        if cnt >= 20:
            rates.append((round(100.0 * l3[tok] / cnt, 1), round(100.0 * l2[tok] / cnt, 1), cnt, tok))
    rates.sort(reverse=True)
    return {
        "top_loop3_python_tokens": [(tok, r3, r2, cnt) for r3, r2, cnt, tok in rates[:10]],
        "bottom_loop3_python_tokens": [(tok, r3, r2, cnt) for r3, r2, cnt, tok in rates[-10:]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast 10-second verification run")
    args = parser.parse_args()

    configure_torch_backends(True)
    dev = resolve_device("auto")
    report: dict[str, Any] = {"mode": "smoke" if args.smoke else "full"}

    # Verify MiniPythonV2Dataset 100/100 against real Python exec()!
    py_chk = MiniPythonV2Dataset(num_samples=128, seq_len=512, n_lines=24, seed=1)
    py_chk.verify_with_python_exec(100)
    console.print("[green]MiniPythonV2Dataset verified 100/100 against real Python exec()![/green]")

    mqar_steps = 15 if args.smoke else 1200
    py_steps = 15 if args.smoke else 2200
    n_eval = 32 if args.smoke else 512
    n_eval_long = 16 if args.smoke else 128

    arches = ["baseline_8L", "qwen4_hybrid_8L", "ram_cpu_cross_mod", "ram_cpu_nope", "ram_cpu_ttc"]

    # =========================================================================
    # BENCHMARK 1: Hard Long-Context MQAR (48 pairs, T=512 -> 1024 -> 2048 -> 4096!)
    # =========================================================================
    console.rule("[bold cyan]1. Hard Long-Context MQAR (48 KV pairs: train T=512 -> OOD 1024 / 2048 / 4096)[/bold cyan]")
    mqar_spec = ArchSpec(vocab_size=512, d_model=256, n_head=8, d_ff=688, max_seq_len=4096)
    mqar_train = MQARDataset(num_samples=60_000, seq_len=512, vocab_size=512, num_kv_pairs=48, seed=101)
    mqar_v512 = MQARDataset(num_samples=n_eval, seq_len=512, vocab_size=512, num_kv_pairs=48, seed=9101)
    mqar_v1024 = MQARDataset(num_samples=n_eval, seq_len=1024, vocab_size=512, num_kv_pairs=48, seed=9102)
    mqar_v2048 = MQARDataset(num_samples=n_eval_long, seq_len=2048, vocab_size=512, num_kv_pairs=48, seed=9103)
    mqar_v4096 = MQARDataset(num_samples=n_eval_long, seq_len=4096, vocab_size=512, num_kv_pairs=48, seed=9104)

    report["mqar_512_to_4096"] = {}
    for arch in arches:
        ttc_rng = (2, 4) if arch == "ram_cpu_ttc" else None
        model, dt = train_arch(arch, mqar_spec, mqar_train, dev.device, steps=mqar_steps, batch_size=32, lr=1.2e-3, random_ttc_loops=ttc_rng)
        a512 = eval_acc(model, mqar_v512, dev.device, batch_size=32)
        a1024 = eval_acc(model, mqar_v1024, dev.device, batch_size=16)
        a2048 = eval_acc(model, mqar_v2048, dev.device, batch_size=8)
        a4096 = eval_acc(model, mqar_v4096, dev.device, batch_size=4)
        report["mqar_512_to_4096"][arch] = {
            "params": model.count_params(),
            "train_s": round(dt, 1),
            "T512_id": round(a512, 2),
            "T1024_2x": round(a1024, 2),
            "T2048_4x": round(a2048, 2),
            "T4096_8x": round(a4096, 2),
        }
        console.print(
            f"[bold]{arch:18s}[/bold] ({model.count_params()/1e6:.2f}M, {dt:5.1f}s) | "
            f"T=512: [green]{a512:6.2f}%[/green] | "
            f"T=1024 (2x): [yellow]{a1024:6.2f}%[/yellow] | "
            f"T=2048 (4x): [cyan]{a2048:6.2f}%[/cyan] | "
            f"T=4096 (8x): [magenta]{a4096:6.2f}%[/magenta]"
        )
        del model
        torch.cuda.empty_cache()

    # =========================================================================
    # BENCHMARK 2: Rich Mini-Python v2 (24 lines T=512 -> 48 lines T=1024 -> 96 lines T=2048)
    # =========================================================================
    console.rule("[bold cyan]2. Rich Mini-Python v2 (24L T=512 -> 48L T=1024 -> 96L T=2048 OOD)[/bold cyan]")
    py_spec = ArchSpec(vocab_size=len(MiniPythonV2Dataset.VOCAB), d_model=256, n_head=8, d_ff=688, max_seq_len=2048)
    py_train = MiniPythonV2Dataset(num_samples=80_000, seq_len=512, n_lines=24, eval_final_only=False, seed=401)
    py_v24_tr = MiniPythonV2Dataset(num_samples=n_eval, seq_len=512, n_lines=24, eval_final_only=False, seed=7201)
    py_v24_fn = MiniPythonV2Dataset(num_samples=n_eval, seq_len=512, n_lines=24, eval_final_only=True, seed=7201)
    py_v48_tr = MiniPythonV2Dataset(num_samples=n_eval_long, seq_len=1024, n_lines=48, eval_final_only=False, seed=7202)
    py_v48_fn = MiniPythonV2Dataset(num_samples=n_eval_long, seq_len=1024, n_lines=48, eval_final_only=True, seed=7202)
    py_v96_tr = MiniPythonV2Dataset(num_samples=n_eval_long, seq_len=2048, n_lines=96, eval_final_only=False, seed=7203)
    py_v96_fn = MiniPythonV2Dataset(num_samples=n_eval_long, seq_len=2048, n_lines=96, eval_final_only=True, seed=7203)

    report["mini_python_v2"] = {}
    report["router_inspection"] = {}

    for arch in arches:
        ttc_rng = (2, 4) if arch == "ram_cpu_ttc" else None
        model, dt = train_arch(arch, py_spec, py_train, dev.device, steps=py_steps, batch_size=32, lr=1.2e-3, random_ttc_loops=ttc_rng)

        if arch != "ram_cpu_ttc":
            t24 = eval_acc(model, py_v24_tr, dev.device, batch_size=32)
            f24 = eval_acc(model, py_v24_fn, dev.device, batch_size=32)
            t48 = eval_acc(model, py_v48_tr, dev.device, batch_size=16)
            f48 = eval_acc(model, py_v48_fn, dev.device, batch_size=16)
            t96 = eval_acc(model, py_v96_tr, dev.device, batch_size=8)
            f96 = eval_acc(model, py_v96_fn, dev.device, batch_size=8)
            report["mini_python_v2"][arch] = {
                "params": model.count_params(),
                "train_s": round(dt, 1),
                "L24_trace": round(t24, 2), "L24_final": round(f24, 2),
                "L48_trace": round(t48, 2), "L48_final": round(f48, 2),
                "L96_trace": round(t96, 2), "L96_final": round(f96, 2),
            }
            console.print(
                f"[bold]{arch:18s}[/bold] ({model.count_params()/1e6:.2f}M, {dt:5.1f}s) | "
                f"24L (T=512): [green]{t24:5.1f}%/{f24:5.1f}%[/green] | "
                f"48L (T=1024): [yellow]{t48:5.1f}%/{f48:5.1f}%[/yellow] | "
                f"96L (T=2048): [cyan]{t96:5.1f}%/{f96:5.1f}%[/cyan]"
            )
            if arch in ("ram_cpu_cross_mod", "ram_cpu_nope"):
                rstats = inspect_python_router(model, py_v24_tr, dev.device, n_seqs=16 if args.smoke else 64)
                report["router_inspection"][arch] = rstats
                console.print(f"  [dim]Router {arch} Top Loop-3: {rstats['top_loop3_python_tokens'][:6]}[/dim]")
        else:
            res: dict[str, Any] = {"params": model.count_params(), "train_s": round(dt, 1), "by_loops": {}}
            for kt in [3, 6, 8]:
                t24 = eval_acc(model, py_v24_tr, dev.device, batch_size=32, num_loops=kt)
                f24 = eval_acc(model, py_v24_fn, dev.device, batch_size=32, num_loops=kt)
                t48 = eval_acc(model, py_v48_tr, dev.device, batch_size=16, num_loops=kt)
                f48 = eval_acc(model, py_v48_fn, dev.device, batch_size=16, num_loops=kt)
                t96 = eval_acc(model, py_v96_tr, dev.device, batch_size=8, num_loops=kt)
                f96 = eval_acc(model, py_v96_fn, dev.device, batch_size=8, num_loops=kt)
                res["by_loops"][f"K={kt}"] = {
                    "L24_trace": round(t24, 2), "L24_final": round(f24, 2),
                    "L48_trace": round(t48, 2), "L48_final": round(f48, 2),
                    "L96_trace": round(t96, 2), "L96_final": round(f96, 2),
                }
                console.print(
                    f"[bold]{arch} (K={kt})[/bold] ({model.count_params()/1e6:.2f}M, {dt:5.1f}s) | "
                    f"24L (T=512): [green]{t24:5.1f}%/{f24:5.1f}%[/green] | "
                    f"48L (T=1024): [yellow]{t48:5.1f}%/{f48:5.1f}%[/yellow] | "
                    f"96L (T=2048): [cyan]{t96:5.1f}%/{f96:5.1f}%[/cyan]"
                )
            report["mini_python_v2"][arch] = res

        del model
        torch.cuda.empty_cache()

    if not args.smoke:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"\n[bold green]Saved full RAM-CPU exploration to {OUT_PATH}[/bold green]")
    else:
        console.print("\n[bold green]Smoke test passed 100%![/bold green]")


if __name__ == "__main__":
    main()
