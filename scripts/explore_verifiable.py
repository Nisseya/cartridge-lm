#!/usr/bin/env python3
"""Fast, 100%-verifiable architectural exploration suite (RTX 5080, ~3 min total).

Tests 3 verifiable playgrounds BEFORE committing to Palier M full pre-training:
  1. Long-Context Exact Recall (Hard MQAR): train T=256 (24 pairs) -> zero-shot OOD T=512 & T=1024.
  2. Multi-Hop Latent Reasoning (Pointer Chasing): train H=4 -> zero-shot OOD H=6 & H=8
     + Test-Time Compute loop scaling (K=3 -> K=6 -> K=10 loops without retraining!).
  3. Verifiable Mini-Python Code Execution (state mutation + if/else branches):
     train 6-line programs -> zero-shot OOD 10-line programs (verified against Python exec!).

Compares 5 architectural mechanisms at matched micro-scale (d=192, h=6):
  - baseline_6L       : 6x Full GQA Attention (fixed depth)
  - qwen4_hybrid_6L   : 4x Fused DeltaNet + 2x Full GQA (fixed depth)
  - looped_mod_orig   : S4-style MoD where Loop k>=1 selected tokens only attend to EACH OTHER
  - looped_cross_mod  : NEW IDEA 1 — Asymmetric Cross-MoD: only top-k hard tokens run Q+FFN,
                        but Attention reads K/V from the FULL sequence (no context blindness!)
  - universal_ttc     : NEW IDEA 2 — Test-Time Compute weight-tied recurrent core (trained with
                        random K in {2,3,4} loops, evaluated at K=3, 6, 10 at inference!)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from rsilab.data.synthetic import IGNORE_INDEX, MQARDataset, PointerChasingDataset
from rsilab.models.layers import RMSNorm, RotaryEmbedding, SwiGLU, apply_rotary_emb
from rsilab.models.micro_qwen4 import Qwen4HybridBlock
from rsilab.utils import configure_torch_backends, console, resolve_device

OUT_PATH = Path("runs/exploration_verifiable.json")


# ---------------------------------------------------------------------------
# 1. Verifiable Mini-Python Code Execution Dataset (verified by Python exec!)
# ---------------------------------------------------------------------------
class MiniPythonExecDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Exact-match Python state-tracking & branching execution benchmark.

    Generates valid Python programs with:
      - 4 variables: a, b, c, d (initialized to ints in 0..15)
      - `n_lines` sequential mutations mixing arithmetic (+, -, *) mod 16
        and conditional branches (`if x > y : z = ... else : z = ...`)
      - final query: `print ( target ) -> exact value (0..15)`

    Unlike static pointer graphs, variables are OVERWRITTEN sequentially,
    requiring genuine ordered state tracking + conditional branching.
    """

    VOCAB = [
        "<pad>", "a", "b", "c", "d", "=", "+", "-", "*", ">", "<",
        "if", "else", ":", ";", "print", "(", ")", "->",
        *[str(i) for i in range(16)],
    ]
    TOK2ID = {tok: i for i, tok in enumerate(VOCAB)}
    ID2TOK = {i: tok for i, tok in enumerate(VOCAB)}
    VARS = ["a", "b", "c", "d"]

    def __init__(
        self,
        num_samples: int = 30_000,
        seq_len: int = 128,
        n_lines: int = 6,
        seed: int = 1337,
    ) -> None:
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.n_lines = n_lines
        self.seed = seed
        self.vocab_size = len(self.VOCAB)

    def __len__(self) -> int:
        return self.num_samples

    def _generate_program(self, rng: np.random.Generator) -> tuple[list[str], int, str]:
        env = {v: int(rng.integers(0, 16)) for v in self.VARS}
        toks: list[str] = []
        py_lines: list[str] = []

        # Initialize all 4 variables
        for v in self.VARS:
            toks.extend([v, "=", str(env[v]), ";"])
            py_lines.append(f"{v} = {env[v]}")

        for _ in range(self.n_lines):
            kind = int(rng.integers(0, 3))
            dst = self.VARS[int(rng.integers(0, 4))]
            if kind == 0:
                # dst = src op const
                src = self.VARS[int(rng.integers(0, 4))]
                op = ["+", "-", "*"][int(rng.integers(0, 3))]
                c = int(rng.integers(1, 8))
                toks.extend([dst, "=", src, op, str(c), ";"])
                if op == "+":
                    env[dst] = (env[src] + c) % 16
                elif op == "-":
                    env[dst] = (env[src] - c) % 16
                else:
                    env[dst] = (env[src] * c) % 16
                py_lines.append(f"{dst} = ({src} {op} {c}) % 16")
            elif kind == 1:
                # dst = src1 op src2
                s1 = self.VARS[int(rng.integers(0, 4))]
                s2 = self.VARS[int(rng.integers(0, 4))]
                op = ["+", "-"][int(rng.integers(0, 2))]
                toks.extend([dst, "=", s1, op, s2, ";"])
                env[dst] = (env[s1] + env[s2]) % 16 if op == "+" else (env[s1] - env[s2]) % 16
                py_lines.append(f"{dst} = ({s1} {op} {s2}) % 16")
            else:
                # if u > v : dst = dst + c1 else : dst = dst + c2
                u = self.VARS[int(rng.integers(0, 4))]
                v = self.VARS[int(rng.integers(0, 4))]
                cmp_op = ">" if int(rng.integers(0, 2)) == 0 else "<"
                c1 = int(rng.integers(1, 8))
                c2 = int(rng.integers(1, 8))
                toks.extend([
                    "if", u, cmp_op, v, ":", dst, "=", dst, "+", str(c1),
                    "else", ":", dst, "=", dst, "+", str(c2), ";",
                ])
                cond = (env[u] > env[v]) if cmp_op == ">" else (env[u] < env[v])
                env[dst] = (env[dst] + (c1 if cond else c2)) % 16
                py_lines.append(
                    f"{dst} = ({dst} + ({c1} if {u} {cmp_op} {v} else {c2})) % 16"
                )

        target_var = self.VARS[int(rng.integers(0, 4))]
        toks.extend(["print", "(", target_var, ")", "->"])
        ans = env[target_var]
        py_lines.append(f"_result = {target_var}")
        return toks, ans, "\n".join(py_lines)

    def verify_with_python_exec(self, n_checks: int = 50) -> None:
        """Sanity check: verify generated ground-truth matches real Python exec()."""
        for i in range(n_checks):
            rng = np.random.default_rng(self.seed + i * 9973)
            _, ans, code = self._generate_program(rng)
            ns: dict[str, Any] = {}
            exec(code, {}, ns)
            assert ns["_result"] == ans, f"Mismatch: {ns['_result']} != {ans}\n{code}"

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 9973)
        toks, ans, _ = self._generate_program(rng)
        ids = [self.TOK2ID[t] for t in toks]
        ans_id = self.TOK2ID[str(ans)]

        seq = np.zeros(self.seq_len + 1, dtype=np.int64)
        targets = np.full(self.seq_len, IGNORE_INDEX, dtype=np.int64)
        n = min(len(ids), self.seq_len)
        seq[:n] = ids[:n]
        if n < self.seq_len:
            seq[n] = ans_id
            targets[n - 1] = ans_id
        return torch.from_numpy(seq[:-1]), torch.from_numpy(targets)


# ---------------------------------------------------------------------------
# 2. Asymmetric Cross-Attention Block (for NEW IDEA 1: Cross-MoD!)
# ---------------------------------------------------------------------------
class CrossMoDAttentionBlock(nn.Module):
    """Only selected hard tokens compute Q and FFN, while K and V come from the FULL sequence!

    Fixes the context-blindness flaw of standard MoD: a selected query token in Loop k>=1
    can still attend causally to EVERY previous context token (even ones skipped by MoD).
    """

    def __init__(self, d_model: int, n_head: int, d_ff: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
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
    ) -> torch.Tensor:
        b, tq, c = h_q.shape
        tk = h_kv.shape[1]

        q_in = self.norm1(h_q)
        kv_in = self.norm_kv(h_kv)

        q = self.q_norm(self.q_proj(q_in).view(b, tq, self.n_head, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(kv_in).view(b, tk, self.n_head, self.head_dim)).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, tk, self.n_head, self.head_dim).transpose(1, 2)

        q, _ = apply_rotary_emb(q, q, cos_q, sin_q)
        _, k = apply_rotary_emb(k, k, cos_kv, sin_kv)

        if q_positions is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Strict causal mask: query at original pos p can attend to any key pos j <= p
            kv_pos = torch.arange(tk, device=h_q.device).view(1, 1, 1, tk)
            q_pos = q_positions.view(b, 1, tq, 1)
            mask = kv_pos <= q_pos  # bool (B, 1, Tq, Tk)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(b, tq, c)
        h_q = h_q + self.o_proj(out)
        h_q = h_q + self.ffn(self.norm2(h_q))
        return h_q


# ---------------------------------------------------------------------------
# 3. Five Experimental Micro-Architectures (matched d=192, h=6)
# ---------------------------------------------------------------------------
@dataclass
class MicroSpec:
    vocab_size: int
    d_model: int = 192
    n_head: int = 6
    d_ff: int = 512
    max_seq_len: int = 1024


class ExploreModel(nn.Module):
    """Unified wrapper supporting all 5 exploration architectures cleanly."""

    def __init__(self, arch: str, spec: MicroSpec) -> None:
        super().__init__()
        self.arch = arch
        self.spec = spec
        self.tok_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.rope = RotaryEmbedding(spec.d_model // spec.n_head, spec.max_seq_len, theta=10000.0)
        self.final_norm = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)

        if arch == "baseline_6L":
            self.blocks = nn.ModuleList([
                Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=True, qk_norm=True)
                for _ in range(6)
            ])
        elif arch == "qwen4_hybrid_6L":
            # 2:1 DeltaNet : Attention (layers 2 and 5 are Full Attention, rest are DeltaNet)
            self.blocks = nn.ModuleList([
                Qwen4HybridBlock(
                    spec.d_model, spec.n_head, spec.n_head, spec.d_ff,
                    use_attention=((i + 1) % 3 == 0), qk_norm=True,
                )
                for i in range(6)
            ])
        elif arch == "looped_mod_orig":
            # Prelude (DeltaNet) + 2-layer Core (DeltaNet + Attn) x 3 loops with MoD [1.0, 0.5, 0.25] + Coda (Attn)
            self.prelude = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True)
            self.core = nn.ModuleList([
                Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True),
                Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=True, qk_norm=True),
            ])
            self.coda = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=True, qk_norm=True)
            self.routers = nn.ModuleList([nn.Linear(spec.d_model, 1) for _ in range(2)])
            self.step_emb = nn.Embedding(3, spec.d_model)
            nn.init.zeros_(self.step_emb.weight)
            self.in_gate = nn.Parameter(torch.full((3,), 0.15))
        elif arch == "looped_cross_mod":
            # NEW IDEA 1: Prelude (DeltaNet) + 2-layer Core (CrossMoD Attn + CrossMoD Attn) x 3 loops
            # Hard tokens run Q + FFN, while K/V always come from FULL sequence h!
            self.prelude = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True)
            self.core_delta = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True)
            self.core_cross = CrossMoDAttentionBlock(spec.d_model, spec.n_head, spec.d_ff)
            self.coda = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=True, qk_norm=True)
            self.routers = nn.ModuleList([nn.Linear(spec.d_model, 1) for _ in range(2)])
            self.step_emb = nn.Embedding(3, spec.d_model)
            nn.init.zeros_(self.step_emb.weight)
            self.in_gate = nn.Parameter(torch.full((3,), 0.15))
        elif arch == "universal_ttc":
            # NEW IDEA 2: Depth-extrapolatable Universal Recurrent Core (no loop-index cap!)
            # Prelude (DeltaNet) + Shared 2-layer Core (DeltaNet + Full Attn) iterated K times
            # (random K in {2,3,4} during training; arbitrary K=3, 6, 10 at test time!) + Coda (Attn)
            self.prelude = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True)
            self.core = nn.ModuleList([
                Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True),
                Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=True, qk_norm=True),
            ])
            self.coda = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=True, qk_norm=True)
            self.in_gate = nn.Parameter(torch.tensor(0.20))
            self.loop_norm = RMSNorm(spec.d_model)
        else:
            raise ValueError(arch)

        self.lm_head.weight = self.tok_emb.weight

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, num_loops: int | None = None) -> torch.Tensor:
        b, t = x.shape
        x_in = self.tok_emb(x)
        cos, sin = self.rope(t, x_in.dtype)

        if self.arch in ("baseline_6L", "qwen4_hybrid_6L"):
            h = x_in
            for blk in self.blocks:
                h = blk(h, cos, sin)
        elif self.arch == "looped_mod_orig":
            h = self.prelude(x_in, cos, sin)
            caps = [1.0, 0.5, 0.25]
            for k, cap in enumerate(caps):
                if k == 0:
                    for blk in self.core:
                        h = blk(h, cos, sin)
                else:
                    t_cap = max(1, int(round(t * cap)))
                    r = self.routers[k - 1](h).squeeze(-1)
                    _, idx = torch.topk(r, k=t_cap, dim=1, sorted=False)
                    idx, _ = torch.sort(idx, dim=1)
                    w = torch.sigmoid(torch.gather(r, 1, idx)).unsqueeze(-1).to(h.dtype)
                    idx_e = idx.unsqueeze(-1).expand(-1, -1, self.spec.d_model)
                    h_sub = torch.gather(h, 1, idx_e)
                    x_sub = torch.gather(x_in, 1, idx_e)
                    cos_s = cos[0, 0][idx].unsqueeze(1)
                    sin_s = sin[0, 0][idx].unsqueeze(1)
                    hw = h_sub + self.in_gate[k].to(h.dtype) * x_sub + self.step_emb.weight[k].to(h.dtype)
                    for blk in self.core:
                        hw = blk(hw, cos_s, sin_s)
                    h = h.scatter_add(1, idx_e, w * (hw - h_sub))
            h = self.coda(h, cos, sin)
        elif self.arch == "looped_cross_mod":
            h = self.prelude(x_in, cos, sin)
            caps = [1.0, 0.5, 0.25]
            for k, cap in enumerate(caps):
                if k == 0:
                    h = self.core_delta(h, cos, sin)
                    h = self.core_cross(h, h, cos, sin, cos, sin, q_positions=None)
                else:
                    t_cap = max(1, int(round(t * cap)))
                    r = self.routers[k - 1](h).squeeze(-1)
                    _, idx = torch.topk(r, k=t_cap, dim=1, sorted=False)
                    idx, _ = torch.sort(idx, dim=1)
                    w = torch.sigmoid(torch.gather(r, 1, idx)).unsqueeze(-1).to(h.dtype)
                    idx_e = idx.unsqueeze(-1).expand(-1, -1, self.spec.d_model)
                    h_sub = torch.gather(h, 1, idx_e)
                    x_sub = torch.gather(x_in, 1, idx_e)
                    cos_s = cos[0, 0][idx].unsqueeze(1)
                    sin_s = sin[0, 0][idx].unsqueeze(1)
                    hw = h_sub + self.in_gate[k].to(h.dtype) * x_sub + self.step_emb.weight[k].to(h.dtype)
                    # Hard tokens cross-attend to FULL sequence h (zero context blindness!)
                    hw = self.core_cross(hw, h, cos_s, sin_s, cos, sin, q_positions=idx)
                    h = h.scatter_add(1, idx_e, w * (hw - h_sub))
            h = self.coda(h, cos, sin)
        elif self.arch == "universal_ttc":
            k_loops = num_loops if num_loops is not None else 3
            h = self.prelude(x_in, cos, sin)
            for k in range(k_loops):
                if k > 0:
                    h = self.loop_norm(h) + self.in_gate.to(h.dtype) * x_in
                for blk in self.core:
                    h = blk(h, cos, sin)
            h = self.coda(h, cos, sin)

        return self.lm_head(self.final_norm(h))


# ---------------------------------------------------------------------------
# 4. Fast Training & Exact Evaluation Helpers
# ---------------------------------------------------------------------------
def train_model(
    arch: str,
    spec: MicroSpec,
    train_ds: Dataset,
    device: torch.device,
    steps: int = 700,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    random_ttc_loops: tuple[int, int] | None = None,
) -> tuple[ExploreModel, float]:
    torch.manual_seed(42)
    model = ExploreModel(arch, spec).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    it = iter(loader)

    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        # Cosine LR with short warmup
        if step < 40:
            cur_lr = lr * (step + 1) / 40
        else:
            prog = (step - 40) / max(1, steps - 40)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        k_loops = None
        if arch == "universal_ttc" and random_ttc_loops is not None:
            k_loops = int(torch.randint(random_ttc_loops[0], random_ttc_loops[1] + 1, (1,)).item())

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x, num_loops=k_loops)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE_INDEX)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    elapsed = time.perf_counter() - t0
    return model, elapsed


@torch.no_grad()
def eval_exact_acc(
    model: ExploreModel,
    ds: Dataset,
    device: torch.device,
    batch_size: int = 64,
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


def main() -> None:
    configure_torch_backends(True)
    dev = resolve_device("auto")
    report: dict[str, Any] = {}

    # Sanity-verify our Python execution dataset against real Python exec()!
    py_check = MiniPythonExecDataset(num_samples=64, seq_len=128, n_lines=6, seed=1)
    py_check.verify_with_python_exec(50)
    console.print("[green]MiniPythonExecDataset verified 50/50 against real Python exec()![/green]")

    # =========================================================================
    # BENCHMARK 1: Long-Context Exact Recall (MQAR) + Zero-Shot Length OOD
    # =========================================================================
    console.rule("[bold cyan]1. Exact Long-Context Recall (MQAR: train T=256 -> OOD T=512 & T=1024)[/bold cyan]")
    mqar_spec = MicroSpec(vocab_size=256, d_model=192, n_head=6, d_ff=512, max_seq_len=1024)
    mqar_train = MQARDataset(num_samples=40_000, seq_len=256, vocab_size=256, num_kv_pairs=24, seed=100)
    mqar_val_256 = MQARDataset(num_samples=512, seq_len=256, vocab_size=256, num_kv_pairs=24, seed=9001)
    mqar_val_512 = MQARDataset(num_samples=512, seq_len=512, vocab_size=256, num_kv_pairs=24, seed=9002)
    mqar_val_1024 = MQARDataset(num_samples=256, seq_len=1024, vocab_size=256, num_kv_pairs=24, seed=9003)

    report["mqar_long_context"] = {}
    for arch in ["baseline_6L", "qwen4_hybrid_6L", "looped_mod_orig", "looped_cross_mod"]:
        model, dt = train_model(arch, mqar_spec, mqar_train, dev.device, steps=700, batch_size=64, lr=1.5e-3)
        acc256 = eval_exact_acc(model, mqar_val_256, dev.device)
        acc512 = eval_exact_acc(model, mqar_val_512, dev.device)
        acc1024 = eval_exact_acc(model, mqar_val_1024, dev.device, batch_size=32)
        report["mqar_long_context"][arch] = {
            "params": model.count_params(),
            "train_s": round(dt, 1),
            "acc_T256_id": round(acc256, 2),
            "acc_T512_ood": round(acc512, 2),
            "acc_T1024_ood": round(acc1024, 2),
        }
        console.print(
            f"[bold]{arch:18s}[/bold] ({model.count_params()/1e6:.2f}M, {dt:4.1f}s) | "
            f"T=256 (ID): [green]{acc256:6.2f}%[/green] | "
            f"T=512 (2x OOD): [yellow]{acc512:6.2f}%[/yellow] | "
            f"T=1024 (4x OOD): [cyan]{acc1024:6.2f}%[/cyan]"
        )

    # =========================================================================
    # BENCHMARK 2: Multi-Hop Pure Reasoning + Test-Time Compute Loop Scaling
    # =========================================================================
    console.rule("[bold cyan]2. Pure Multi-Hop Reasoning (Pointer Chasing: train H=4 -> OOD H=6 & H=8)[/bold cyan]")
    pc_spec = MicroSpec(vocab_size=128, d_model=192, n_head=6, d_ff=512, max_seq_len=128)
    pc_train = PointerChasingDataset(
        num_samples=50_000, seq_len=96, vocab_size=128, num_chains=4, num_hops=4, num_values=16, query_all_hops=True, seed=200
    )
    pc_val_h4 = PointerChasingDataset(
        num_samples=1024, seq_len=96, vocab_size=128, num_chains=4, num_hops=4, num_values=16, query_all_hops=False, seed=8001
    )
    pc_val_h6 = PointerChasingDataset(
        num_samples=1024, seq_len=96, vocab_size=128, num_chains=4, num_hops=6, num_values=16, query_all_hops=False, seed=8002
    )
    pc_val_h8 = PointerChasingDataset(
        num_samples=1024, seq_len=128, vocab_size=128, num_chains=4, num_hops=8, num_values=16, query_all_hops=False, seed=8003
    )

    report["multi_hop_reasoning"] = {}
    for arch in ["baseline_6L", "qwen4_hybrid_6L", "looped_mod_orig", "looped_cross_mod", "universal_ttc"]:
        ttc_range = (2, 4) if arch == "universal_ttc" else None
        model, dt = train_model(
            arch, pc_spec, pc_train, dev.device, steps=900, batch_size=64, lr=1.5e-3, random_ttc_loops=ttc_range
        )
        if arch != "universal_ttc":
            a4 = eval_exact_acc(model, pc_val_h4, dev.device)
            a6 = eval_exact_acc(model, pc_val_h6, dev.device)
            a8 = eval_exact_acc(model, pc_val_h8, dev.device)
            report["multi_hop_reasoning"][arch] = {
                "params": model.count_params(),
                "train_s": round(dt, 1),
                "acc_H4_id": round(a4, 2),
                "acc_H6_ood": round(a6, 2),
                "acc_H8_ood": round(a8, 2),
            }
            console.print(
                f"[bold]{arch:18s}[/bold] ({model.count_params()/1e6:.2f}M, {dt:4.1f}s) | "
                f"H=4 (ID): [green]{a4:6.2f}%[/green] | "
                f"H=6 (OOD): [yellow]{a6:6.2f}%[/yellow] | "
                f"H=8 (OOD): [cyan]{a8:6.2f}%[/cyan]"
            )
        else:
            ttc_res: dict[str, Any] = {"params": model.count_params(), "train_s": round(dt, 1), "by_loops": {}}
            for k_test in [3, 6, 10]:
                a4 = eval_exact_acc(model, pc_val_h4, dev.device, num_loops=k_test)
                a6 = eval_exact_acc(model, pc_val_h6, dev.device, num_loops=k_test)
                a8 = eval_exact_acc(model, pc_val_h8, dev.device, num_loops=k_test)
                ttc_res["by_loops"][f"K={k_test}"] = {
                    "acc_H4_id": round(a4, 2),
                    "acc_H6_ood": round(a6, 2),
                    "acc_H8_ood": round(a8, 2),
                }
                console.print(
                    f"[bold]{arch} (K={k_test:2d})[/bold] ({model.count_params()/1e6:.2f}M, {dt:4.1f}s) | "
                    f"H=4 (ID): [green]{a4:6.2f}%[/green] | "
                    f"H=6 (OOD): [yellow]{a6:6.2f}%[/yellow] | "
                    f"H=8 (OOD): [cyan]{a8:6.2f}%[/cyan]"
                )
            report["multi_hop_reasoning"][arch] = ttc_res

    # =========================================================================
    # BENCHMARK 3: Verifiable Mini-Python Code Execution (State + If/Else)
    # =========================================================================
    console.rule("[bold cyan]3. Verifiable Mini-Python Code Execution (6 lines ID -> 10 lines OOD)[/bold cyan]")
    py_spec = MicroSpec(vocab_size=len(MiniPythonExecDataset.VOCAB), d_model=192, n_head=6, d_ff=512, max_seq_len=256)
    py_train = MiniPythonExecDataset(num_samples=50_000, seq_len=144, n_lines=6, seed=300)
    py_val_6 = MiniPythonExecDataset(num_samples=1024, seq_len=144, n_lines=6, seed=7001)
    py_val_10 = MiniPythonExecDataset(num_samples=1024, seq_len=224, n_lines=10, seed=7002)

    report["mini_python_exec"] = {}
    for arch in ["baseline_6L", "qwen4_hybrid_6L", "looped_mod_orig", "looped_cross_mod", "universal_ttc"]:
        ttc_range = (2, 4) if arch == "universal_ttc" else None
        model, dt = train_model(
            arch, py_spec, py_train, dev.device, steps=1000, batch_size=64, lr=1.5e-3, random_ttc_loops=ttc_range
        )
        if arch != "universal_ttc":
            a6 = eval_exact_acc(model, py_val_6, dev.device)
            a10 = eval_exact_acc(model, py_val_10, dev.device)
            report["mini_python_exec"][arch] = {
                "params": model.count_params(),
                "train_s": round(dt, 1),
                "acc_6lines_id": round(a6, 2),
                "acc_10lines_ood": round(a10, 2),
            }
            console.print(
                f"[bold]{arch:18s}[/bold] ({model.count_params()/1e6:.2f}M, {dt:4.1f}s) | "
                f"6 lines (ID): [green]{a6:6.2f}%[/green] | "
                f"10 lines (OOD): [yellow]{a10:6.2f}%[/yellow]"
            )
        else:
            ttc_res = {"params": model.count_params(), "train_s": round(dt, 1), "by_loops": {}}
            for k_test in [3, 6]:
                a6 = eval_exact_acc(model, py_val_6, dev.device, num_loops=k_test)
                a10 = eval_exact_acc(model, py_val_10, dev.device, num_loops=k_test)
                ttc_res["by_loops"][f"K={k_test}"] = {
                    "acc_6lines_id": round(a6, 2),
                    "acc_10lines_ood": round(a10, 2),
                }
                console.print(
                    f"[bold]{arch} (K={k_test:2d})[/bold] ({model.count_params()/1e6:.2f}M, {dt:4.1f}s) | "
                    f"6 lines (ID): [green]{a6:6.2f}%[/green] | "
                    f"10 lines (OOD): [yellow]{a10:6.2f}%[/yellow]"
                )
            report["mini_python_exec"][arch] = ttc_res

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"\n[bold green]Saved exploration results to {OUT_PATH}[/bold green]")


if __name__ == "__main__":
    main()
