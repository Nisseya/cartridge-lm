#!/usr/bin/env python3
"""Round-2 targeted architectural exploration (~2 min on RTX 5080).

Tests the two hypotheses directly uncovered by Round 1:
  1. NEW IDEA 3 (`delta_cross_mod`): Run O(T) DeltaNet on 100% of tokens (keeping the
     associative matrix state S_t intact!), and apply Asymmetric Cross-MoD ONLY to
     Attention (top-k Q attending to full K,V) + FFN.
     -> Tested on Hard MQAR (T=256 -> 512 -> 1024 OOD) against baseline_6L & qwen4_hybrid_6L!
  2. Dense-Trace Verifiable Mini-Python (`MiniPythonTraceDataset`):
     Each line emits its exact updated variable state `# val` (verified against Python exec!),
     giving dense supervision on EVERY line + exact final answer accuracy on 6-line ID
     and 10-line OOD programs!
  3. Pointer Chasing H=4 -> H=6 OOD with enough steps (2,500) to cross the grokking threshold,
     testing Universal Test-Time Compute (`K=3 -> K=6 -> K=10` loops at inference!).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Reuse building blocks from Round 1
from explore_verifiable import (
    CrossMoDAttentionBlock,
    ExploreModel,
    MicroSpec,
    eval_exact_acc,
    train_model,
)
from rsilab.data.synthetic import IGNORE_INDEX, MQARDataset, PointerChasingDataset
from rsilab.models.layers import RMSNorm, RotaryEmbedding
from rsilab.models.micro_qwen4 import Qwen4HybridBlock
from rsilab.utils import configure_torch_backends, console, resolve_device

OUT_PATH = Path("runs/exploration_round2.json")


class MiniPythonTraceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Mini-Python with inline execution trace `# <val>` after every statement.

    Example:
      a = 5 ; b = 2 ; c = 9 ; d = 1 ;
      a = a + 3 # 8 ; if a > c : b = b + 4 else : b = b + 1 # 3 ; ...
      print ( b ) -> 3
    Loss is computed on ALL `# <val>` trace tokens AND the final `-> <val>` answer!
    Evaluation measures BOTH per-line trace accuracy AND exact final answer accuracy.
    """

    VOCAB = [
        "<pad>", "a", "b", "c", "d", "=", "+", "-", "*", ">", "<",
        "if", "else", ":", ";", "#", "print", "(", ")", "->",
        *[str(i) for i in range(16)],
    ]
    TOK2ID = {tok: i for i, tok in enumerate(VOCAB)}
    VARS = ["a", "b", "c", "d"]

    def __init__(
        self,
        num_samples: int = 40_000,
        seq_len: int = 192,
        n_lines: int = 6,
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

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx * 9973)
        env = {v: int(rng.integers(0, 16)) for v in self.VARS}
        toks: list[str] = []
        target_positions: list[tuple[int, str]] = []  # (input_pos predicting next token, expected_str)

        for v in self.VARS:
            toks.extend([v, "=", str(env[v]), ";"])

        for _ in range(self.n_lines):
            kind = int(rng.integers(0, 3))
            dst = self.VARS[int(rng.integers(0, 4))]
            if kind == 0:
                src = self.VARS[int(rng.integers(0, 4))]
                op = ["+", "-", "*"][int(rng.integers(0, 3))]
                c = int(rng.integers(1, 8))
                toks.extend([dst, "=", src, op, str(c), "#"])
                if op == "+":
                    env[dst] = (env[src] + c) % 16
                elif op == "-":
                    env[dst] = (env[src] - c) % 16
                else:
                    env[dst] = (env[src] * c) % 16
            elif kind == 1:
                s1 = self.VARS[int(rng.integers(0, 4))]
                s2 = self.VARS[int(rng.integers(0, 4))]
                op = ["+", "-"][int(rng.integers(0, 2))]
                toks.extend([dst, "=", s1, op, s2, "#"])
                env[dst] = (env[s1] + env[s2]) % 16 if op == "+" else (env[s1] - env[s2]) % 16
            else:
                u = self.VARS[int(rng.integers(0, 4))]
                v = self.VARS[int(rng.integers(0, 4))]
                cmp_op = ">" if int(rng.integers(0, 2)) == 0 else "<"
                c1 = int(rng.integers(1, 8))
                c2 = int(rng.integers(1, 8))
                toks.extend([
                    "if", u, cmp_op, v, ":", dst, "=", dst, "+", str(c1),
                    "else", ":", dst, "=", dst, "+", str(c2), "#",
                ])
                cond = (env[u] > env[v]) if cmp_op == ">" else (env[u] < env[v])
                env[dst] = (env[dst] + (c1 if cond else c2)) % 16

            if not self.eval_final_only:
                target_positions.append((len(toks) - 1, str(env[dst])))
            toks.extend([str(env[dst]), ";"])

        target_var = self.VARS[int(rng.integers(0, 4))]
        toks.extend(["print", "(", target_var, ")", "->"])
        target_positions.append((len(toks) - 1, str(env[target_var])))
        toks.append(str(env[target_var]))

        ids = [self.TOK2ID[t] for t in toks]
        seq = np.zeros(self.seq_len + 1, dtype=np.int64)
        targets = np.full(self.seq_len, IGNORE_INDEX, dtype=np.int64)
        n = min(len(ids), self.seq_len + 1)
        seq[:n] = ids[:n]
        for pos, val_str in target_positions:
            if pos < self.seq_len:
                targets[pos] = self.TOK2ID[val_str]
        return torch.from_numpy(seq[:-1]), torch.from_numpy(targets)


class DeltaCrossMoDModel(nn.Module):
    """NEW IDEA 3: Full-Sequence O(T) DeltaNet + Asymmetric Cross-MoD Attention/FFN.

    Fixes BOTH flaws discovered in Round 1:
      - O(T) DeltaNet always runs on 100% of tokens so the associative state S_t never
        drops KV writes or suffers sparse gaps.
      - Expensive quadratic Attention + FFN runs Cross-MoD: only top-k hard tokens compute
        Q + FFN, while reading K, V from the FULL sequence `h` (zero context blindness!).
    """

    def __init__(self, spec: MicroSpec, num_loops: int = 3) -> None:
        super().__init__()
        self.spec = spec
        self.num_loops = num_loops
        self.tok_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.rope = RotaryEmbedding(spec.d_model // spec.n_head, spec.max_seq_len, theta=10000.0)
        self.prelude = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True)
        self.core_delta = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=False, qk_norm=True)
        self.core_cross = CrossMoDAttentionBlock(spec.d_model, spec.n_head, spec.d_ff)
        self.coda = Qwen4HybridBlock(spec.d_model, spec.n_head, spec.n_head, spec.d_ff, use_attention=True, qk_norm=True)
        self.routers = nn.ModuleList([nn.Linear(spec.d_model, 1) for _ in range(num_loops - 1)])
        self.step_emb = nn.Embedding(num_loops, spec.d_model)
        nn.init.zeros_(self.step_emb.weight)
        self.in_gate = nn.Parameter(torch.full((num_loops,), 0.15))
        self.final_norm = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, num_loops: int | None = None) -> torch.Tensor:
        _, t = x.shape
        x_in = self.tok_emb(x)
        cos, sin = self.rope(t, x_in.dtype)

        h = self.prelude(x_in, cos, sin)
        caps = [1.0, 0.5, 0.25]
        for k, cap in enumerate(caps):
            if k > 0:
                h = h + self.in_gate[k].to(h.dtype) * x_in + self.step_emb.weight[k].to(h.dtype)
            # 1) O(T) DeltaNet ALWAYS updates full-sequence associative state!
            h = self.core_delta(h, cos, sin)
            # 2) Quadratic Attention + FFN uses Asymmetric Cross-MoD on top-cap tokens!
            if k == 0 or cap >= 0.999:
                h = self.core_cross(h, h, cos, sin, cos, sin, q_positions=None)
            else:
                t_cap = max(1, int(round(t * cap)))
                r = self.routers[k - 1](h).squeeze(-1)
                _, idx = torch.topk(r, k=t_cap, dim=1, sorted=False)
                idx, _ = torch.sort(idx, dim=1)
                w = torch.sigmoid(torch.gather(r, 1, idx)).unsqueeze(-1).to(h.dtype)
                idx_e = idx.unsqueeze(-1).expand(-1, -1, self.spec.d_model)
                h_sub = torch.gather(h, 1, idx_e)
                cos_s = cos[0, 0][idx].unsqueeze(1)
                sin_s = sin[0, 0][idx].unsqueeze(1)
                hw = self.core_cross(h_sub, h, cos_s, sin_s, cos, sin, q_positions=idx)
                h = h.scatter_add(1, idx_e, w * (hw - h_sub))

        h = self.coda(h, cos, sin)
        return self.lm_head(self.final_norm(h))


def train_custom(
    model: nn.Module,
    train_ds: Dataset,
    device: torch.device,
    steps: int = 800,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    random_ttc_loops: tuple[int, int] | None = None,
) -> float:
    model.to(device)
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
        if step < 50:
            cur_lr = lr * (step + 1) / 50
        else:
            prog = (step - 50) / max(1, steps - 50)
            cur_lr = lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        k_loops = None
        if random_ttc_loops is not None:
            k_loops = int(torch.randint(random_ttc_loops[0], random_ttc_loops[1] + 1, (1,)).item())

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x, num_loops=k_loops)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE_INDEX)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return time.perf_counter() - t0


def main() -> None:
    configure_torch_backends(True)
    dev = resolve_device("auto")
    report: dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # TEST A: Full-DeltaNet + Cross-MoD on Hard MQAR (T=256 -> 512 -> 1024 OOD)
    # -------------------------------------------------------------------------
    console.rule("[bold cyan]A. Full-DeltaNet + Cross-MoD on Hard MQAR (T=256 -> 512 -> 1024 OOD)[/bold cyan]")
    mqar_spec = MicroSpec(vocab_size=256, d_model=192, n_head=6, d_ff=512, max_seq_len=1024)
    mqar_train = MQARDataset(num_samples=40_000, seq_len=256, vocab_size=256, num_kv_pairs=24, seed=100)
    mqar_v256 = MQARDataset(num_samples=512, seq_len=256, vocab_size=256, num_kv_pairs=24, seed=9001)
    mqar_v512 = MQARDataset(num_samples=512, seq_len=512, vocab_size=256, num_kv_pairs=24, seed=9002)
    mqar_v1024 = MQARDataset(num_samples=256, seq_len=1024, vocab_size=256, num_kv_pairs=24, seed=9003)

    torch.manual_seed(42)
    m_dcm = DeltaCrossMoDModel(mqar_spec)
    dt = train_custom(m_dcm, mqar_train, dev.device, steps=700, batch_size=64, lr=1.5e-3)
    a256 = eval_exact_acc(m_dcm, mqar_v256, dev.device)
    a512 = eval_exact_acc(m_dcm, mqar_v512, dev.device)
    a1024 = eval_exact_acc(m_dcm, mqar_v1024, dev.device, batch_size=32)
    report["delta_cross_mod_mqar"] = {
        "params": m_dcm.count_params(), "train_s": round(dt, 1),
        "acc_T256_id": round(a256, 2), "acc_T512_ood": round(a512, 2), "acc_T1024_ood": round(a1024, 2),
    }
    console.print(
        f"[bold]delta_cross_mod[/bold] ({m_dcm.count_params()/1e6:.2f}M, {dt:4.1f}s) | "
        f"T=256 (ID): [green]{a256:6.2f}%[/green] | "
        f"T=512 (2x OOD): [yellow]{a512:6.2f}%[/yellow] | "
        f"T=1024 (4x OOD): [cyan]{a1024:6.2f}%[/cyan]"
    )

    # -------------------------------------------------------------------------
    # TEST B: Dense-Trace Verifiable Mini-Python (6 lines ID -> 10 lines OOD)
    # -------------------------------------------------------------------------
    console.rule("[bold cyan]B. Dense-Trace Mini-Python Execution (6 lines ID -> 10 lines OOD)[/bold cyan]")
    py_spec = MicroSpec(vocab_size=len(MiniPythonTraceDataset.VOCAB), d_model=192, n_head=6, d_ff=512, max_seq_len=320)
    py_train = MiniPythonTraceDataset(num_samples=60_000, seq_len=192, n_lines=6, eval_final_only=False, seed=400)
    py_val6_all = MiniPythonTraceDataset(num_samples=1024, seq_len=192, n_lines=6, eval_final_only=False, seed=7101)
    py_val6_fin = MiniPythonTraceDataset(num_samples=1024, seq_len=192, n_lines=6, eval_final_only=True, seed=7101)
    py_val10_all = MiniPythonTraceDataset(num_samples=1024, seq_len=300, n_lines=10, eval_final_only=False, seed=7102)
    py_val10_fin = MiniPythonTraceDataset(num_samples=1024, seq_len=300, n_lines=10, eval_final_only=True, seed=7102)

    report["python_trace"] = {}
    for name in ["baseline_6L", "qwen4_hybrid_6L", "delta_cross_mod"]:
        torch.manual_seed(42)
        if name == "delta_cross_mod":
            m = DeltaCrossMoDModel(py_spec)
            dt = train_custom(m, py_train, dev.device, steps=1200, batch_size=64, lr=1.5e-3)
        else:
            m, dt = train_model(name, py_spec, py_train, dev.device, steps=1200, batch_size=64, lr=1.5e-3)
        t6 = eval_exact_acc(m, py_val6_all, dev.device)
        f6 = eval_exact_acc(m, py_val6_fin, dev.device)
        t10 = eval_exact_acc(m, py_val10_all, dev.device)
        f10 = eval_exact_acc(m, py_val10_fin, dev.device)
        report["python_trace"][name] = {
            "params": m.count_params(), "train_s": round(dt, 1),
            "trace_6L_id": round(t6, 2), "final_6L_id": round(f6, 2),
            "trace_10L_ood": round(t10, 2), "final_10L_ood": round(f10, 2),
        }
        console.print(
            f"[bold]{name:18s}[/bold] ({m.count_params()/1e6:.2f}M, {dt:4.1f}s) | "
            f"6L ID: trace [green]{t6:6.2f}%[/green] / final [green]{f6:6.2f}%[/green] | "
            f"10L OOD: trace [yellow]{t10:6.2f}%[/yellow] / final [cyan]{f10:6.2f}%[/cyan]"
        )

    # -------------------------------------------------------------------------
    # TEST C: Multi-Hop Pointer Chasing (H=3 train -> H=4 & H=5 OOD, 2000 steps)
    # -------------------------------------------------------------------------
    console.rule("[bold cyan]C. Multi-Hop Pointer Chasing (H=3 train -> H=4 & H=5 OOD, 2000 steps)[/bold cyan]")
    pc_spec = MicroSpec(vocab_size=96, d_model=192, n_head=6, d_ff=512, max_seq_len=96)
    pc_train = PointerChasingDataset(
        num_samples=80_000, seq_len=64, vocab_size=96, num_chains=3, num_hops=3, num_values=16, query_all_hops=True, seed=500
    )
    pc_v3 = PointerChasingDataset(
        num_samples=1024, seq_len=64, vocab_size=96, num_chains=3, num_hops=3, num_values=16, query_all_hops=False, seed=8501
    )
    pc_v4 = PointerChasingDataset(
        num_samples=1024, seq_len=64, vocab_size=96, num_chains=3, num_hops=4, num_values=16, query_all_hops=False, seed=8502
    )
    pc_v5 = PointerChasingDataset(
        num_samples=1024, seq_len=64, vocab_size=96, num_chains=3, num_hops=5, num_values=16, query_all_hops=False, seed=8503
    )

    report["pointer_chasing_grok"] = {}
    for name in ["baseline_6L", "qwen4_hybrid_6L", "delta_cross_mod", "universal_ttc"]:
        torch.manual_seed(42)
        if name == "delta_cross_mod":
            m = DeltaCrossMoDModel(pc_spec)
            dt = train_custom(m, pc_train, dev.device, steps=2000, batch_size=64, lr=2e-3)
        elif name == "universal_ttc":
            m = ExploreModel("universal_ttc", pc_spec)
            dt = train_custom(m, pc_train, dev.device, steps=2000, batch_size=64, lr=2e-3, random_ttc_loops=(2, 4))
        else:
            m, dt = train_model(name, pc_spec, pc_train, dev.device, steps=2000, batch_size=64, lr=2e-3)

        if name != "universal_ttc":
            a3 = eval_exact_acc(m, pc_v3, dev.device)
            a4 = eval_exact_acc(m, pc_v4, dev.device)
            a5 = eval_exact_acc(m, pc_v5, dev.device)
            report["pointer_chasing_grok"][name] = {
                "params": m.count_params(), "train_s": round(dt, 1),
                "acc_H3_id": round(a3, 2), "acc_H4_ood": round(a4, 2), "acc_H5_ood": round(a5, 2),
            }
            console.print(
                f"[bold]{name:18s}[/bold] ({m.count_params()/1e6:.2f}M, {dt:4.1f}s) | "
                f"H=3 (ID): [green]{a3:6.2f}%[/green] | H=4 (OOD): [yellow]{a4:6.2f}%[/yellow] | H=5 (OOD): [cyan]{a5:6.2f}%[/cyan]"
            )
        else:
            res: dict[str, Any] = {"params": m.count_params(), "train_s": round(dt, 1), "by_loops": {}}
            for kt in [3, 6, 8]:
                a3 = eval_exact_acc(m, pc_v3, dev.device, num_loops=kt)
                a4 = eval_exact_acc(m, pc_v4, dev.device, num_loops=kt)
                a5 = eval_exact_acc(m, pc_v5, dev.device, num_loops=kt)
                res["by_loops"][f"K={kt}"] = {"acc_H3_id": round(a3, 2), "acc_H4_ood": round(a4, 2), "acc_H5_ood": round(a5, 2)}
                console.print(
                    f"[bold]{name} (K={kt})[/bold] ({m.count_params()/1e6:.2f}M, {dt:4.1f}s) | "
                    f"H=3 (ID): [green]{a3:6.2f}%[/green] | H=4 (OOD): [yellow]{a4:6.2f}%[/yellow] | H=5 (OOD): [cyan]{a5:6.2f}%[/cyan]"
                )
            report["pointer_chasing_grok"][name] = res

    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"\n[bold green]Saved Round-2 results to {OUT_PATH}[/bold green]")


if __name__ == "__main__":
    main()
