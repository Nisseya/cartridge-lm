#!/usr/bin/env python3
"""Autonomous R&D Round 2 (~10-11 min on RTX 5080):
Architectural Evolution on top of our Round-1 Winner: Householder Exact-WY DeltaNet (beta in (0,2), head_dim=64)!

Compares 5 architectures at d=256, n_head=4 (head_dim=64), rope_theta=100k:
  1. qwen4_hybrid_8L    (6.4M) : 6x Householder DeltaNet + 2x GQA (upgraded non-looped baseline)
  2. ram_cpu_v1         (4.8M) : 4x DeltaNet RAM -> Cross-MoD CPU x3 -> Coda (-25% params)
  3. sandwich_ram_cpu   (4.8M) : NEW IDEA A — Bi-directional 2x RAM -> Cross-MoD CPU x3 -> 2x RAM -> Coda
                                 (allows CPU to WRITE deduced latent state back into O(T) DeltaNet RAM!)
  4. sandwich_lora_pkm  (4.9M active + cold PKM) : NEW IDEA B — Sandwich + Per-Loop LoRA-Relay (r=16)
                                 + Multi-Hop Semantic PKM queried on every CPU loop!
  5. sandwich_deep_ttc  (4.8M) : NEW IDEA C — Sandwich + Deep Loop Supervision (aux loss on every loop)
                                 + Universal Test-Time Compute (train K in {2,3,4} -> eval K=2,3,5,7!)

On 2 hard verifiable long-context benchmarks:
  - A. Hard MQAR-24 (T=512 train -> zero-shot OOD T=1024, 2048, 4096 [8x!])
  - B. Sparse-Trace Latent Python (50% of `#` traces HIDDEN -> forces genuine latent multi-line
       reasoning! Train 24L T=512 -> OOD 48L T=1024 & 96L T=2048!)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from rd_round1_deltanet import DeltaNetBlockV2, SparseLatentPythonDataset
from rsilab.data.synthetic import IGNORE_INDEX, MQARDataset
from rsilab.models.layers import RMSNorm, RotaryEmbedding, SwiGLU, apply_rotary_emb
from rsilab.models.micro_qwen4 import SemanticPKMMemory
from rsilab.utils import configure_torch_backends, console, resolve_device

OUT_PATH = Path("runs/rd_round2_arch.json")


class LoRALinearDelta(nn.Module):
    """Zero-init low-rank per-loop adapter (inspired by MoDr) for <1% param cost."""

    def __init__(self, d_in: int, d_out: int, rank: int = 16) -> None:
        super().__init__()
        self.down = nn.Linear(d_in, rank, bias=False)
        self.up = nn.Linear(rank, d_out, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class CrossMoDBlockV2(nn.Module):
    """Cross-MoD Attention + SwiGLU with optional AdaLN and Per-Loop LoRA-Relay."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        d_ff: int,
        num_lora_loops: int = 0,
        lora_rank: int = 16,
    ) -> None:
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

        self.use_lora = num_lora_loops > 0
        if self.use_lora:
            self.lora_q = nn.ModuleList([LoRALinearDelta(d_model, d_model, lora_rank) for _ in range(num_lora_loops)])
            self.lora_o = nn.ModuleList([LoRALinearDelta(d_model, d_model, lora_rank) for _ in range(num_lora_loops)])
            self.lora_ff = nn.ModuleList([LoRALinearDelta(d_model, d_model, lora_rank) for _ in range(num_lora_loops)])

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
        loop_idx: int = 0,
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
        q_lin = self.q_proj(q_in)
        if self.use_lora:
            q_lin = q_lin + self.lora_q[min(loop_idx, len(self.lora_q) - 1)](q_in)
        q = self.q_norm(q_lin.view(b, tq, self.n_head, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(kv_in).view(b, tk, self.n_head, self.head_dim)).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, tk, self.n_head, self.head_dim).transpose(1, 2)

        q, _ = apply_rotary_emb(q, q, cos_q, sin_q)
        _, k = apply_rotary_emb(k, k, cos_kv, sin_kv)

        if q_positions is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            kv_pos = torch.arange(tk, device=h_q.device).view(1, 1, 1, tk)
            q_pos = q_positions.view(b, 1, tq, 1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=(kv_pos <= q_pos))

        out_flat = out.transpose(1, 2).contiguous().view(b, tq, c)
        out_proj = self.o_proj(out_flat)
        if self.use_lora:
            out_proj = out_proj + self.lora_o[min(loop_idx, len(self.lora_o) - 1)](out_flat)
        h_q = h_q + (gate1 * out_proj if gate1 is not None else out_proj)

        if adaln is not None:
            ff_in = self.norm2(h_q) * (1.0 + s2) + b2
            ff_out = self.ffn(ff_in)
            if self.use_lora:
                ff_out = ff_out + self.lora_ff[min(loop_idx, len(self.lora_ff) - 1)](ff_in)
            h_q = h_q + (1.0 + g2) * ff_out
        else:
            ff_in = self.norm2(h_q)
            ff_out = self.ffn(ff_in)
            if self.use_lora:
                ff_out = ff_out + self.lora_ff[min(loop_idx, len(self.lora_ff) - 1)](ff_in)
            h_q = h_q + ff_out
        return h_q


@dataclass
class R2Spec:
    vocab_size: int
    d_model: int = 256
    n_head: int = 4  # head_dim = 64!
    d_ff: int = 688
    max_seq_len: int = 4096
    rope_theta: float = 100000.0


class Round2Model(nn.Module):
    def __init__(self, arch: str, spec: R2Spec) -> None:
        super().__init__()
        self.arch = arch
        self.spec = spec
        self.tok_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.rope = RotaryEmbedding(spec.d_model // spec.n_head, spec.max_seq_len, theta=spec.rope_theta)
        self.final_norm = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)

        if arch == "qwen4_hybrid_8L":
            self.blocks = nn.ModuleList([
                DeltaNetBlockV2(
                    spec.d_model, spec.n_head, spec.d_ff,
                    use_attention=((i + 1) % 4 == 0),
                    kernel_mode="householder",
                )
                for i in range(8)
            ])
        elif arch == "ram_cpu_v1":
            self.ram_pre = nn.ModuleList([
                DeltaNetBlockV2(spec.d_model, spec.n_head, spec.d_ff, use_attention=False, kernel_mode="householder")
                for _ in range(4)
            ])
            self.ram_post = nn.ModuleList()
            self.cpu_block = CrossMoDBlockV2(spec.d_model, spec.n_head, spec.d_ff)
            self.routers = nn.ModuleList([nn.Linear(spec.d_model, 1) for _ in range(2)])
            self.step_emb = nn.Embedding(3, spec.d_model)
            nn.init.zeros_(self.step_emb.weight)
            self.loop_mod = nn.Parameter(torch.zeros(3, 6, spec.d_model))
            self.ram_gate = nn.Parameter(torch.full((3,), 0.15))
            self.coda = CrossMoDBlockV2(spec.d_model, spec.n_head, spec.d_ff)
        elif arch in ("sandwich_ram_cpu", "sandwich_lora_pkm"):
            use_lora = arch == "sandwich_lora_pkm"
            # Bi-directional Sandwich: 2x RAM -> Cross-MoD CPU (3 loops) -> 2x RAM -> Coda
            self.ram_pre = nn.ModuleList([
                DeltaNetBlockV2(spec.d_model, spec.n_head, spec.d_ff, use_attention=False, kernel_mode="householder")
                for _ in range(2)
            ])
            self.ram_post = nn.ModuleList([
                DeltaNetBlockV2(spec.d_model, spec.n_head, spec.d_ff, use_attention=False, kernel_mode="householder")
                for _ in range(2)
            ])
            self.cpu_block = CrossMoDBlockV2(
                spec.d_model, spec.n_head, spec.d_ff,
                num_lora_loops=3 if use_lora else 0, lora_rank=16,
            )
            self.routers = nn.ModuleList([nn.Linear(spec.d_model, 1) for _ in range(2)])
            self.step_emb = nn.Embedding(3, spec.d_model)
            nn.init.zeros_(self.step_emb.weight)
            self.loop_mod = nn.Parameter(torch.zeros(3, 6, spec.d_model))
            self.ram_gate = nn.Parameter(torch.full((3,), 0.15))
            self.coda = CrossMoDBlockV2(spec.d_model, spec.n_head, spec.d_ff)
            if use_lora:
                # Compact Semantic PKM (64^2 = 4096 slots, d_mem=128) queried on EVERY loop!
                self.pkm = SemanticPKMMemory(
                    d_model=spec.d_model, n_keys=64, k_dim=64, d_mem=128, n_heads=4, top_k=16
                )
        elif arch == "sandwich_deep_ttc":
            # Sandwich + Universal Test-Time Compute + Deep Loop Supervision!
            self.ram_pre = nn.ModuleList([
                DeltaNetBlockV2(spec.d_model, spec.n_head, spec.d_ff, use_attention=False, kernel_mode="householder")
                for _ in range(2)
            ])
            self.ram_post = nn.ModuleList([
                DeltaNetBlockV2(spec.d_model, spec.n_head, spec.d_ff, use_attention=False, kernel_mode="householder")
                for _ in range(2)
            ])
            self.cpu_block = CrossMoDBlockV2(spec.d_model, spec.n_head, spec.d_ff)
            self.router_shared = nn.Linear(spec.d_model, 1)
            self.ram_gate = nn.Parameter(torch.tensor(0.20))
            self.loop_norm = RMSNorm(spec.d_model)
            self.coda = CrossMoDBlockV2(spec.d_model, spec.n_head, spec.d_ff)
        else:
            raise ValueError(arch)

        self.lm_head.weight = self.tok_emb.weight

    def count_active_params(self) -> int:
        pkm_p = sum(p.numel() for p in self.pkm.parameters()) if hasattr(self, "pkm") else 0
        return sum(p.numel() for p in self.parameters()) - pkm_p

    def _run_readout(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        for blk in self.ram_post:
            h = blk(h, cos, sin)
        h = self.coda(h, h, cos, sin, cos, sin, q_positions=None)
        return self.lm_head(self.final_norm(h))

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int | None = None,
        return_aux_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        _, t = x.shape
        h = self.tok_emb(x)
        cos, sin = self.rope(t, h.dtype)

        if self.arch == "qwen4_hybrid_8L":
            for blk in self.blocks:
                h = blk(h, cos, sin)
            return self.lm_head(self.final_norm(h))

        # Pre-RAM
        for blk in self.ram_pre:
            h = blk(h, cos, sin)
        h_ram = h

        if self.arch in ("ram_cpu_v1", "sandwich_ram_cpu", "sandwich_lora_pkm"):
            caps = [1.0, 0.5, 0.25]
            for k, cap in enumerate(caps):
                mod = self.loop_mod[k].to(h.dtype)
                if k == 0:
                    h = self.cpu_block(h, h, cos, sin, cos, sin, q_positions=None, adaln=mod, loop_idx=k)
                    if hasattr(self, "pkm"):
                        mem, _ = self.pkm(h)
                        h = h + mem
                else:
                    t_cap = max(1, int(round(t * cap)))
                    r = self.routers[k - 1](h).squeeze(-1)
                    _, idx = torch.topk(r, k=t_cap, dim=1, sorted=False)
                    idx, _ = torch.sort(idx, dim=1)
                    w = torch.sigmoid(torch.gather(r, 1, idx)).unsqueeze(-1).to(h.dtype)
                    idx_e = idx.unsqueeze(-1).expand(-1, -1, self.spec.d_model)
                    h_sub = torch.gather(h, 1, idx_e)
                    ram_sub = torch.gather(h_ram, 1, idx_e)
                    cos_s = cos[0, 0][idx].unsqueeze(1)
                    sin_s = sin[0, 0][idx].unsqueeze(1)
                    hw = h_sub + self.ram_gate[k].to(h.dtype) * ram_sub + self.step_emb.weight[k].to(h.dtype)
                    hw = self.cpu_block(hw, h, cos_s, sin_s, cos, sin, q_positions=idx, adaln=mod, loop_idx=k)
                    if hasattr(self, "pkm"):
                        mem_s, _ = self.pkm(hw)
                        hw = hw + mem_s
                    h = h.scatter_add(1, idx_e, w * (hw - h_sub))

            return self._run_readout(h, cos, sin)

        # sandwich_deep_ttc
        k_loops = num_loops if num_loops is not None else 3
        aux_logits: list[torch.Tensor] = []
        for k in range(k_loops):
            if k == 0:
                h = self.cpu_block(h, h, cos, sin, cos, sin, q_positions=None)
            else:
                cap = 0.5 if k == 1 else 0.35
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
            if return_aux_logits and k < k_loops - 1:
                aux_logits.append(self.lm_head(self.final_norm(h)))

        final_logits = self._run_readout(h, cos, sin)
        if return_aux_logits:
            return final_logits, aux_logits
        return final_logits


def train_r2(
    arch: str,
    spec: R2Spec,
    train_ds: Dataset,
    device: torch.device,
    steps: int,
    batch_size: int = 32,
    lr: float = 1.5e-3,
) -> tuple[Round2Model, float, float]:
    torch.manual_seed(42)
    model = Round2Model(arch, spec).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    it = iter(loader)
    t0 = time.perf_counter()
    model.train()
    warmup = min(60, steps // 10)
    last_loss = 0.0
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

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if arch == "sandwich_deep_ttc":
                k_l = int(torch.randint(2, 5, (1,)).item())
                logits, aux = model(x, num_loops=k_l, return_aux_logits=True)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE_INDEX)
                if aux:
                    aux_loss = sum(
                        F.cross_entropy(a.reshape(-1, a.size(-1)), y.reshape(-1), ignore_index=IGNORE_INDEX)
                        for a in aux
                    ) / len(aux)
                    loss = 0.85 * loss + 0.15 * aux_loss
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE_INDEX)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
    return model, time.perf_counter() - t0, last_loss


@torch.no_grad()
def eval_r2(model: Round2Model, ds: Dataset, device: torch.device, batch_size: int = 32, num_loops: int | None = None) -> float:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    corr, tot = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x, num_loops=num_loops)
        mask = y != IGNORE_INDEX
        corr += int((logits.argmax(dim=-1)[mask] == y[mask]).sum().item())
        tot += int(mask.sum().item())
    return 100.0 * corr / max(1, tot)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    configure_torch_backends(True)
    dev = resolve_device("auto")
    report: dict[str, Any] = {"mqar24_512_to_4096": {}, "sparse_python_50pct": {}}

    mqar_steps = 10 if args.smoke else 700
    py_steps = 10 if args.smoke else 1000
    n_ev = 32 if args.smoke else 256
    n_ev_long = 16 if args.smoke else 128

    arches = ["qwen4_hybrid_8L", "ram_cpu_v1", "sandwich_ram_cpu", "sandwich_lora_pkm", "sandwich_deep_ttc"]

    # A. Hard MQAR-24 (T=512 -> 1024 -> 2048 -> 4096 [8x OOD!])
    console.rule("[bold cyan]Round 2A — MQAR-24 Exact Recall (T=512 -> 1024 / 2048 / 4096 [8x OOD])[/bold cyan]")
    mqar_spec = R2Spec(vocab_size=256, d_model=256, n_head=4, d_ff=688, max_seq_len=4096)
    mqar_train = MQARDataset(num_samples=60_000, seq_len=512, vocab_size=256, num_kv_pairs=24, seed=201)
    mv512 = MQARDataset(num_samples=n_ev, seq_len=512, vocab_size=256, num_kv_pairs=24, seed=9201)
    mv1024 = MQARDataset(num_samples=n_ev, seq_len=1024, vocab_size=256, num_kv_pairs=24, seed=9202)
    mv2048 = MQARDataset(num_samples=n_ev_long, seq_len=2048, vocab_size=256, num_kv_pairs=24, seed=9203)
    mv4096 = MQARDataset(num_samples=n_ev_long // 2, seq_len=4096, vocab_size=256, num_kv_pairs=24, seed=9204)

    for arch in arches:
        m, dt, fl = train_r2(arch, mqar_spec, mqar_train, dev.device, steps=mqar_steps, batch_size=32, lr=1.5e-3)
        a512 = eval_r2(m, mv512, dev.device, 32)
        a1024 = eval_r2(m, mv1024, dev.device, 16)
        a2048 = eval_r2(m, mv2048, dev.device, 8)
        a4096 = eval_r2(m, mv4096, dev.device, 4)
        report["mqar24_512_to_4096"][arch] = {
            "active_params": m.count_active_params(), "train_s": round(dt, 1), "loss": round(fl, 4),
            "T512": round(a512, 2), "T1024": round(a1024, 2), "T2048": round(a2048, 2), "T4096": round(a4096, 2),
        }
        console.print(
            f"[bold]{arch:18s}[/bold] ({m.count_active_params()/1e6:.2f}M, {dt:5.1f}s) | "
            f"T512: [green]{a512:6.2f}%[/green] | T1024: [yellow]{a1024:6.2f}%[/yellow] | "
            f"T2048: [cyan]{a2048:6.2f}%[/cyan] | T4096(8x): [magenta]{a4096:6.2f}%[/magenta]"
        )
        del m
        torch.cuda.empty_cache()

    # B. Sparse-Trace Latent Mini-Python (50% hidden traces, 24L T=512 -> 48L T=1024 -> 96L T=2048)
    console.rule("[bold cyan]Round 2B — Sparse-Trace Latent Python (50% hidden: 24L -> 48L -> 96L OOD)[/bold cyan]")
    py_spec = R2Spec(vocab_size=len(SparseLatentPythonDataset.VOCAB), d_model=256, n_head=4, d_ff=688, max_seq_len=2048)
    py_train = SparseLatentPythonDataset(num_samples=80_000, seq_len=512, n_lines=24, hide_prob=0.5, eval_final_only=False, seed=401)
    pv24_tr = SparseLatentPythonDataset(num_samples=n_ev, seq_len=512, n_lines=24, hide_prob=0.5, eval_final_only=False, seed=7301)
    pv24_fn = SparseLatentPythonDataset(num_samples=n_ev, seq_len=512, n_lines=24, hide_prob=0.5, eval_final_only=True, seed=7301)
    pv48_fn = SparseLatentPythonDataset(num_samples=n_ev_long, seq_len=1024, n_lines=48, hide_prob=0.5, eval_final_only=True, seed=7302)
    pv96_fn = SparseLatentPythonDataset(num_samples=n_ev_long, seq_len=2048, n_lines=96, hide_prob=0.5, eval_final_only=True, seed=7303)

    for arch in arches:
        m, dt, fl = train_r2(arch, py_spec, py_train, dev.device, steps=py_steps, batch_size=32, lr=1.5e-3)
        if arch != "sandwich_deep_ttc":
            t24 = eval_r2(m, pv24_tr, dev.device, 32)
            f24 = eval_r2(m, pv24_fn, dev.device, 32)
            f48 = eval_r2(m, pv48_fn, dev.device, 16)
            f96 = eval_r2(m, pv96_fn, dev.device, 8)
            report["sparse_python_50pct"][arch] = {
                "active_params": m.count_active_params(), "train_s": round(dt, 1), "loss": round(fl, 4),
                "L24_tr": round(t24, 2), "L24_fn": round(f24, 2), "L48_fn": round(f48, 2), "L96_fn": round(f96, 2),
            }
            console.print(
                f"[bold]{arch:18s}[/bold] ({m.count_active_params()/1e6:.2f}M, {dt:5.1f}s) | "
                f"24L tr/fn: [green]{t24:5.1f}%/{f24:5.1f}%[/green] | "
                f"48L fn: [yellow]{f48:5.1f}%[/yellow] | 96L fn: [cyan]{f96:5.1f}%[/cyan]"
            )
        else:
            res: dict[str, Any] = {"active_params": m.count_active_params(), "train_s": round(dt, 1), "loss": round(fl, 4), "by_loops": {}}
            for kt in [2, 3, 5, 7]:
                t24 = eval_r2(m, pv24_tr, dev.device, 32, num_loops=kt)
                f24 = eval_r2(m, pv24_fn, dev.device, 32, num_loops=kt)
                f48 = eval_r2(m, pv48_fn, dev.device, 16, num_loops=kt)
                f96 = eval_r2(m, pv96_fn, dev.device, 8, num_loops=kt)
                res["by_loops"][f"K={kt}"] = {"L24_tr": round(t24, 2), "L24_fn": round(f24, 2), "L48_fn": round(f48, 2), "L96_fn": round(f96, 2)}
                console.print(
                    f"[bold]{arch} (K={kt})[/bold] ({m.count_active_params()/1e6:.2f}M, {dt:5.1f}s) | "
                    f"24L tr/fn: [green]{t24:5.1f}%/{f24:5.1f}%[/green] | "
                    f"48L fn: [yellow]{f48:5.1f}%[/yellow] | 96L fn: [cyan]{f96:5.1f}%[/cyan]"
                )
            report["sparse_python_50pct"][arch] = res
        del m
        torch.cuda.empty_cache()

    if not args.smoke:
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"\n[bold green]Saved Round 2 results to {OUT_PATH}[/bold green]")
    else:
        console.print("\n[bold green]Round 2 smoke test passed![/bold green]")


if __name__ == "__main__":
    main()
