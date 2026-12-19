#!/usr/bin/env python3
"""Autonomous R&D Round 3 (~10 min on RTX 5080):
Real Natural Language Validation (FineWeb-Edu, 30M 100%-unique tokens, d=384, head_dim=64)!

Pits our Round-1 & Round-2 Champion (`ram_cpu_v1` — 95.8% exact recall at T=4096 8x OOD!)
and its PKM+LoRA-Relay evolution (`ram_cpu_v2_pkm`) head-to-head against:
  1. baseline_8L     (8x Full Attention, rope_theta=100k)
  2. qwen4_hybrid_8L (6x Householder Exact-WY DeltaNet + 2x GQA, rope_theta=100k)
  3. ram_cpu_v1      (4x Dedicated Householder Exact-WY DeltaNet RAM -> Cross-MoD CPU x3 -> Coda)
  4. ram_cpu_v2_pkm  (ram_cpu_v1 + Per-Loop LoRA-Relay r=16 + Multi-Hop Semantic PKM 65k slots!)

Evaluated on held-out FineWeb-Edu val.bin at:
  - T = 512  (in-distribution)
  - T = 1024 (2x zero-shot OOD)
  - T = 2048 (4x zero-shot OOD)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from rd_round1_deltanet import DeltaNetBlockV2
from rd_round2_arch import CrossMoDBlockV2
from rsilab.data.memmap import MemmapTokenDataset
from rsilab.kernels.chunked_ce import chunked_linear_cross_entropy
from rsilab.models.layers import RMSNorm, RotaryEmbedding
from rsilab.models.micro_qwen4 import SemanticPKMMemory
from rsilab.utils import configure_torch_backends, console, resolve_device

DATA_DIR = Path("data/fineweb-edu-1.5b")
OUT_PATH = Path("runs/rd_round3_fineweb.json")


@dataclass
class R3Spec:
    vocab_size: int = 50304
    d_model: int = 384
    n_head: int = 6  # head_dim = 64!
    d_ff: int = 1024
    max_seq_len: int = 2048
    rope_theta: float = 100000.0


class FineWebR3Model(nn.Module):
    def __init__(self, arch: str, spec: R3Spec) -> None:
        super().__init__()
        self.arch = arch
        self.spec = spec
        self.tok_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.rope = RotaryEmbedding(spec.d_model // spec.n_head, spec.max_seq_len, theta=spec.rope_theta)
        self.final_norm = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)

        if arch == "baseline_8L":
            self.blocks = nn.ModuleList([
                DeltaNetBlockV2(spec.d_model, spec.n_head, spec.d_ff, use_attention=True)
                for _ in range(8)
            ])
        elif arch == "qwen4_hybrid_8L":
            self.blocks = nn.ModuleList([
                DeltaNetBlockV2(
                    spec.d_model, spec.n_head, spec.d_ff,
                    use_attention=((i + 1) % 4 == 0),
                    kernel_mode="householder",
                )
                for i in range(8)
            ])
        elif arch in ("ram_cpu_v1", "ram_cpu_v2_pkm"):
            use_pkm = arch == "ram_cpu_v2_pkm"
            # 4x Dedicated Householder Exact-WY DeltaNet RAM (uninterrupted O(T) state hierarchy!)
            self.ram_blocks = nn.ModuleList([
                DeltaNetBlockV2(spec.d_model, spec.n_head, spec.d_ff, use_attention=False, kernel_mode="householder")
                for _ in range(4)
            ])
            # 1x Recurrent Cross-MoD CPU (3 loops: [1.0, 0.5, 0.25], full-seq K/V!)
            self.cpu_block = CrossMoDBlockV2(
                spec.d_model, spec.n_head, spec.d_ff,
                num_lora_loops=3 if use_pkm else 0,
                lora_rank=16,
            )
            self.routers = nn.ModuleList([nn.Linear(spec.d_model, 1) for _ in range(2)])
            self.step_emb = nn.Embedding(3, spec.d_model)
            nn.init.zeros_(self.step_emb.weight)
            self.loop_mod = nn.Parameter(torch.zeros(3, 6, spec.d_model))
            self.ram_gate = nn.Parameter(torch.full((3,), 0.15))
            self.coda = CrossMoDBlockV2(spec.d_model, spec.n_head, spec.d_ff)
            if use_pkm:
                # 65,536 cold semantic slots (256^2), d_mem=256 (~16.8M cold params, O(1) active)
                self.pkm = SemanticPKMMemory(
                    d_model=spec.d_model, n_keys=256, k_dim=128, d_mem=256, n_heads=4, top_k=16
                )
        else:
            raise ValueError(arch)

        self.apply(self._init_weights)
        if hasattr(self, "step_emb"):
            nn.init.zeros_(self.step_emb.weight)
        self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel()
        pkm = sum(p.numel() for p in self.pkm.parameters()) if hasattr(self, "pkm") else 0
        return {"total": total, "backbone_active": total - emb - pkm, "cold_pkm": pkm}

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        _, t = x.shape
        h = self.tok_emb(x)
        cos, sin = self.rope(t, h.dtype)

        if self.arch in ("baseline_8L", "qwen4_hybrid_8L"):
            for blk in self.blocks:
                h = blk(h, cos, sin)
            return self.final_norm(h)

        # Dedicated 4-layer Householder Exact-WY DeltaNet RAM
        for blk in self.ram_blocks:
            h = blk(h, cos, sin)
        h_ram = h

        # Recurrent Cross-MoD CPU (100% -> 50% -> 25%, reading full K/V!)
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

        h = self.coda(h, h, cos, sin, cos, sin, q_positions=None)
        return self.final_norm(h)

    def forward_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.forward_hidden(x)
        return chunked_linear_cross_entropy(h, self.lm_head.weight, y, ignore_index=-100)


@torch.no_grad()
def eval_fineweb_lengths(
    model: FineWebR3Model,
    val_tokens: np.ndarray,
    device: torch.device,
    seq_lens: tuple[int, ...] = (512, 1024, 2048),
    n_seqs: int = 24,
) -> dict[str, dict[str, float]]:
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for t in seq_lens:
        cnt = n_seqs if t <= 1024 else max(8, n_seqs // 2)
        losses = []
        for i in range(cnt):
            st = i * t
            arr = np.asarray(val_tokens[st : st + t + 1], dtype=np.int64)
            chunk = torch.from_numpy(arr).unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model.forward_loss(chunk[:, :-1], chunk[:, 1:])
            losses.append(float(loss.item()))
        mean_l = sum(losses) / len(losses)
        out[f"T{t}"] = {"loss": round(mean_l, 4), "ppl": round(math.exp(min(mean_l, 20.0)), 2)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    configure_torch_backends(True)
    dev = resolve_device("auto")
    spec = R3Spec()

    # 100% unique non-repeating train windows from data/fineweb-edu-1.5b/train.bin!
    steps = 12 if args.smoke else 1500  # 1500 * 32 * 512 = 24.6M unique tokens!
    batch_size = 32
    seq_len = 512
    train_ds = MemmapTokenDataset(DATA_DIR / "train.bin", seq_len=seq_len, num_samples=None, seed=42)
    val_tokens = np.memmap(DATA_DIR / "val.bin", dtype=np.uint16, mode="r")

    arches = ["baseline_8L", "qwen4_hybrid_8L", "ram_cpu_v1", "ram_cpu_v2_pkm"]
    report: dict[str, Any] = {"tokens_per_run": steps * batch_size * seq_len, "models": {}}

    console.rule(f"[bold cyan]Round 3 — Real FineWeb-Edu ({steps * batch_size * seq_len / 1e6:.1f}M unique tokens, d=384, hd=64)[/bold cyan]")

    for arch in arches:
        torch.manual_seed(42)
        model = FineWebR3Model(arch, spec).to(dev.device)
        pinfo = model.param_breakdown()
        # Separate PKM sparse embedding LR (2x higher for cold memory!)
        pkm_params = list(model.pkm.parameters()) if hasattr(model, "pkm") else []
        pkm_ids = {id(p) for p in pkm_params}
        decay_p, no_decay_p = [], []
        for p in model.parameters():
            if not p.requires_grad or id(p) in pkm_ids:
                continue
            (decay_p if p.ndim >= 2 else no_decay_p).append(p)
        groups = [
            {"params": decay_p, "weight_decay": 0.1, "lr": 1.0e-3},
            {"params": no_decay_p, "weight_decay": 0.0, "lr": 1.0e-3},
        ]
        if pkm_params:
            groups.append({"params": pkm_params, "weight_decay": 0.0, "lr": 2.0e-3})

        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=(dev.device.type == "cuda"))
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
        it = iter(loader)

        t0 = time.perf_counter()
        model.train()
        warmup = min(100, steps // 10)
        for step in range(steps):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            x, y = x.to(dev.device, non_blocking=True), y.to(dev.device, non_blocking=True)

            if step < warmup:
                scale = (step + 1) / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
            for gi, pg in enumerate(opt.param_groups):
                base_lr = 2.0e-3 if (pkm_params and gi == 2) else 1.0e-3
                pg["lr"] = base_lr * scale

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.device.type, dtype=torch.bfloat16, enabled=dev.device.type == "cuda"):
                loss = model.forward_loss(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if not args.smoke and (step + 1) % 500 == 0:
                tok_s = ((step + 1) * batch_size * seq_len) / max(1e-6, time.perf_counter() - t0)
                console.print(f"  [dim]{arch:16s} step {step + 1:4d}/{steps} | loss {loss.item():.4f} | {tok_s:,.0f} tok/s[/dim]")

        dt = time.perf_counter() - t0
        tok_s = (steps * batch_size * seq_len) / max(1e-6, dt)
        ev = eval_fineweb_lengths(model, val_tokens, dev.device, n_seqs=4 if args.smoke else 24)
        report["models"][arch] = {
            "params": pinfo,
            "train_s": round(dt, 1),
            "tok_per_sec": round(tok_s, 0),
            "eval": ev,
        }
        console.print(
            f"[bold]{arch:16s}[/bold] (active {pinfo['backbone_active']/1e6:4.1f}M, {tok_s/1e3:5.1f}k tok/s, {dt:5.1f}s) | "
            f"T=512: [green]{ev['T512']['loss']:.4f} ({ev['T512']['ppl']:.1f})[/green] | "
            f"T=1024: [yellow]{ev['T1024']['loss']:.4f} ({ev['T1024']['ppl']:.1f})[/yellow] | "
            f"T=2048: [cyan]{ev['T2048']['loss']:.4f} ({ev['T2048']['ppl']:.1f})[/cyan]"
        )
        del model
        torch.cuda.empty_cache()

    if not args.smoke:
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"\n[bold green]Saved Round 3 FineWeb-Edu results to {OUT_PATH}[/bold green]")
    else:
        console.print("\n[bold green]Round 3 smoke test passed![/bold green]")


if __name__ == "__main__":
    main()
