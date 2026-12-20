#!/usr/bin/env python3
"""Comprehensive post-mortem evaluation of our flagship Palier L 203M model (`micro_qwen4_ram_cpu`).

Measures:
  1. Per-domain held-out val_loss, PPL, BPB, and exact token accuracy on:
     - val_web.bin    (pure FineWeb-Edu — apples-to-apples vs GPT-2 / SmolLM!)
     - val_cosmo.bin  (Cosmopedia v2 textbooks)
     - val_python.bin (CodeParrot Python)
     - val_math.bin   (FineMath-4plus)
  2. Zero-shot Long-Context Extrapolation (T = 512, 1024 [train], 2048 [2x], 4096 [4x!])
     on both Web prose and Python code.
  3. 65,536-slot Multi-Hop Semantic PKM utilization & health.
  4. Cross-MoD Router analysis (which Web & Python tokens trigger Loop 3 vs Loop 1).
  5. Qualitative generations across Science, Math, and Python (with mild repetition penalty).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from rsilab.config import ExperimentConfig
from rsilab.models import build_model
from rsilab.utils import configure_torch_backends, console, resolve_device

RUN_DIR = Path("runs/palier_L/20261219_225502_palier_L_ram_cpu_202m_muon_wsd_mtp")
DATA_DIR = Path("data/mix-2.5b-edu-code")
OUT_PATH = RUN_DIR / "palier_l_analysis.json"


def _bytes_per_token(arr: np.ndarray, enc: tiktoken.Encoding, sample_n: int = 50_000) -> float:
    sample = arr[: min(sample_n, len(arr))].tolist()
    txt = enc.decode(sample)
    return len(txt.encode("utf-8")) / max(1, len(sample))


@torch.no_grad()
def eval_shard(
    model: torch.nn.Module,
    tokens: np.ndarray,
    device: torch.device,
    seq_len: int = 1024,
    n_seqs: int = 48,
) -> dict[str, float]:
    losses = []
    correct = 0
    total = 0
    for i in range(n_seqs):
        st = i * seq_len
        if st + seq_len + 1 > len(tokens):
            break
        chunk = torch.from_numpy(np.asarray(tokens[st : st + seq_len + 1], dtype=np.int64)).unsqueeze(0).to(device)
        x, y = chunk[:, :-1], chunk[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x, targets=y)
        losses.append(float(out.loss.item()))
        if out.logits is not None:
            preds = out.logits.argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += int(y.numel())
    mean_l = sum(losses) / max(1, len(losses))
    return {
        "loss": round(mean_l, 4),
        "ppl": round(math.exp(min(mean_l, 20.0)), 2),
        "acc_pct": round(100.0 * correct / max(1, total), 2),
    }


@torch.no_grad()
def inspect_pkm_and_router(
    model: torch.nn.Module,
    tokens: np.ndarray,
    enc: tiktoken.Encoding,
    device: torch.device,
    n_seqs: int = 24,
    seq_len: int = 1024,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pkm = model.pkm
    slot_counts = torch.zeros(pkm.num_slots, dtype=torch.long)
    gates: list[float] = []
    entropies: list[float] = []

    tok_tot: Counter[int] = Counter()
    tok_l2: Counter[int] = Counter()
    tok_l3: Counter[int] = Counter()

    for i in range(n_seqs):
        st = i * seq_len
        arr = np.asarray(tokens[st : st + seq_len], dtype=np.int64)
        x = torch.from_numpy(arr).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model.tok_emb(x)
            cos_f, sin_f = model.rope(seq_len, h.dtype)
            for blk in model.ram_blocks:
                h = blk(h, cos_f, sin_f)
            h_ram = h

            # Loop 0 (100%)
            h = model.cpu_block(h, h, cos_f, sin_f, cos_f, sin_f, q_positions=None, adaln=model.loop_mod[0].to(h.dtype), loop_idx=0)

            # Inspect PKM at Loop 0
            bt = seq_len
            q = pkm.q_norm(pkm.q_proj(h).view(bt, pkm.n_heads, pkm.k_dim))
            q1, q2 = q.chunk(2, dim=-1)
            s1 = torch.einsum("bhd,hkd->bhk", q1, pkm.sub_keys[:, 0].to(q.dtype))
            s2 = torch.einsum("bhd,hkd->bhk", q2, pkm.sub_keys[:, 1].to(q.dtype))
            cand = min(pkm.top_k, pkm.n_keys)
            top_s1, idx1 = torch.topk(s1, k=cand, dim=-1)
            top_s2, idx2 = torch.topk(s2, k=cand, dim=-1)
            comb_s = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).reshape(bt, pkm.n_heads, -1)
            comb_i = (idx1.unsqueeze(-1) * pkm.n_keys + idx2.unsqueeze(-2)).reshape(bt, pkm.n_heads, -1)
            best_s, best_p = torch.topk(comb_s, k=pkm.top_k, dim=-1)
            best_i = torch.gather(comb_i, dim=-1, index=best_p)
            w = F.softmax(best_s.float(), dim=-1)
            entropies.append(float(-(w * w.clamp_min(1e-8).log()).sum(dim=-1).mean().item()))
            flat_i = best_i.reshape(-1).cpu()
            slot_counts.scatter_add_(0, flat_i, torch.ones_like(flat_i))

            mem0, g0 = pkm(h)
            gates.append(float(g0.item()))
            h = h + mem0

            # Loop 1 router (top 50%)
            r1 = model.mod_routers[0](h).squeeze(-1)
            k1 = max(1, int(round(seq_len * model.capacity_schedule[1])))
            _, top1 = torch.topk(r1, k=k1, dim=1, sorted=False)
            top1, _ = torch.sort(top1, dim=1)
            in_l2 = set(top1[0].cpu().tolist())
            w1 = torch.sigmoid(torch.gather(r1, 1, top1)).unsqueeze(-1).to(h.dtype)
            idx_e1 = top1.unsqueeze(-1).expand(-1, -1, model.cfg.d_model)
            h_s1 = torch.gather(h, 1, idx_e1)
            ram_s1 = torch.gather(h_ram, 1, idx_e1)
            cos1 = cos_f[0, 0][top1].unsqueeze(1)
            sin1 = sin_f[0, 0][top1].unsqueeze(1)
            hw1 = h_s1 + model.ram_gates[1].to(h.dtype) * ram_s1 + model.step_emb.weight[1].to(h.dtype)
            hw1 = model.cpu_block(hw1, h, cos1, sin1, cos_f, sin_f, q_positions=top1, adaln=model.loop_mod[1].to(h.dtype), loop_idx=1)
            m1, _ = pkm(hw1)
            hw1 = hw1 + m1
            h = h.scatter_add(1, idx_e1, w1 * (hw1 - h_s1))

            # Loop 2 router (top 25%)
            r2 = model.mod_routers[1](h).squeeze(-1)
            k2 = max(1, int(round(seq_len * model.capacity_schedule[2])))
            _, top2 = torch.topk(r2, k=k2, dim=1, sorted=False)
            in_l3 = set(top2[0].cpu().tolist())

        for pos, tid in enumerate(arr.tolist()):
            tok_tot[tid] += 1
            if pos in in_l2:
                tok_l2[tid] += 1
            if pos in in_l3:
                tok_l3[tid] += 1

    used = int((slot_counts > 0).sum().item())
    total_acc = int(slot_counts.sum().item())
    pkm_stats = {
        "unique_slots_used": used,
        "total_slots": pkm.num_slots,
        "coverage_pct": round(100.0 * used / pkm.num_slots, 2),
        "top10_traffic_pct": round(100.0 * float(slot_counts.topk(10).values.sum().item()) / max(1, total_acc), 2),
        "top100_traffic_pct": round(100.0 * float(slot_counts.topk(100).values.sum().item()) / max(1, total_acc), 2),
        "mean_gate": round(sum(gates) / len(gates), 3),
        "topk_entropy": round(sum(entropies) / len(entropies), 2),
        "max_entropy": round(math.log(pkm.top_k), 2),
    }

    rates = []
    for tid, cnt in tok_tot.items():
        if cnt >= 25:
            rates.append((round(100.0 * tok_l3[tid] / cnt, 1), round(100.0 * tok_l2[tid] / cnt, 1), cnt, enc.decode([tid])))
    rates.sort(reverse=True)
    router_stats = {
        "top_loop3": [(tok, r3, r2, cnt) for r3, r2, cnt, tok in rates[:10]],
        "bottom_loop3": [(tok, r3, r2, cnt) for r3, r2, cnt, tok in rates[-10:]],
    }
    return pkm_stats, router_stats


@torch.no_grad()
def generate_with_rep_penalty(
    model: torch.nn.Module,
    enc: tiktoken.Encoding,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_k: int = 40,
    rep_penalty: float = 1.12,
) -> str:
    ids = enc.encode_ordinary(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    torch.manual_seed(42)
    for _ in range(max_new_tokens):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x)
        logits = out.logits[:, -1, :].float()
        if rep_penalty > 1.0:
            recent = set(x[0, -64:].tolist())
            for tid in recent:
                if logits[0, tid] > 0:
                    logits[0, tid] /= rep_penalty
                else:
                    logits[0, tid] *= rep_penalty
        logits = logits / max(1e-5, temperature)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        if int(nxt.item()) == 50256:  # <|endoftext|>
            break
        x = torch.cat([x, nxt], dim=1)
    return enc.decode(x[0].tolist())


def main() -> None:
    configure_torch_backends(True)
    dev = resolve_device("auto")
    enc = tiktoken.get_encoding("gpt2")

    ckpt_p = RUN_DIR / "best.pt"
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    model = build_model(cfg.model)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(dev.device).eval()

    report: dict[str, Any] = {
        "checkpoint": str(ckpt_p),
        "step": ckpt.get("step"),
        "per_domain": {},
        "context_extrapolation": {},
        "pkm_health": {},
        "router": {},
        "generations": {},
    }

    # 1. Per-Domain Evaluation (T = 1024)
    console.rule("[bold cyan]1. Per-Domain Validation (T = 1024, held-out shards)[/bold cyan]")
    domains = [
        ("fineweb_edu", DATA_DIR / "val_web.bin"),
        ("cosmopedia_v2", DATA_DIR / "val_cosmo.bin"),
        ("codeparrot_python", DATA_DIR / "val_python.bin"),
        ("finemath_4plus", DATA_DIR / "val_math.bin"),
    ]
    for dname, dpath in domains:
        arr = np.memmap(dpath, dtype=np.uint16, mode="r")
        bpt = _bytes_per_token(arr, enc)
        res = eval_shard(model, arr, dev.device, seq_len=1024, n_seqs=48)
        bpb = round(res["loss"] / (math.log(2.0) * bpt), 3)
        res["bpb"] = bpb
        res["bytes_per_tok"] = round(bpt, 3)
        report["per_domain"][dname] = res
        console.print(
            f"  [bold]{dname:20s}[/bold] -> loss=[green]{res['loss']:.4f}[/green] | "
            f"PPL=[yellow]{res['ppl']:6.2f}[/yellow] | BPB=[cyan]{bpb:.3f}[/cyan] | acc={res['acc_pct']:.2f}%"
        )

    # 2. Zero-Shot Long-Context Extrapolation (T = 512 .. 4096 [4x!])
    console.rule("[bold cyan]2. Zero-Shot Long-Context Extrapolation (T = 512 -> 1024 -> 2048 -> 4096)[/bold cyan]")
    for dname, dpath in [("fineweb_edu", DATA_DIR / "val_web.bin"), ("codeparrot_python", DATA_DIR / "val_python.bin")]:
        arr = np.memmap(dpath, dtype=np.uint16, mode="r")
        ext = {}
        for t in (512, 1024, 2048, 4096):
            n_s = 24 if t <= 1024 else (12 if t == 2048 else 6)
            ext[f"T{t}"] = eval_shard(model, arr, dev.device, seq_len=t, n_seqs=n_s)
        report["context_extrapolation"][dname] = ext
        line = " | ".join(f"{k}: {v['loss']:.3f} (PPL {v['ppl']:.1f})" for k, v in ext.items())
        console.print(f"  [bold]{dname:20s}[/bold] -> {line}")

    # 3. PKM Health & Cross-MoD Router
    console.rule("[bold cyan]3. Semantic PKM (65,536 slots) & Cross-MoD Router Audit[/bold cyan]")
    for dname, dpath in [("fineweb_edu", DATA_DIR / "val_web.bin"), ("codeparrot_python", DATA_DIR / "val_python.bin")]:
        arr = np.memmap(dpath, dtype=np.uint16, mode="r")
        pkm_s, rtr_s = inspect_pkm_and_router(model, arr, enc, dev.device, n_seqs=24, seq_len=1024)
        report["pkm_health"][dname] = pkm_s
        report["router"][dname] = rtr_s
        console.print(
            f"  [yellow]PKM ({dname})[/yellow]: {pkm_s['unique_slots_used']:,}/{pkm_s['total_slots']:,} "
            f"({pkm_s['coverage_pct']}%) | top10={pkm_s['top10_traffic_pct']}% | "
            f"gate={pkm_s['mean_gate']} | entropy={pkm_s['topk_entropy']}/{pkm_s['max_entropy']}"
        )
        console.print(f"  [green]Router Top-L3 ({dname})[/green]: {rtr_s['top_loop3'][:8]}")

    # 4. Qualitative Generations (with mild rep_penalty=1.12)
    console.rule("[bold cyan]4. Post-Decay Generations (Palier L 203M, rep_penalty=1.12)[/bold cyan]")
    prompts = [
        "The discovery of DNA structure in 1953 revolutionized biology because",
        "To solve the quadratic equation x^2 - 5x + 6 = 0, we can factor it as",
        "In computer science, a hash table achieves O(1) average lookup time by",
        "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n",
        "def binary_search(arr, target):\n    \"\"\"Return index of target in sorted list arr, or -1.\"\"\"\n",
    ]
    for p in prompts:
        txt = generate_with_rep_penalty(model, enc, p, dev.device, max_new_tokens=90, temperature=0.7, top_k=40, rep_penalty=1.12)
        report["generations"][p] = txt
        console.print(f"\n[bold magenta]Prompt:[/bold magenta] {p.splitlines()[0]}")
        console.print(txt)

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\n[bold green]Saved full Palier L post-mortem to {OUT_PATH}[/bold green]")


if __name__ == "__main__":
    main()
