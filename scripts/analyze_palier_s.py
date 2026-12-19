#!/usr/bin/env python3
"""Deep post-mortem analysis of all 4 completed Palier S models:
1. Final 4-way leaderboard + iso-FLOPs comparison.
2. MoD Adaptive Router inspection (which tokens trigger 1 vs 2 vs 3 loops in S4).
3. PKM vs Engram cold memory slot utilization & gate health (diagnosing why Engram edged PKM).
4. Context-length extrapolation test (T = 256, 512, 1024, 2048) on held-out val.bin.
5. Side-by-side text generation across all 4 models.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from rsilab.config import ExperimentConfig
from rsilab.models import build_model
from rsilab.utils import configure_torch_backends, console, resolve_device

RUNS_ROOT = Path("runs/scaling_ladder")
VAL_BIN = Path("data/fineweb-edu-1.5b/val.bin")


def load_model_from_dir(run_dir: Path, device: torch.device):
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    model = build_model(cfg.model)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def eval_context_lengths(model, val_tokens: np.ndarray, device: torch.device, seq_lens=(256, 512, 1024, 2048)):
    results = {}
    for t in seq_lens:
        n_seqs = 8 if t <= 1024 else 4
        losses = []
        for i in range(n_seqs):
            start = i * t
            chunk = torch.from_numpy(np.asarray(val_tokens[start : start + t + 1], dtype=np.int64)).unsqueeze(0).to(device)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x, targets=y)
            losses.append(float(out.loss.item()))
        mean_l = sum(losses) / len(losses)
        results[t] = {"loss": mean_l, "ppl": math.exp(min(mean_l, 20.0))}
    return results


@torch.no_grad()
def inspect_pkm_utilization(model, val_tokens: np.ndarray, device: torch.device, n_batches: int = 32, batch_size: int = 8, seq_len: int = 512):
    """Measure how many unique PKM slots out of 65,536 are actually used + gate statistics."""
    pkm = model.pkm
    slot_counts = torch.zeros(pkm.num_slots, dtype=torch.long)
    gates = []
    entropies = []

    for b_idx in range(n_batches):
        chunks = []
        for j in range(batch_size):
            st = (b_idx * batch_size + j) * seq_len
            chunks.append(np.asarray(val_tokens[st : st + seq_len], dtype=np.int64))
        x = torch.from_numpy(np.stack(chunks)).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = model.tok_emb(x)
            cos, sin = model.rope(seq_len, h.dtype)
            if hasattr(model, "blocks"):
                for idx, blk in enumerate(model.blocks):
                    h = blk(h, cos, sin)
                    if idx == model.mem_layer:
                        break
            else:
                h = model.prelude(h, cos, sin)
                for b_i, blk in enumerate(model.core):
                    h = blk(h, cos, sin, adaln=model.loop_mod[0, b_i].to(h.dtype))

            # Inspect PKM routing directly
            b, t, _ = h.shape
            bt = b * t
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
            ent = -(w * w.clamp_min(1e-8).log()).sum(dim=-1).mean().item()
            entropies.append(ent)

            _, gate = pkm(h)
            gates.append(float(gate.item()))

        flat_idx = best_i.reshape(-1).cpu()
        slot_counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx))

    used = int((slot_counts > 0).sum().item())
    total_accesses = int(slot_counts.sum().item())
    top10_share = float(slot_counts.topk(10).values.sum().item()) / max(1, total_accesses)
    top100_share = float(slot_counts.topk(100).values.sum().item()) / max(1, total_accesses)
    return {
        "unique_slots_used": used,
        "total_slots": pkm.num_slots,
        "coverage_pct": 100.0 * used / pkm.num_slots,
        "top10_slots_traffic_pct": 100.0 * top10_share,
        "top100_slots_traffic_pct": 100.0 * top100_share,
        "mean_gate": sum(gates) / len(gates),
        "mean_topk_entropy": sum(entropies) / len(entropies),
        "max_possible_entropy": math.log(pkm.top_k),
    }


@torch.no_grad()
def inspect_mod_router(model, val_tokens: np.ndarray, enc, device: torch.device, n_seqs: int = 32, seq_len: int = 512):
    """Analyze which tokens S4's MoD router sends to Loop 2 (top 50%) and Loop 3 (top 25%)."""
    tok_total = Counter()
    tok_loop2 = Counter()
    tok_loop3 = Counter()
    sample_annotated = []

    for i in range(n_seqs):
        st = i * seq_len
        arr = np.asarray(val_tokens[st : st + seq_len], dtype=np.int64)
        x = torch.from_numpy(arr).unsqueeze(0).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            x_in = model.tok_emb(x)
            cos_full, sin_full = model.rope(seq_len, x_in.dtype)
            h = model.prelude(x_in, cos_full, sin_full)

            # Loop 0 (100%)
            for b_i, blk in enumerate(model.core):
                h = blk(h, cos_full, sin_full, adaln=model.loop_mod[0, b_i].to(h.dtype))
            mem0, _ = model.pkm(h)
            h = h + mem0

            # Loop 1 router (top 50%)
            r1 = model.mod_routers[0](h).squeeze(-1)  # (1, T)
            _, idx1 = torch.topk(r1, k=seq_len // 2, dim=1, sorted=False)
            idx1, _ = torch.sort(idx1, dim=1)
            in_l2 = set(idx1[0].cpu().tolist())

            # Run Loop 1 on selected tokens so Loop 2 router sees true h!
            sel_w1 = torch.sigmoid(torch.gather(r1, 1, idx1)).unsqueeze(-1).to(h.dtype)
            idx_e1 = idx1.unsqueeze(-1).expand(-1, -1, model.cfg.d_model)
            h_s1 = torch.gather(h, 1, idx_e1)
            x_s1 = torch.gather(x_in, 1, idx_e1)
            cos1 = cos_full[0, 0][idx1].unsqueeze(1)
            sin1 = sin_full[0, 0][idx1].unsqueeze(1)
            hw1 = h_s1 + model.input_gates[1].to(h.dtype) * x_s1 + model.step_emb.weight[1].to(h.dtype)
            for b_i, blk in enumerate(model.core):
                hw1 = blk(hw1, cos1, sin1, adaln=model.loop_mod[1, b_i].to(h.dtype))
            m1, _ = model.pkm(hw1)
            hw1 = hw1 + m1
            h = h.scatter_add(1, idx_e1, sel_w1 * (hw1 - h_s1))

            # Loop 2 router (top 25%)
            r2 = model.mod_routers[1](h).squeeze(-1)
            _, idx2 = torch.topk(r2, k=seq_len // 4, dim=1, sorted=False)
            in_l3 = set(idx2[0].cpu().tolist())

        for pos, tid in enumerate(arr.tolist()):
            tok_total[tid] += 1
            if pos in in_l2:
                tok_loop2[tid] += 1
            if pos in in_l3:
                tok_loop3[tid] += 1

        if i == 0:
            for pos in range(45):
                tid = int(arr[pos])
                depth = 1 + (1 if pos in in_l2 else 0) + (1 if pos in in_l3 else 0)
                sample_annotated.append((enc.decode([tid]), depth))

    # Rank frequent tokens (>= 20 occurrences) by fraction sent to Loop 3
    rates = []
    for tid, cnt in tok_total.items():
        if cnt >= 20:
            r3 = tok_loop3[tid] / cnt
            r2 = tok_loop2[tid] / cnt
            rates.append((r3, r2, cnt, enc.decode([tid])))
    rates.sort(reverse=True)
    return {
        "most_looped_tokens": [(tok, round(r3 * 100, 1), round(r2 * 100, 1), cnt) for r3, r2, cnt, tok in rates[:12]],
        "most_skipped_tokens": [(tok, round(r3 * 100, 1), round(r2 * 100, 1), cnt) for r3, r2, cnt, tok in rates[-12:]],
        "sample_annotated": sample_annotated,
    }


def main() -> None:
    configure_torch_backends(True)
    dev = resolve_device("auto")
    enc = tiktoken.get_encoding("gpt2")
    val_tokens = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")

    run_dirs = sorted(d for d in RUNS_ROOT.iterdir() if d.is_dir() and (d / "best.pt").exists())
    console.rule("[bold cyan]1. Context-Length Extrapolation (T = 256 .. 2048)[/bold cyan]")

    prompts = [
        "The discovery of DNA structure in 1953 revolutionized biology because",
        "In mathematics, a prime number is defined as",
        "When designing a fast computer processor, engineers must balance",
    ]
    generations: dict[str, list[str]] = {p: [] for p in prompts}
    report: dict = {"context_extrapolation": {}, "pkm_health": {}, "mod_router": {}, "generations": {}}

    for rdir in run_dirs:
        model, cfg = load_model_from_dir(rdir, dev.device)
        name = cfg.train.run_name

        # Context extrapolation
        ext = eval_context_lengths(model, val_tokens, dev.device)
        report["context_extrapolation"][name] = ext
        line = " | ".join(f"T={t}: loss={v['loss']:.3f} (PPL {v['ppl']:.1f})" for t, v in ext.items())
        console.print(f"[bold]{name:30s}[/bold] -> {line}")

        # PKM health for S3 & S4
        if hasattr(model, "pkm"):
            pkm_stats = inspect_pkm_utilization(model, val_tokens, dev.device)
            report["pkm_health"][name] = pkm_stats
            console.print(
                f"  [yellow]PKM Health ({name})[/yellow]: "
                f"used {pkm_stats['unique_slots_used']:,}/{pkm_stats['total_slots']:,} "
                f"({pkm_stats['coverage_pct']:.1f}%) | "
                f"top-10 slots traffic={pkm_stats['top10_slots_traffic_pct']:.1f}% | "
                f"top-100 traffic={pkm_stats['top100_slots_traffic_pct']:.1f}% | "
                f"mean_gate={pkm_stats['mean_gate']:.3f} | "
                f"topk_entropy={pkm_stats['mean_topk_entropy']:.2f}/{pkm_stats['max_possible_entropy']:.2f}"
            )

        # MoD router analysis for S4
        if hasattr(model, "mod_routers"):
            mod_stats = inspect_mod_router(model, val_tokens, enc, dev.device)
            report["mod_router"][name] = mod_stats

        # Sample generations (temperature=0.7, top_k=40, seed fixed)
        torch.manual_seed(42)
        for p in prompts:
            ids = torch.tensor([enc.encode_ordinary(p)], dtype=torch.long, device=dev.device)
            with torch.amp.autocast(device_type=dev.device.type, dtype=torch.bfloat16, enabled=dev.device.type == "cuda"):
                gen = model.generate(ids, max_new_tokens=55, temperature=0.7, top_k=40)
            txt = enc.decode(gen[0].tolist()).replace("\n", " ")
            generations[p].append((name, txt))

        del model
        torch.cuda.empty_cache()

    console.rule("[bold cyan]2. MoD Router Analysis (S4 · Which tokens trigger 3 loops?)[/bold cyan]")
    for _name, ms in report["mod_router"].items():
        console.print("[green]Top tokens sent to Loop 3 (hardest):[/green]", ms["most_looped_tokens"][:10])
        console.print("[blue]Top tokens skipped at Loop 1 (easiest):[/blue]", ms["most_skipped_tokens"][-10:])
        sample_str = "".join(f"{t}[{d}]" for t, d in ms["sample_annotated"])
        console.print(f"[bold]Sample excerpt (token[depth 1..3]):[/bold]\n{sample_str}")

    console.rule("[bold cyan]3. Side-by-Side Text Generations (700M tokens FineWeb-Edu)[/bold cyan]")
    for p, items in generations.items():
        console.print(f"\n[bold magenta]Prompt:[/bold magenta] {p}")
        report["generations"][p] = []
        for name, txt in items:
            console.print(f"  [cyan]{name:28s}[/cyan]: {txt}")
            report["generations"][p].append({"model": name, "text": txt})

    out_path = RUNS_ROOT / "palier_s_analysis.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\n[bold green]Saved full analysis to {out_path}[/bold green]")


if __name__ == "__main__":
    main()
