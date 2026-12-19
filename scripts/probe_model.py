#!/usr/bin/env python3
"""Qualitative model probe: inspect what a trained checkpoint actually predicts & writes.

Shows top-5 next-token probabilities (making Perplexity visually concrete!) and short
autoregressive completions, then saves `probe.json` in the run directory so the web
cockpit displays qualitative outputs alongside loss curves.

Usage:
    uv run python scripts/probe_model.py runs/bench_suite/20261219_111355_fw_baseline_6L --device cpu
    uv run python scripts/probe_model.py runs/bench_suite/20261219_111355_fw_baseline_6L --prompt "The sun is"
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import tiktoken
import torch
import torch.nn.functional as F
from rich.panel import Panel

from rsilab.config import ExperimentConfig
from rsilab.models import build_model
from rsilab.utils import console

DEFAULT_TEXT_PROMPTS = [
    "The solar system consists of",
    "In mathematics, a prime number is",
    "Machine learning models learn by",
]


def _encode(text: str, tokenizer_name: str) -> list[int]:
    if tokenizer_name == "utf8-bytes":
        return list(text.encode("utf-8"))
    enc = tiktoken.get_encoding("gpt2")
    return enc.encode(text)


def _decode(ids: list[int], tokenizer_name: str) -> str:
    if tokenizer_name == "utf8-bytes":
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")
    enc = tiktoken.get_encoding("gpt2")
    valid = [i for i in ids if 0 <= i < enc.n_vocab]
    return enc.decode(valid)


@torch.no_grad()
def probe_checkpoint(
    run_dir: Path,
    prompts: list[str],
    max_new_tokens: int = 40,
    temperature: float = 0.7,
    top_k: int = 40,
    device_str: str = "cpu",
) -> dict[str, Any]:
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        ckpt_path = run_dir / "last.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No best.pt or last.pt found in {run_dir}")

    device = torch.device(device_str)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    model = build_model(cfg.model).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    tokenizer_name = cfg.data.tokenizer
    max_ctx = cfg.model.max_seq_len
    samples: list[dict[str, Any]] = []

    for prompt in prompts:
        prompt_ids = _encode(prompt, tokenizer_name)
        if not prompt_ids:
            continue
        ctx = torch.tensor([prompt_ids[-max_ctx:]], dtype=torch.long, device=device)

        # 1. Inspect top-5 next-token probabilities right after the prompt
        out = model(ctx)
        next_logits = out.logits[0, -1, :].float()
        probs = F.softmax(next_logits, dim=-1)
        entropy_bits = float(-(probs * torch.log2(probs.clamp_min(1e-12))).sum().item())
        top_probs, top_ids = torch.topk(probs, k=min(5, probs.numel()))
        top5 = [
            {
                "token": _decode([int(tid.item())], tokenizer_name),
                "prob_pct": round(float(tp.item()) * 100.0, 2),
            }
            for tp, tid in zip(top_probs, top_ids, strict=False)
        ]

        # 2. Generate short continuation
        gen_ids = list(prompt_ids)
        gen = torch.Generator(device=device).manual_seed(42)
        for _ in range(max_new_tokens):
            window = torch.tensor([gen_ids[-max_ctx:]], dtype=torch.long, device=device)
            logits = model(window).logits[0, -1, :].float()
            if temperature <= 0:
                next_id = int(logits.argmax().item())
            else:
                logits = logits / temperature
                if top_k > 0 and top_k < logits.numel():
                    v, _ = torch.topk(logits, top_k)
                    logits[logits < v[-1]] = -float("inf")
                p = F.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(p, num_samples=1, generator=gen).item())
            gen_ids.append(next_id)

        completion = _decode(gen_ids[len(prompt_ids) :], tokenizer_name)
        samples.append(
            {
                "prompt": prompt,
                "completion": completion,
                "next_token_entropy_bits": round(entropy_bits, 2),
                "effective_choices": round(math.pow(2.0, entropy_bits), 1),
                "top5_next": top5,
            }
        )

    return {
        "run_name": cfg.train.run_name,
        "arch": cfg.model.arch,
        "checkpoint": ckpt_path.name,
        "step": int(ckpt.get("step", 0)),
        "tokenizer": tokenizer_name,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Qualitative probe for a trained rsilab run.")
    parser.add_argument("run_dir", type=str, help="Path to run directory containing best.pt.")
    parser.add_argument("--prompt", action="append", default=None, help="Custom prompt(s).")
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device ('cpu' recommended while GPU runs training; or 'cuda').",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write probe.json.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    prompts = args.prompt if args.prompt else DEFAULT_TEXT_PROMPTS
    result = probe_checkpoint(
        run_dir,
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        device_str=args.device,
    )

    console.print(
        f"[bold cyan]Sonde qualitative[/bold cyan] — [bold]{result['run_name']}[/bold] "
        f"({result['arch']}, step {result['step']}, {result['checkpoint']})"
    )
    for s in result["samples"]:
        top_str = " | ".join(f"{t['token']!r} ({t['prob_pct']:.1f}%)" for t in s["top5_next"])
        console.print(
            Panel(
                f"[bold white]{s['prompt']}[/bold white][green]{s['completion']}[/green]\n\n"
                f"[dim]Incertitude au 1er token : {s['next_token_entropy_bits']:.2f} bits "
                f"(≈ hésite entre {s['effective_choices']:.0f} candidats)\n"
                f"Top-5 immédiat : {top_str}[/dim]",
                border_style="blue",
            )
        )

    if not args.no_save:
        out_path = run_dir / "probe.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"[green]Sauvegardé dans {out_path} (visible dans le cockpit web !)[/green]")


if __name__ == "__main__":
    main()
