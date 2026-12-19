#!/usr/bin/env python3
"""Generate a high-level didactic summary of all completed & live runs in rsilab.

Usage:
    uv run python scripts/lab_digest.py
    uv run python scripts/lab_digest.py --out LAB_DIGEST.md
    uv run python scripts/lab_digest.py --runs-dir runs --no-gpu
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from rich.panel import Panel
from rich.table import Table

from rsilab.engine.observability import collect_lab_state, generate_digest_markdown
from rsilab.utils import console


def render_terminal_digest(state: dict) -> None:
    ov = state["overview"]
    gpu = state.get("gpu", {})
    gpu_str = (
        f"GPU : {gpu['name']} | util {gpu['util_pct']:.0f}% | "
        f"VRAM {gpu['mem_used_mb']:.0f}/{gpu['mem_total_mb']:.0f} Mo | "
        f"{gpu['temp_c']:.0f}°C | {gpu['power_w']:.0f}W"
        if gpu.get("available")
        else "GPU : télémétrie nvidia-smi indisponible dans ce shell"
    )

    console.print(
        Panel(
            f"[bold cyan]rsilab — Résumé Pédagogique du Labo[/bold cyan]\n"
            f"Runs : [bold]{ov['total_runs']}[/bold] "
            f"([green]{ov['completed_runs']} terminés[/green], "
            f"[yellow]{ov['active_runs']} en cours[/yellow]) | "
            f"Tokens cumulés : [bold]{ov['total_tokens_trained'] / 1e6:.1f}M[/bold]\n"
            f"[dim]{gpu_str}[/dim]",
            border_style="cyan",
        )
    )

    active = [r for r in state["runs"] if r["status"] == "running"]
    if active:
        console.print("[bold yellow]● Runs actifs (LIVE)[/bold yellow]")
        for r in active:
            loss_s = f"{r['final_val_loss']:.4f}" if r.get("final_val_loss") is not None else "..."
            console.print(
                f"  • [bold]{r['run_name']}[/bold] ({r['track']} / {r['arch']}) — "
                f"step {r['current_step']}/{r['max_steps']} ({r['progress_pct']:.0f}%) | "
                f"val_loss={loss_s} | {r['avg_tok_per_sec']:,.0f} tok/s | "
                f"VRAM {r['peak_vram_mb']:.0f} Mo"
            )
        console.print()

    runs_by_id = {r["id"]: r for r in state["runs"]}
    for fam in state["families"]:
        table = Table(title=f"{fam['label']} ({fam['count']} runs)", show_lines=False)
        table.add_column("Run", style="bold cyan")
        table.add_column("Piste", style="magenta")
        table.add_column("Statut")
        table.add_column("Params", justify="right")
        table.add_column("Best Loss", justify="right", style="green")
        table.add_column("PPL / Acc", justify="right")
        table.add_column("BPB", justify="right")
        table.add_column("Tok/s", justify="right")
        table.add_column("Diagnostic")

        fam_runs = [runs_by_id[rid] for rid in fam["run_ids"] if rid in runs_by_id]
        fam_runs.sort(
            key=lambda r: (
                r.get("best_val_loss") is None,
                r.get("best_val_loss") if r.get("best_val_loss") is not None else 999.0,
            )
        )
        for r in fam_runs:
            status_s = (
                "[yellow]LIVE[/yellow]"
                if r["status"] == "running"
                else ("[green]OK[/green]" if r["status"] == "completed" else "[dim]STOP[/dim]")
            )
            params_s = f"{r['params_total'] / 1e6:.2f}M" if r.get("params_total") else "—"
            loss_s = f"{r['best_val_loss']:.4f}" if r.get("best_val_loss") is not None else "—"
            if fam["id"].startswith("synthetic_") and r.get("final_val_acc") is not None:
                second_s = f"{r['final_val_acc'] * 100:.1f}%"
            elif r.get("best_val_loss") is not None:
                second_s = f"PPL {math.exp(min(r['best_val_loss'], 20.0)):.1f}"
            else:
                second_s = "—"
            bpb_s = f"{r['best_bpb']:.3f}" if r.get("best_bpb") is not None else "—"
            tps_s = f"{r['avg_tok_per_sec']:,.0f}" if r.get("avg_tok_per_sec") else "—"
            diag = ", ".join(d["tag"] for d in r.get("diagnostics", [])[:2])
            table.add_row(
                r["run_name"],
                r["track"],
                status_s,
                params_s,
                loss_s,
                second_s,
                bpb_s,
                tps_s,
                diag,
            )

        console.print(table)
        for ins in fam["insights"]:
            console.print(f"  [dim]→[/dim] {ins}")
        console.print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a pedagogical rsilab digest.")
    parser.add_argument("--runs-dir", type=str, default="runs", help="Root runs directory.")
    parser.add_argument(
        "--out",
        type=str,
        default="LAB_DIGEST.md",
        help="Path to write Markdown digest (pass '' to skip writing).",
    )
    parser.add_argument("--no-gpu", action="store_true", help="Skip nvidia-smi telemetry query.")
    args = parser.parse_args()

    state = collect_lab_state(args.runs_dir, include_gpu=not args.no_gpu)
    render_terminal_digest(state)

    if args.out:
        md = generate_digest_markdown(state)
        out_path = Path(args.out)
        out_path.write_text(md, encoding="utf-8")
        console.print(f"[bold green]Journal pédagogique écrit dans :[/bold green] {out_path}")


if __name__ == "__main__":
    main()
