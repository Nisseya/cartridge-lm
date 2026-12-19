"""Experiment comparison and iso-FLOPs / iso-token plotting utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.table import Table

from rsilab.utils.logging import JsonlLogger, console


def load_run_summaries(runs_dir: str | Path = "runs") -> list[dict[str, Any]]:
    root = Path(runs_dir)
    if not root.exists():
        return []
    summaries: list[dict[str, Any]] = []
    for summary_file in sorted(root.glob("*/summary.json")):
        with summary_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
            data["_path"] = str(summary_file.parent)
            summaries.append(data)
    return summaries


def print_comparison_table(runs_dir: str | Path = "runs", sort_by: str = "best_val_loss") -> None:
    summaries = load_run_summaries(runs_dir)
    if not summaries:
        console.print(f"[yellow]No completed runs found in '{runs_dir}'.[/yellow]")
        return

    reverse = sort_by in {"final_val_acc", "avg_tok_per_sec"}
    summaries.sort(key=lambda r: (r.get(sort_by) is None, r.get(sort_by) or 0.0), reverse=reverse)

    table = Table(title=f"rsilab Experiments ({len(summaries)} runs)")
    table.add_column("Run", style="bold cyan")
    table.add_column("Arch", style="magenta")
    table.add_column("Dataset")
    table.add_column("Params", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("FLOPs", justify="right")
    table.add_column("Best Loss", justify="right", style="green")
    table.add_column("Val Acc", justify="right")
    table.add_column("Tok/s", justify="right")
    table.add_column("VRAM", justify="right")

    for r in summaries:
        acc = r.get("final_val_acc")
        acc_str = f"{acc * 100:.2f}%" if acc is not None else "-"
        loss = r.get("best_val_loss")
        loss_str = f"{loss:.4f}" if loss is not None else "-"
        table.add_row(
            Path(r["_path"]).name,
            str(r.get("arch", "-")),
            str(r.get("data_source", "-")),
            f"{r.get('params_total', 0) / 1e6:.2f}M",
            f"{r.get('tokens_seen', 0) / 1e6:.2f}M",
            f"{r.get('flops_seen', 0):.2e}",
            loss_str,
            acc_str,
            f"{r.get('avg_tok_per_sec', 0):,.0f}",
            f"{r.get('peak_vram_mb', 0):.0f} MB",
        )
    console.print(table)


def plot_runs(
    run_dirs: list[str | Path],
    output_path: str | Path,
    x_key: str = "flops_seen",
    y_key: str = "val_loss",
) -> Path:
    """Plot eval curves across multiple runs (e.g. iso-FLOPs comparison)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for rdir in run_dirs:
        p = Path(rdir)
        records = [r for r in JsonlLogger.read(p / "metrics.jsonl") if r.get("type") == "eval"]
        xs = [r[x_key] for r in records if x_key in r and y_key in r]
        ys = [r[y_key] for r in records if x_key in r and y_key in r]
        if xs:
            ax.plot(xs, ys, marker="o", markersize=3, label=p.name)

    ax.set_xlabel(x_key)
    ax.set_ylabel(y_key)
    ax.set_title(f"{y_key} vs {x_key}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
