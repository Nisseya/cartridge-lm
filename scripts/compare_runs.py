#!/usr/bin/env python3
"""Compare completed runs in runs/ and optionally plot iso-FLOPs / iso-token curves."""

from __future__ import annotations

import argparse
from pathlib import Path

from rsilab.engine.metrics import plot_runs, print_comparison_table
from rsilab.utils import console


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare rsilab training runs.")
    parser.add_argument("--runs-dir", type=str, default="runs", help="Directory containing runs.")
    parser.add_argument(
        "--sort-by",
        type=str,
        default="best_val_loss",
        choices=["best_val_loss", "final_val_acc", "avg_tok_per_sec", "flops_seen"],
        help="Metric to sort the leaderboard by.",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default=None,
        help="Optional output PNG path to plot eval curves across runs.",
    )
    parser.add_argument("--x", type=str, default="flops_seen", help="X-axis key for plotting.")
    parser.add_argument("--y", type=str, default="val_loss", help="Y-axis key for plotting.")
    parser.add_argument(
        "--filter",
        type=str,
        default="*",
        help="Glob filter on run directory names for plotting (e.g. '*mqar*').",
    )
    args = parser.parse_args()

    print_comparison_table(args.runs_dir, sort_by=args.sort_by)

    if args.plot:
        root = Path(args.runs_dir)
        matched = sorted(p for p in root.glob(args.filter) if (p / "metrics.jsonl").exists())
        if not matched:
            console.print(f"[yellow]No runs matching '{args.filter}' found for plotting.[/yellow]")
            return
        out = plot_runs(matched, args.plot, x_key=args.x, y_key=args.y)
        console.print(f"[bold green]Saved plot to:[/bold green] {out}")


if __name__ == "__main__":
    main()
