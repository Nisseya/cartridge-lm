#!/usr/bin/env python3
"""Stream and pre-tokenize Hugging Face datasets into fast binary memmap shards.

Examples:
  uv run python scripts/prepare_data.py --list
  uv run python scripts/prepare_data.py --dataset tinystories --max-tokens 50000000
  uv run python scripts/prepare_data.py --dataset fineweb-edu --max-tokens 200000000
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.table import Table

from rsilab.data.prepare import RECIPES, prepare_memmap_dataset
from rsilab.utils import console


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare pre-tokenized binary shards for rsilab.")
    parser.add_argument("--list", action="store_true", help="List available dataset recipes.")
    parser.add_argument("--dataset", type=str, choices=sorted(RECIPES), help="Dataset recipe name.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination directory (defaults to data/<dataset>).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=50_000_000,
        help="Number of training tokens to write (default: 50M = ~100MB on disk in uint16).",
    )
    parser.add_argument(
        "--val-tokens",
        type=int,
        default=1_000_000,
        help="Number of validation tokens to write (default: 1M).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="gpt2",
        help="tiktoken encoding name (default: gpt2).",
    )
    args = parser.parse_args()

    if args.list:
        table = Table(title="Available Dataset Recipes (Streaming HF -> uint16 memmap)")
        table.add_column("Recipe", style="bold cyan")
        table.add_column("HF Path")
        table.add_column("Config")
        table.add_column("Description")
        for r in RECIPES.values():
            table.add_row(r.name, r.hf_path, r.hf_name or "-", r.description)
        console.print(table)
        return

    if not args.dataset:
        parser.error("--dataset is required (or pass --list).")

    out_dir = Path(args.output_dir) if args.output_dir else Path("data") / args.dataset
    prepare_memmap_dataset(
        recipe_name=args.dataset,
        output_dir=out_dir,
        max_tokens=args.max_tokens,
        val_tokens=args.val_tokens,
        tokenizer_name=args.tokenizer,
    )
    console.print(f"[bold green]Dataset ready in:[/bold green] {out_dir}")


if __name__ == "__main__":
    main()
