#!/usr/bin/env python3
"""Unified training entry point for rsilab experiments.

Examples:
  uv run python scripts/train.py --config configs/synth_mqar_baseline.yaml
  uv run python scripts/train.py --config configs/synth_mqar_baseline.yaml \\
      --set train.max_steps=300 model.n_layer=4 train.run_name=mqar_4L
"""

from __future__ import annotations

import argparse

from rsilab.config import ExperimentConfig, apply_overrides
from rsilab.engine import train
from rsilab.models import list_models
from rsilab.utils import console


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a language model architecture in rsilab.")
    parser.add_argument("--config", type=str, help="Path to YAML experiment config.")
    parser.add_argument(
        "--set",
        nargs="*",
        action="extend",
        default=[],
        metavar="KEY=VAL",
        help="Dotted config overrides (e.g. train.max_steps=500 model.d_model=512).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all registered model architectures and exit.",
    )
    args = parser.parse_args()

    if args.list_models:
        console.print("[bold]Registered architectures:[/bold]", ", ".join(list_models()))
        return

    if not args.config:
        parser.error("--config is required (or pass --list-models).")

    cfg = ExperimentConfig.from_yaml(args.config)
    if args.set:
        cfg = apply_overrides(cfg, args.set)

    train(cfg)


if __name__ == "__main__":
    main()
