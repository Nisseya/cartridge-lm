#!/usr/bin/env python3
"""Launch the 4-rung Micro-Qwen4 Scaling Ladder sequentially with resume & summary logging.

Examples:
  # Fast 4-way calibration duel (~4 min total, 30M tokens each on FineWeb-Edu):
  uv run python scripts/run_scaling_ladder.py --tier quick

  # Full Palier S Chinchilla-optimal run (~6-7h total for all 4 rungs, 700M tokens each):
  uv run python scripts/run_scaling_ladder.py --tier S

  # Single specific rung from Palier S:
  uv run python scripts/run_scaling_ladder.py --tier S --only S_4_qwen4_looped_pkm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rsilab.config import ExperimentConfig, apply_overrides
from rsilab.engine import train
from rsilab.engine.metrics import print_comparison_table
from rsilab.utils import console

PALIER_S_CONFIGS = [
    "configs/ladder/S_1_baseline.yaml",
    "configs/ladder/S_2_qwen4_engram.yaml",
    "configs/ladder/S_3_qwen4_pkm.yaml",
    "configs/ladder/S_4_qwen4_looped_pkm.yaml",
]

PALIER_M_CONFIGS = [
    "configs/ladder/M_1_baseline.yaml",
    "configs/ladder/M_2_qwen4_engram.yaml",
    "configs/ladder/M_3_qwen4_ram_cpu.yaml",
    "configs/ladder/M_4_qwen4_ram_cpu_pkm.yaml",
]


def run_or_load(cfg: ExperimentConfig) -> dict:
    matches = sorted(Path(cfg.train.output_dir).glob(f"*_{cfg.train.run_name}/summary.json"))
    if matches:
        data = json.loads(matches[-1].read_text(encoding="utf-8"))
        console.print(
            f"[yellow]Reusing completed run:[/yellow] {Path(data['run_dir']).name} "
            f"(loss={data['best_val_loss']:.4f})"
        )
        return data
    return train(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Micro-Qwen4 Scaling Ladder ablations.")
    parser.add_argument("--tier", choices=["calib", "quick", "S", "M"], default="calib")
    parser.add_argument("--only", type=str, default=None, help="Substring filter on config filename.")
    args = parser.parse_args()

    base_cfgs = PALIER_M_CONFIGS if args.tier == "M" else PALIER_S_CONFIGS
    cfgs = [c for c in base_cfgs if args.only is None or args.only in c]
    out_dir = {
        "calib": "runs/ladder_calib",
        "quick": "runs/ladder_quick",
        "S": "runs/scaling_ladder",
        "M": "runs/scaling_ladder_M",
    }[args.tier]
    summaries = []

    for cfg_path in cfgs:
        cfg = ExperimentConfig.from_yaml(cfg_path)
        if args.tier == "calib":
            cfg = apply_overrides(
                cfg,
                [
                    f"train.output_dir={out_dir}",
                    "data.data_dir=data/fineweb-edu-1.5b",
                    "train.max_steps=200",
                    "train.warmup_steps=25",
                    "train.eval_interval=100",
                    "train.eval_batches=16",
                    "train.log_interval=100",
                    "train.save_interval=200",
                    "train.use_tensorboard=false",
                ],
            )
        elif args.tier == "quick":
            cfg = apply_overrides(
                cfg,
                [
                    f"train.output_dir={out_dir}",
                    "data.data_dir=data/fineweb-edu-1.5b",
                    "train.max_steps=500",
                    "train.warmup_steps=40",
                    "train.eval_interval=100",
                    "train.log_interval=100",
                    "train.save_interval=500",
                    "train.use_tensorboard=false",
                ],
            )
        console.rule(f"[bold cyan]{cfg.train.run_name}[/bold cyan]")
        s = run_or_load(cfg)
        summaries.append(s)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "ladder_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print_comparison_table(out_dir, sort_by="best_val_loss")


if __name__ == "__main__":
    main()
