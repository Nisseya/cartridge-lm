#!/usr/bin/env python3
"""Local CSV DataOps & Statistical Aggregation MCP Server (`dataops-etl-mcp`).

Tests 6-argument structured scientific/telemetry CSV filtering & grouping with zero hallucinated column names.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from rsilab.mcps.base_stdio import StdioMCPServer, ToolDef

DATAOPS_SKILL_MD = """# DataOps CSV Aggregation MCP (`dataops-etl`)
Tools:
- `run_csv_aggregation(csv_file, filter_col, filter_val, group_col, metric_col, agg_fn)`:
  Filter rows in `csv_file` where `row[filter_col] == filter_val`, group by `group_col`, and compute
  `agg_fn` in `{"mean", "sum", "max", "min", "count"}` over numeric `metric_col` (rounded to 2 decimals).
Available datasets: `gpu_telemetry.csv`, `clinical_cohorts.csv`, `grid_dispatch.csv`.
"""


def seed_dataops_csvs(root_dir: Path) -> None:
    root_dir.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, tuple[list[str], list[list[Any]]]] = {
        "gpu_telemetry.csv": (
            ["cluster", "precision", "arch", "tok_per_s", "power_w", "vram_gb"],
            [
                ["eu-west", "nvfp4", "blackwell", 412.5, 310.0, 13.4],
                ["eu-west", "nvfp4", "blackwell", 398.0, 305.0, 13.4],
                ["eu-west", "bf16", "hopper", 185.0, 620.0, 68.0],
                ["us-east", "nvfp4", "blackwell", 425.0, 318.0, 13.6],
                ["us-east", "fp8", "hopper", 290.0, 580.0, 36.5],
                ["eu-north", "fp8", "hopper", 304.0, 560.0, 36.2],
                ["eu-north", "bf16", "ada", 96.0, 285.0, 22.1],
            ],
        ),
        "clinical_cohorts.csv": (
            ["region", "status", "arm", "response_pct", "patients", "adverse_rate"],
            [
                ["FR", "completed", "cas9_lipid", 84.2, 48, 3.1],
                ["FR", "completed", "control", 31.5, 46, 1.8],
                ["DE", "completed", "cas9_lipid", 81.8, 52, 3.4],
                ["DE", "ongoing", "base_edit", 76.0, 30, 2.2],
                ["CH", "completed", "base_edit", 88.4, 38, 1.9],
                ["CH", "completed", "control", 29.0, 35, 1.5],
            ],
        ),
        "grid_dispatch.csv": (
            ["zone", "mode", "fuel", "mwh", "gco2_kwh", "cost_eur_mwh"],
            [
                ["FR-NORD", "baseload", "nuclear", 4200.0, 4.0, 42.0],
                ["FR-NORD", "baseload", "hydro", 1150.0, 6.0, 35.0],
                ["FR-SUD", "peaking", "gas_ccgt", 850.0, 490.0, 118.0],
                ["FR-SUD", "baseload", "solar_pv", 1640.0, 41.0, 48.0],
                ["DE-WEST", "peaking", "gas_ccgt", 1900.0, 495.0, 124.0],
                ["DE-WEST", "baseload", "wind_offshore", 2750.0, 11.0, 54.0],
            ],
        ),
    }
    for fname, ( cols, rows ) in datasets.items():
        fpath = root_dir / fname
        if not fpath.exists():
            with fpath.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(cols)
                w.writerows(rows)


def build_dataops_server(root_dir: Path, seed: bool = True) -> StdioMCPServer:
    if seed:
        seed_dataops_csvs(root_dir)

    def h_agg(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        try:
            fname = Path(str(args["csv_file"])).name
            fpath = root_dir / fname
            if not fpath.exists():
                return True, {"error": f"Unknown CSV dataset: {fname}"}
            f_col = str(args["filter_col"])
            f_val = str(args["filter_val"])
            g_col = str(args["group_col"])
            m_col = str(args["metric_col"])
            agg_fn = str(args["agg_fn"]).lower()
            if agg_fn not in {"mean", "sum", "max", "min", "count"}:
                return True, {"error": f"Unsupported agg_fn: {agg_fn}"}

            buckets: dict[str, list[float]] = defaultdict(list)
            matched = 0
            with fpath.open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                fields = set(reader.fieldnames or [])
                for c_req in (f_col, g_col, m_col):
                    if c_req not in fields:
                        return True, {"error": f"Column {c_req!r} not in {sorted(fields)}"}
                for row in reader:
                    if str(row[f_col]) == f_val:
                        matched += 1
                        buckets[str(row[g_col])].append(float(row[m_col]))

            if matched == 0:
                return True, {"error": f"Zero rows matched {f_col}=={f_val!r} in {fname}"}

            summary: dict[str, float] = {}
            for gk, vals in sorted(buckets.items()):
                if agg_fn == "sum":
                    v = sum(vals)
                elif agg_fn == "mean":
                    v = sum(vals) / len(vals)
                elif agg_fn == "max":
                    v = max(vals)
                elif agg_fn == "min":
                    v = min(vals)
                else:
                    v = float(len(vals))
                summary[gk] = round(v, 2)
            return False, {"ok": True, "csv_file": fname, "rows_matched": matched, "agg_fn": agg_fn, "groups": summary}
        except Exception as exc:
            return True, {"error": f"{type(exc).__name__}: {exc}"}

    tools = [
        ToolDef(
            name="run_csv_aggregation",
            description="Filter a CSV file by filter_col==filter_val, group by group_col, and aggregate metric_col.",
            input_schema={
                "type": "object",
                "properties": {
                    "csv_file": {"type": "string"},
                    "filter_col": {"type": "string"},
                    "filter_val": {"type": "string"},
                    "group_col": {"type": "string"},
                    "metric_col": {"type": "string"},
                    "agg_fn": {"type": "string", "enum": ["mean", "sum", "max", "min", "count"]},
                },
                "required": ["csv_file", "filter_col", "filter_val", "group_col", "metric_col", "agg_fn"],
            },
            handler=h_agg,
        )
    ]
    return StdioMCPServer("dataops-etl-mcp", "0.1.0", DATAOPS_SKILL_MD, tools)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--no-seed", action="store_true")
    args = p.parse_args()
    build_dataops_server(args.dir, seed=not args.no_seed).serve_forever()


if __name__ == "__main__":
    main()
