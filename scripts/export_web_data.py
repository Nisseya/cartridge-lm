#!/usr/bin/env python3
"""Export all verified RTX 5080 benchmark runs into web/data/benchmarks.{json,js}."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from rsilab.utils import JsonlLogger

BYTES_PER_BPE_TOKEN = 4.577064  # Measured directly on data/fineweb-edu-bytes val split


def load_eval_curve(run_dir: str | Path) -> list[dict[str, Any]]:
    records = JsonlLogger.read(Path(run_dir) / "metrics.jsonl")
    return [r for r in records if r.get("type") == "eval"]


def enrich_run(summary: dict[str, Any], is_byte: bool = False) -> dict[str, Any]:
    out = dict(summary)
    curve = load_eval_curve(summary["run_dir"])
    out["eval_curve"] = curve
    loss = summary.get("best_val_loss")
    if loss is not None:
        if is_byte:
            out["best_bpb"] = loss / math.log(2.0)
        else:
            out["best_bpb"] = loss / (math.log(2.0) * BYTES_PER_BPE_TOKEN)
    return out


def main() -> None:
    bench_root = Path("runs/bench_suite")
    p1 = json.loads((bench_root / "part1_results.json").read_text(encoding="utf-8"))
    p2 = json.loads((bench_root / "part2_results.json").read_text(encoding="utf-8"))

    # Gather MQAR showcase runs from part1_results.json
    mqar_runs: dict[str, Any] = {}
    for key in [
        "mqar_baseline_1L",
        "mqar_looped_1Lx2_zeroinit",
        "mqar_looped_1Lx2_lora16_z",
        "mqar_baseline_2L",
        "mqar_t4_ttt_pure_2L",
    ]:
        if key in p1:
            mqar_runs[key] = enrich_run(p1[key], is_byte=False)

    bundle: dict[str, Any] = {
        "meta": {
            "gpu": "NVIDIA GeForce RTX 5080 (16 Go VRAM, Blackwell sm_120)",
            "cpu": "Intel Core Ultra 9 285K (24 threads)",
            "stack": "PyTorch 2.14.1+cu130, Triton 3.8.0, BF16, FineWeb-Edu 25M shard",
            "bytes_per_bpe_token": BYTES_PER_BPE_TOKEN,
        },
        "fineweb_runs": {
            "fw_baseline_6L": enrich_run(p1["fw_baseline_6L"]),
            "fw_baseline_4L": enrich_run(p1["fw_baseline_4L"]),
            "fw_t1_looped_3Lx2": enrich_run(p1["fw_t1_looped_3Lx2"]),
            "fw_t1_looped_2Lx3": enrich_run(p1["fw_t1_looped_2Lx3"]),
            "fw_t2_pkm_4L": enrich_run(p1["fw_t2_pkm_4L"]),
            "fw_t4_ttt_pure_6L": enrich_run(p1["fw_t4_ttt_pure_6L"]),
            "fw_t4_ttt_hybrid_6L": enrich_run(p1["fw_t4_ttt_hybrid_6L"]),
            "fw_t5_bitnet_158_6L": enrich_run(p2["fw_t5_bitnet_158_6L"]),
            "fw_t5_bitnet_moe_6L": enrich_run(p2["fw_t5_bitnet_moe_6L"]),
            "fw_t6_block_diffusion_6L": enrich_run(p2["fw_t6_block_diffusion_6L"]),
        },
        "byte_runs": {
            "byte_baseline_6L": enrich_run(p1["byte_baseline_6L"], is_byte=True),
            "byte_t3_entropy_patch_6L": enrich_run(p1["byte_t3_entropy_patch_6L"], is_byte=True),
        },
        "mqar_runs": mqar_runs,
        "t4_memory_scaling": p1["t4_memory_scaling"]["rows"],
        "t6_denoise_sweep": p2["t6_denoise_sweep"]["rows"],
        "t7_speculative": p2["t7_speculative"],
        "t7_pruning": p2["t7_pruning"]["rows"],
    }

    web_data = Path("web/data")
    web_data.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(bundle, indent=2, ensure_ascii=False)
    (web_data / "benchmarks.json").write_text(json_str, encoding="utf-8")
    (web_data / "benchmarks.js").write_text(
        f"// Auto-generated from real RTX 5080 runs by scripts/export_web_data.py\n"
        f"window.RSILAB_DATA = {json_str};\n",
        encoding="utf-8",
    )
    print(f"Exported {len(bundle['fineweb_runs'])} FineWeb runs + synthetic & surgery sweeps -> web/data/benchmarks.js")


if __name__ == "__main__":
    main()
