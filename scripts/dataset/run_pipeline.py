#!/usr/bin/env python3
"""Master orchestrator for the 5B-token Kernel & Data Science Optimization + Cold Memory dataset.

Profiles:
  - `--profile pilot` : Fast end-to-end build (~10-20 min, ~50M-100M est tok) to inspect quality,
                        verify every stage, populate Cold Memory Bank, and run dedup/manifest.
  - `--profile full`  : Full ~5B-token build across all stages (arXiv + Knowledge/Blogs + Git Perf +
                        HF Stage 1/2/3 + RTX 5080 Verified + Dedup + Cold Memory Bank).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n==================== {label} ====================", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise SystemExit(f"[ERROR] Step '{label}' failed with exit code {proc.returncode} after {dt:.1f}s")
    print(f"[OK] {label} finished in {dt:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate the Kernel & DS 5B dataset pipeline.")
    parser.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--skip-knowledge", action="store_true")
    parser.add_argument("--skip-git-perf", action="store_true")
    parser.add_argument("--skip-procedural", action="store_true")
    parser.add_argument("--skip-arxiv", action="store_true")
    parser.add_argument("--skip-hf", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    is_pilot = args.profile == "pilot"

    if not args.skip_procedural:
        run_step("RTX 5080 Procedural Verified Blocks", [py, str(HERE / "generate_procedural.py")])

    if not args.skip_knowledge:
        cmd = [py, str(HERE / "collect_knowledge.py")]
        run_step("Books, Tech Blogs, Courses & Triton/DS Docs", cmd)

    if not args.skip_git_perf:
        cmd = [py, str(HERE / "mine_git_perf.py")]
        if is_pilot:
            cmd.extend(["--max-commits-per-repo", "40"])
        run_step("OSS Git Performance Commit Miner", cmd)

    if not args.skip_arxiv:
        cmd = [
            py,
            str(HERE / "collect_arxiv.py"),
            "--target-tokens",
            str(15_000_000 if is_pilot else 800_000_000),
        ]
        if is_pilot:
            cmd.extend(["--divisions", "cs", "--max-docs", "400"])
        run_step("arXiv ML-Systems & Perf Markdown Papers", cmd)

    if not args.skip_hf:
        cmd = [
            py,
            str(HERE / "collect_hf.py"),
            "--sources",
            "eval",
            "stage3",
            "stage2",
            "stage1",
            "--scale",
            "0.01" if is_pilot else "1.0",
        ]
        if is_pilot:
            cmd.extend(["--max-docs-per-source", "500"])
        run_step("HuggingFace Multi-Stage OSS Collector", cmd)

    run_step("Deduplication, Anti-Contamination & Stage Assembly", [py, str(HERE / "dedup_and_clean.py")])
    run_step("Cold Memory Bank & SQLite N-gram/Pattern Index", [py, str(HERE / "build_cold_memory.py")])


if __name__ == "__main__":
    main()
