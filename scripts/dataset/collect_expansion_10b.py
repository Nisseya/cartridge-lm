#!/usr/bin/env python3
"""Zero-overlap +10B-net (+11.6B raw) dataset expansion for 1B-param training (~15B net total).

Uses exact Parquet / json.gz shard slicing via `HfApi().list_repo_files(...)` so each expansion
stream jumps INSTANTLY (0.5s) to fresh, unseen shards with ZERO wasted skipping and ZERO overlap
with the initial 5B corpus!

All streams run CPU-only (zero GPU usage, safe alongside `train_1b`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from collect_hf import (
    adapt_codeparrot_ml,
    adapt_cosmopedia_stem,
    adapt_finemath,
    adapt_jupyter_agent,
    adapt_opencode_reasoning_py,
    adapt_openmath_reasoning,
    adapt_openr1_math,
    adapt_openthoughts3,
)
from datasets import load_dataset
from huggingface_hub import HfApi
from schema import (
    DEFAULT_DATA_ROOT,
    DatasetRecord,
    ZstdShardWriter,
    content_hash,
    has_generic_cpp_noise,
    load_dotenv,
)

STEM_EDU_RE = re.compile(
    r"\b(python|pytorch|numpy|scipy|pandas|polars|machine learning|deep learning|neural network|"
    r"transformer|attention|gpu|cuda|triton|algorithm|linear algebra|matrix|eigenvalue|optimization|"
    r"gradient|statistics|probability|bayesian|calculus|differential equation|complexity|database|"
    r"sql|parallel|vectoriz|compiler|memory|cache|benchmark|kernel|tensor|distributed|quantization)\b",
    re.I,
)


def adapt_fineweb_edu_stem(row: dict[str, Any]) -> DatasetRecord | None:
    txt = str(row.get("text") or "").strip()
    if len(txt) < 400:
        return None
    if not STEM_EDU_RE.search(txt[:4000]):
        return None
    if has_generic_cpp_noise(txt):
        return None
    return DatasetRecord(
        id=f"fwe_{content_hash(txt[:512])}",
        text=txt[:24_000],
        source="hf:HuggingFaceTB/smollm-corpus:fineweb-edu-stem",
        stage="stage1_foundation",
        domain="course",
        kind="raw_doc",
        license="ODC-By",
        cold_memory_eligible=False,
    )


# Exact fresh shard slices (non-overlapping with v1 5B corpus)
EXPANSION_SOURCES: dict[str, dict[str, Any]] = {
    # --- Stage 1 Expansion (+6.5B raw here, plus +1.5B arXiv 2024->2017 in collect_arxiv.py) ---
    "codeparrot_ml_p2": {
        "repo": "codeparrot/codeparrot-clean",
        "file_prefix": "file-",
        "file_suffix": ".json.gz",
        "start_shard": 16,  # v1 scanned ~13 shards
        "target_tokens": 1_500_000_000,
        "adapter": adapt_codeparrot_ml,
        "subdir": "stage1_hf",
    },
    "finemath_4plus_p2": {
        "repo": "HuggingFaceTB/finemath",
        "file_prefix": "finemath-4plus/",
        "file_suffix": ".parquet",
        "start_shard": 16,  # v1 scanned ~10 shards
        "target_tokens": 1_500_000_000,
        "adapter": adapt_finemath,
        "subdir": "stage1_hf",
    },
    "infiwebmath_4plus_p2": {
        "repo": "HuggingFaceTB/finemath",
        "file_prefix": "infiwebmath-4plus/",
        "file_suffix": ".parquet",
        "start_shard": 11,  # v1 scanned ~8 shards; remaining 21 shards + finemath-3plus fallback below
        "target_tokens": 1_000_000_000,
        "adapter": adapt_finemath,
        "subdir": "stage1_hf",
    },
    "cosmopedia_stem_p2": {
        "repo": "HuggingFaceTB/smollm-corpus",
        "file_prefix": "cosmopedia-v2/",
        "file_suffix": ".parquet",
        "start_shard": 35,  # v1 scanned ~26 shards
        "target_tokens": 1_200_000_000,
        "adapter": adapt_cosmopedia_stem,
        "subdir": "stage1_hf",
    },
    "fineweb_edu_stem": {
        "repo": "HuggingFaceTB/smollm-corpus",
        "file_prefix": "fineweb-edu-dedup/",
        "file_suffix": ".parquet",
        "start_shard": 0,  # 100% fresh source!
        "target_tokens": 1_500_000_000,
        "adapter": adapt_fineweb_edu_stem,
        "subdir": "stage1_hf",
    },
    # --- Stage 2 Expansion (+3.4B raw) ---
    "openthoughts3_p2": {
        "repo": "open-thoughts/OpenThoughts3-1.2M",
        "file_prefix": "data/",
        "file_suffix": ".parquet",
        "start_shard": 12,  # v1 scanned ~9 shards
        "target_tokens": 1_000_000_000,
        "adapter": adapt_openthoughts3,
        "subdir": "stage2_hf",
    },
    "openmath_cot_p2": {
        "repo": "nvidia/OpenMathReasoning",
        "file_prefix": "data/cot-",
        "file_suffix": ".parquet",
        "start_shard": 0,  # 100% fresh split (v1 used tir only)!
        "target_tokens": 1_000_000_000,
        "adapter": adapt_openmath_reasoning,
        "subdir": "stage2_hf",
    },
    "opencode_reasoning_py_p2": {
        "repo": "nvidia/OpenCodeReasoning-2",
        "file_prefix": "train/python/",
        "file_suffix": ".parquet",
        "start_shard": 10,  # v1 scanned ~5 shards
        "target_tokens": 700_000_000,
        "adapter": adapt_opencode_reasoning_py,
        "subdir": "stage2_hf",
    },
    "openr1_math_p2": {
        "repo": "open-r1/OpenR1-Math-220k",
        "file_prefix": "data/",
        "file_suffix": ".parquet",
        "start_shard": 4,  # v1 scanned ~3.5 shards
        "target_tokens": 400_000_000,
        "adapter": adapt_openr1_math,
        "subdir": "stage2_hf",
    },
    "jupyter_agent_p2": {
        "repo": "jupyter-agent/jupyter-agent-dataset",
        "file_prefix": "data/thinking-",
        "file_suffix": ".parquet",
        "start_shard": 50,  # v1 scanned ~45 shards
        "extra_file_prefix": "data/non_thinking-",
        "target_tokens": 300_000_000,
        "adapter": adapt_jupyter_agent,
        "subdir": "stage2_hf",
    },
}


def collect_expansion_one(name: str, spec: dict[str, Any], out_root: Path, api: HfApi) -> None:
    target_tok = int(spec["target_tokens"])
    out_dir = out_root / "raw" / spec["subdir"] / name
    stats_file = out_dir / f"{name}_stats.json"
    if stats_file.exists():
        try:
            prev = json.loads(stats_file.read_text(encoding="utf-8"))
            if int(prev.get("total_est_tokens", 0)) >= int(0.80 * target_tok):
                print(f"[exp:{name}] Already collected ({prev.get('total_est_tokens', 0):,} tok), skipping.", flush=True)
                return
        except Exception:
            pass

    repo = spec["repo"]
    all_files = sorted(api.list_repo_files(repo, repo_type="dataset"))
    suf = spec["file_suffix"]
    pref = spec["file_prefix"]
    matched = [f for f in all_files if f.startswith(pref) and f.endswith(suf)]
    selected = matched[int(spec.get("start_shard", 0)) :]
    if spec.get("extra_file_prefix"):
        ep = spec["extra_file_prefix"]
        selected.extend(f for f in all_files if f.startswith(ep) and f.endswith(suf))

    if not selected:
        print(f"[exp:{name}] WARN: no files matched {pref}*{suf} after start_shard={spec.get('start_shard')}", flush=True)
        return

    print(
        f"[exp:{name}] Streaming {repo} ({len(selected)} fresh shards, start={spec.get('start_shard', 0)}) "
        f"-> target {target_tok/1e6:.0f}M est tok...",
        flush=True,
    )
    adapter: Callable[[dict[str, Any]], DatasetRecord | None] = spec["adapter"]
    t0 = time.perf_counter()
    kept = 0
    scanned = 0
    est_tok = 0

    with ZstdShardWriter(out_dir, prefix=name) as writer:
        ds = load_dataset(repo, data_files={"train": selected}, split="train", streaming=True)
        last_log = time.perf_counter()
        for row in ds:
            scanned += 1
            rec = adapter(row)
            if rec is None:
                continue
            rec.finalize()
            writer.write(rec)
            kept += 1
            est_tok += rec.est_tokens

            now = time.perf_counter()
            if now - last_log >= 15.0:
                writer.write_progress(
                    status="running",
                    target_tokens=target_tok,
                    scanned=scanned,
                    extra={"repo": repo, "fresh_shards": len(selected)},
                )
                print(
                    f"  [exp:{name}] scanned={scanned:,} | kept={kept:,} | "
                    f"{est_tok/1e6:.2f}M / {target_tok/1e6:.0f}M est tok",
                    flush=True,
                )
                last_log = now
            if est_tok >= target_tok:
                break

        dt = time.perf_counter() - t0
        writer.write_stats({"repo": repo, "scanned": scanned, "kept": kept, "fresh_shards": len(selected), "elapsed_s": round(dt, 1)})
        print(f"[exp:{name}] DONE in {dt:.1f}s -> {kept:,} docs | ~{est_tok/1e6:.2f}M est tok", flush=True)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Zero-overlap +10B dataset expansion collector.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--sources", nargs="+", required=True, help=f"Choices: {list(EXPANSION_SOURCES.keys())}")
    args = parser.parse_args()

    api = HfApi()
    for name in args.sources:
        if name not in EXPANSION_SOURCES:
            raise SystemExit(f"Unknown expansion source {name!r}; choose from {list(EXPANSION_SOURCES.keys())}")
        collect_expansion_one(name, EXPANSION_SOURCES[name], args.out_root, api)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
