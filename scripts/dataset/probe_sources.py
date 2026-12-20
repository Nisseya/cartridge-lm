#!/usr/bin/env python3
"""Fast probe of live HuggingFace datasets & GitHub knowledge/code repos.

Uses HuggingFace's `datasets-server` REST API (`/splits` + `/first-rows`, 15s timeout per repo)
to inspect exact configs, splits, row counts, and columns in ~15 seconds total without stalling
on huge Parquet index trees.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

HF_CANDIDATES: list[dict[str, Any]] = [
    # --- Stage 3: Kernels Triton / PyTorch / GPU Optimization ---
    {"name": "kernelbook", "repo": "GPUMODE/KernelBook", "config": None, "stage": "stage3_verified"},
    {"name": "kernelbench_eval", "repo": "ScalingIntelligence/KernelBench", "config": None, "stage": "eval_holdout"},
    {"name": "kernelbook_multiturn", "repo": "ppbhatt500/kernelbook-triton-multiturn-reasoning-traces", "config": None, "stage": "stage3_verified"},
    {"name": "drkernel_coldstart", "repo": "hkust-nlp/drkernel-coldstart-8k", "config": None, "stage": "stage3_verified"},
    {"name": "drkernel_rl", "repo": "hkust-nlp/drkernel-rl-data", "config": None, "stage": "stage3_verified"},
    {"name": "datakernelbench", "repo": "kerneldf/datakernelbench", "config": None, "stage": "stage3_verified"},
    # --- Stage 2: Open-Weights Reasoning (Python + Math + Data Science + Perf) ---
    {"name": "opencode_reasoning_2", "repo": "nvidia/OpenCodeReasoning-2", "config": None, "stage": "stage2_annealing"},
    {"name": "openthoughts3", "repo": "open-thoughts/OpenThoughts3-1.2M", "config": None, "stage": "stage2_annealing"},
    {"name": "openr1_math", "repo": "open-r1/OpenR1-Math-220k", "config": "default", "stage": "stage2_annealing"},
    {"name": "openmath_reasoning", "repo": "nvidia/OpenMathReasoning", "config": None, "stage": "stage2_annealing"},
    {"name": "jupyter_agent", "repo": "jupyter-agent/jupyter-agent-dataset", "config": None, "stage": "stage2_annealing"},
    {"name": "swe_perf", "repo": "SWE-Perf/SWE-Perf", "config": None, "stage": "stage2_annealing"},
    {"name": "efficodebench", "repo": "JinNian0072/efficodebench-dataset", "config": None, "stage": "stage2_annealing"},
    # --- Stage 1: arXiv Markdown + Python Code + Math + STEM Textbooks ---
    {"name": "arxiv_markdown_cs", "repo": "ragarwal/arxiv-markdown", "config": "cs", "stage": "stage1_foundation"},
    {"name": "arxiv_by_subject", "repo": "permutans/arxiv-papers-by-subject", "config": None, "stage": "stage1_foundation"},
    {"name": "opc_annealing", "repo": "OpenCoder-LLM/opc-annealing-corpus", "config": "algorithmic_corpus", "stage": "stage1_foundation"},
    {"name": "codeparrot_clean", "repo": "codeparrot/codeparrot-clean", "config": None, "stage": "stage1_foundation"},
    {"name": "finemath_4plus", "repo": "HuggingFaceTB/finemath", "config": "finemath-4plus", "stage": "stage1_foundation"},
    {"name": "infiwebmath_4plus", "repo": "HuggingFaceTB/finemath", "config": "infiwebmath-4plus", "stage": "stage1_foundation"},
    {"name": "cosmopedia_v2", "repo": "HuggingFaceTB/smollm-corpus", "config": "cosmopedia-v2", "stage": "stage1_foundation"},
]

GITHUB_REPOS: list[str] = [
    "jax-ml/scaling-book",
    "huggingface/ultrascale-playbook",
    "modal-labs/gpu-glossary",
    "lilianweng/lilianweng.github.io",
    "huggingface/blog",
    "gpu-mode/lectures",
    "srush/Triton-Puzzles",
    "srush/GPU-Puzzles",
    "rasbt/LLMs-from-scratch",
    "rasbt/reasoning-from-scratch",
    "karpathy/nn-zero-to-hero",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-R1",
    "deepseek-ai/DeepGEMM",
    "triton-lang/triton",
    "linkedin/Liger-Kernel",
    "fla-org/flash-linear-attention",
    "unslothai/unsloth",
    "pytorch/tutorials",
    "vllm-project/vllm",
    "pola-rs/polars",
    "duckdb/duckdb-web",
    "numpy/numpy",
    "scipy/scipy",
    "numba/numba",
    "scikit-learn/scikit-learn",
    "dmlc/xgboost",
]


def _get_json(url: str, timeout: int = 15) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "rsilab-dataset-probe/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def probe_hf_dataset(item: dict[str, Any], api: HfApi) -> dict[str, Any]:
    repo = item["repo"]
    req_cfg = item["config"]
    res: dict[str, Any] = {
        "name": item["name"],
        "repo": repo,
        "requested_config": req_cfg,
        "stage": item["stage"],
        "ok": False,
    }
    t0 = time.perf_counter()
    try:
        info = api.dataset_info(repo)
        res["gated"] = bool(getattr(info, "gated", False))
        res["downloads"] = getattr(info, "downloads", None)
        res["license"] = info.card_data.license if info.card_data else None
        if res["gated"]:
            res["error"] = "gated"
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            return res
    except Exception as e:
        res["error"] = f"info: {type(e).__name__}: {str(e)[:120]}"
        res["elapsed_s"] = round(time.perf_counter() - t0, 2)
        return res

    q_ds = urllib.parse.quote(repo, safe="")
    try:
        splits_data = _get_json(f"https://datasets-server.huggingface.co/splits?dataset={q_ds}", timeout=15)
        splits = splits_data.get("splits", [])
        configs = sorted({s["config"] for s in splits})
        res["configs"] = configs[:12]
        use_cfg = req_cfg if req_cfg in configs else (configs[0] if configs else "default")
        cfg_splits = [s["split"] for s in splits if s["config"] == use_cfg]
        use_split = "train" if "train" in cfg_splits else (cfg_splits[0] if cfg_splits else "train")
        res["resolved_config"] = use_cfg
        res["splits"] = cfg_splits

        q_cfg = urllib.parse.quote(use_cfg, safe="")
        q_sp = urllib.parse.quote(use_split, safe="")
        size_data = _get_json(
            f"https://datasets-server.huggingface.co/size?dataset={q_ds}&config={q_cfg}&split={q_sp}",
            timeout=15,
        )
        res["num_rows"] = size_data.get("size", {}).get("split", {}).get("num_rows")

        rows_data = _get_json(
            f"https://datasets-server.huggingface.co/first-rows?dataset={q_ds}&config={q_cfg}&split={q_sp}",
            timeout=15,
        )
        features = rows_data.get("features", [])
        res["columns"] = [f["name"] for f in features]
        res["ok"] = True
    except Exception as e:
        # Fallback: repo exists & not gated, maybe parquet viewer unavailable -> still note repo files
        res["error"] = f"viewer: {type(e).__name__}: {str(e)[:140]}"
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return res


def probe_github_repo(slug: str) -> dict[str, Any]:
    url = f"https://github.com/{slug}.git"
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            ["git", "ls-remote", "--heads", url],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        ok = proc.returncode == 0 and bool(proc.stdout.strip())
        return {
            "repo": slug,
            "ok": ok,
            "error": None if ok else (proc.stderr.strip()[:120] or f"rc={proc.returncode}"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    except Exception as e:
        return {"repo": slug, "ok": False, "error": str(e)[:120], "elapsed_s": round(time.perf_counter() - t0, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast probe of live HuggingFace & GitHub sources.")
    parser.add_argument("--out", type=Path, default=Path("data/kernel-ds-5b/source_probe.json"))
    args = parser.parse_args()

    api = HfApi()
    report: dict[str, Any] = {"hf": [], "github": []}

    print("=== Probing HuggingFace Datasets (parallel) ===", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        hf_futs = {ex.submit(probe_hf_dataset, item, api): item["name"] for item in HF_CANDIDATES}
        by_name: dict[str, dict[str, Any]] = {}
        for fut in as_completed(hf_futs):
            r = fut.result()
            by_name[r["name"]] = r
    for item in HF_CANDIDATES:
        r = by_name[item["name"]]
        report["hf"].append(r)
        if r["ok"]:
            rows_s = f"{r['num_rows']:,}" if isinstance(r.get("num_rows"), int) else "?"
            print(
                f"  [OK  ] {r['name']:22s} | {r['repo']:48s} | cfg={str(r.get('resolved_config')):18s} | rows={rows_s:>10s} | cols={r.get('columns', [])[:6]}",
                flush=True,
            )
        else:
            print(f"  [FAIL] {r['name']:22s} | {r['repo']:48s} | {r.get('error', '')}", flush=True)

    print("\n=== Probing GitHub Repos (parallel) ===", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        gh_futs = {ex.submit(probe_github_repo, slug): slug for slug in GITHUB_REPOS}
        gh_by_slug: dict[str, dict[str, Any]] = {}
        for fut in as_completed(gh_futs):
            r = fut.result()
            gh_by_slug[r["repo"]] = r
    for slug in GITHUB_REPOS:
        r = gh_by_slug[slug]
        report["github"].append(r)
        tag = "OK  " if r["ok"] else "FAIL"
        extra = "" if r["ok"] else f" ({r.get('error', '')})"
        print(f"  [{tag}] {slug}{extra}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    hf_ok = sum(1 for x in report["hf"] if x["ok"])
    gh_ok = sum(1 for x in report["github"] if x["ok"])
    print(f"\nSaved {args.out} | HF: {hf_ok}/{len(report['hf'])} OK | GitHub: {gh_ok}/{len(report['github'])} OK", flush=True)


if __name__ == "__main__":
    main()
