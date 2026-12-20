#!/usr/bin/env python3
"""Multi-stage HuggingFace dataset collector (Python/Triton-first, zero generic C++).

Collects verified open-source / open-weights datasets across all 3 training stages + strict eval holdout:
  - eval_holdout      : `ScalingIntelligence/KernelBench` (NEVER mixed into train!)
  - stage3_verified   : `GPUMODE/KernelBook`, `ppbhatt500/kernelbook-triton-multiturn-reasoning-traces`,
                        `hkust-nlp/drkernel-coldstart-8k`, `kerneldf/datakernelbench`
  - stage2_annealing  : `nvidia/OpenCodeReasoning-2` (Python split ONLY), `open-thoughts/OpenThoughts3-1.2M`
                        (code/math/science, no C++), `open-r1/OpenR1-Math-220k`,
                        `jupyter-agent/jupyter-agent-dataset` (`thinking` split), `SWE-Perf/SWE-Perf`
  - stage1_foundation : `OpenCoder-LLM/opc-annealing-corpus` (Python), `codeparrot/codeparrot-clean`
                        (ML/DS-prioritized clean Python), `HuggingFaceTB/finemath` (`finemath-4plus`,
                        `infiwebmath-4plus`), `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2` STEM/CS)

All outputs are stored tokenizer-agnostically as `.jsonl.zst` shards.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from datasets import load_dataset
from schema import (
    DEFAULT_DATA_ROOT,
    DatasetRecord,
    ZstdShardWriter,
    content_hash,
    format_reasoning_block,
    has_generic_cpp_noise,
    is_clean_python,
    load_dotenv,
    ml_ds_relevance_score,
)

STEM_COSMO_RE = re.compile(
    r"\b(python|pytorch|numpy|scipy|pandas|polars|machine learning|deep learning|neural network|"
    r"gpu|cuda|triton|algorithm|linear algebra|matrix|optimization|gradient|statistics|probability|"
    r"calculus|complexity|database|sql|parallel|vectoriz|compiler|memory|cache|benchmark)\b",
    re.I,
)


def _format_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "user").lower()
        val = str(m.get("content") or m.get("value") or "").strip()
        if not val:
            continue
        parts.append(f"<|{role}|>\n{val}\n<|/{role}|>")
    return "\n\n".join(parts)


# --- Per-source row adapters -> DatasetRecord | None ---


def adapt_kernelbench_eval(row: dict[str, Any]) -> DatasetRecord | None:
    code = str(row.get("code") or "").strip()
    if not code:
        return None
    level = row.get("level", "")
    name = row.get("name", "")
    pid = row.get("problem_id", "")
    text = f"# KernelBench Holdout | Level {level} | Problem {pid}: {name}\n\n```python\n{code}\n```"
    return DatasetRecord(
        id=f"kb_L{level}_{pid}_{content_hash(code, 8)}",
        text=text,
        source="hf:ScalingIntelligence/KernelBench",
        stage="eval_holdout",
        domain="triton_kernel",
        kind="raw_doc",
        license="MIT",
        overlaps_kernelbench=True,
        cold_memory_eligible=False,
        meta={"level": level, "problem_id": pid, "name": name},
    )


def adapt_kernelbook(row: dict[str, Any]) -> DatasetRecord | None:
    py_code = str(row.get("python_code") or "").strip()
    tri_code = str(row.get("triton_code") or row.get("original_triton_code") or "").strip()
    if len(py_code) < 80 or len(tri_code) < 120:
        return None
    entry = str(row.get("entry_point") or row.get("module_name") or "Model")
    repo = str(row.get("repo_name") or "")
    text = format_reasoning_block(
        domain="triton_kernel",
        pattern="pytorch_to_triton",
        problem=f"Translate PyTorch module `{entry}` (from `{repo}`) into an equivalent fused Triton GPU implementation.\n\n```python\n{py_code[:10_000]}\n```",
        analysis="Analyze memory access patterns, elementwise/reduction fusion opportunities, and tensor shapes/strides for Triton lowering.",
        plan="1. Identify fusible subgraphs.\n2. Emit coalesced `@triton.jit` kernels with safe masking.\n3. Preserve exact output shapes and dtypes.",
        solution=f"```python\n{tri_code[:14_000]}\n```",
        verify=f"source=GPUMODE/KernelBook | entry_point={entry}",
        hw="gpu",
        verified=True,
    )
    return DatasetRecord(
        id=f"kbook_{content_hash(py_code + tri_code)}",
        text=text,
        source="hf:GPUMODE/KernelBook",
        stage="stage3_verified",
        domain="triton_kernel",
        kind="reasoning_block",
        license="MIT",
        verified=True,
        overlaps_kernelbench=False,
        cold_memory_eligible=True,
        meta={"repo": repo, "entry_point": entry},
    )


def adapt_kernelbook_multiturn(row: dict[str, Any]) -> DatasetRecord | None:
    py_code = str(row.get("pytorch_code") or "").strip()
    tri_code = str(row.get("final_triton_code") or "").strip()
    if len(py_code) < 80 or len(tri_code) < 120:
        return None
    # Preserve multi-turn reasoning trace if present in row
    trace = ""
    for col in ("full_messages", "messages", "turns", "trajectory", "reasoning", "model_reasoning"):
        v = row.get(col)
        if isinstance(v, list) and v:
            trace = _format_messages(v)
            break
        if isinstance(v, str) and len(v) > 100:
            trace = v
            break
    turns = row.get("num_turns", "")
    stop = str(row.get("stop_reason") or "")
    text = format_reasoning_block(
        domain="triton_kernel",
        pattern="triton_multiturn_refinement",
        problem=f"Convert and iteratively optimize the following PyTorch code into Triton:\n\n```python\n{py_code[:8000]}\n```",
        analysis=(trace[:12_000] if trace else f"Multi-turn compiler-in-the-loop refinement ({turns} turns, stop={stop})."),
        plan="Iteratively compile, verify numerical correctness, diagnose kernel errors/bottlenecks, and refine the Triton kernel.",
        solution=f"```python\n{tri_code[:12_000]}\n```",
        verify=f"turns={turns} | stop_reason={stop}",
        hw="gpu",
        verified=("success" in stop.lower() or "pass" in stop.lower()),
    )
    return DatasetRecord(
        id=f"kbmt_{content_hash(str(row.get('sample_key', '')) + tri_code[:256])}",
        text=text,
        source="hf:ppbhatt500/kernelbook-triton-multiturn-reasoning-traces",
        stage="stage3_verified",
        domain="triton_kernel",
        kind="reasoning_block",
        license="open-weights",
        verified=("success" in stop.lower() or "pass" in stop.lower()),
        overlaps_kernelbench=False,
        cold_memory_eligible=True,
        meta={"num_turns": turns, "stop_reason": stop},
    )


def adapt_drkernel(row: dict[str, Any]) -> DatasetRecord | None:
    msgs = _format_messages(row.get("messages"))
    if len(msgs) < 300:
        return None
    if has_generic_cpp_noise(msgs):
        return None
    speedup = row.get("final_speedup")
    entry = str(row.get("entry_point") or "")
    repo = str(row.get("repo_name") or "")
    header = f"# Dr.Kernel Triton Trace | entry={entry} | repo={repo} | final_speedup={speedup}\n\n"
    is_fast = isinstance(speedup, (int, float)) and speedup >= 1.0
    return DatasetRecord(
        id=f"drk_{content_hash(str(row.get('uuid', '')) + msgs[:256])}",
        text=header + msgs[:24_000],
        source="hf:hkust-nlp/drkernel-coldstart-8k",
        stage="stage3_verified",
        domain="triton_kernel",
        kind="qa_trace",
        license="open-weights",
        verified=is_fast,
        overlaps_kernelbench=False,
        cold_memory_eligible=is_fast,
        meta={"final_speedup": speedup, "entry_point": entry, "repo": repo},
    )


def adapt_datakernelbench(row: dict[str, Any]) -> DatasetRecord | None:
    sql = str(row.get("sql") or "").strip()
    torchplan = str(row.get("torchplan") or "").strip()
    triton_full = str(row.get("triton_full") or "").strip()
    if not sql or len(triton_full) < 100:
        return None
    qid = str(row.get("query_id") or "")
    text = format_reasoning_block(
        domain="ds_opt",
        pattern="sql_to_triton_analytical",
        problem=f"Compile analytical SQL query `{qid}` into a high-performance PyTorch/Triton GPU execution plan.\n\n```sql\n{sql[:4000]}\n```",
        analysis=f"TorchPlan operator graph:\n```python\n{torchplan[:6000]}\n```",
        plan="Fuse filter, projection, hash-join/aggregation operators into GPU-accelerated Triton kernels minimizing intermediate materialization.",
        solution=f"```python\n{triton_full[:12_000]}\n```",
        verify=f"source=kerneldf/datakernelbench | query_id={qid}",
        hw="gpu",
        verified=True,
    )
    return DatasetRecord(
        id=f"dkb_{content_hash(qid + triton_full[:256])}",
        text=text,
        source="hf:kerneldf/datakernelbench",
        stage="stage3_verified",
        domain="ds_opt",
        kind="reasoning_block",
        license="open-weights",
        verified=True,
        overlaps_kernelbench=False,
        cold_memory_eligible=True,
        meta={"query_id": qid},
    )


def adapt_opencode_reasoning_py(row: dict[str, Any]) -> DatasetRecord | None:
    q = str(row.get("question") or "").strip()
    r1 = str(row.get("r1_generation") or "").strip()
    sol = str(row.get("solution") or "").strip()
    crit = str(row.get("qwq_critique") or "").strip()
    judgement = str(row.get("judgement") or "").lower()
    if judgement and judgement != "right":
        return None
    body = r1 if len(r1) >= 350 else sol
    if len(body) < 350 or has_generic_cpp_noise(body):
        return None
    if len(q) >= 60 and q != "-":
        text = f"<|problem|>\n{q[:4000]}\n<|/problem|>\n\n<|reasoning_and_solution|>\n{body[:18_000]}\n<|/reasoning_and_solution|>"
    else:
        # OpenCodeReasoning-2 omits raw prompt (`question == '-'`), while r1_generation restates & solves it in Python.
        text = f"# Verified Python Algorithmic Reasoning Trace (DeepSeek-R1)\n\n{body[:18_000]}"
        if len(crit) >= 200 and not has_generic_cpp_noise(crit):
            text += f"\n\n## Verification Critique\n{crit[:4000]}"
    return DatasetRecord(
        id=f"ocr2_{content_hash(body[:512])}",
        text=text,
        source="hf:nvidia/OpenCodeReasoning-2:python",
        stage="stage2_annealing",
        domain="code_reasoning",
        kind="qa_trace",
        license="CC-BY-4.0",
        verified=True,
        overlaps_kernelbench=False,
        cold_memory_eligible=(ml_ds_relevance_score(text) >= 2),
        meta={"difficulty": row.get("difficulty"), "pass_rate": row.get("pass_rate")},
    )


def adapt_openthoughts3(row: dict[str, Any]) -> DatasetRecord | None:
    dom = str(row.get("domain") or "").lower()
    if dom and dom not in ("code", "math", "science"):
        return None
    conv = _format_messages(row.get("conversations"))
    if len(conv) < 350 or has_generic_cpp_noise(conv):
        return None
    mapped_dom = "code_reasoning" if dom == "code" else "math_reasoning"
    return DatasetRecord(
        id=f"ot3_{content_hash(conv[:512])}",
        text=conv[:20_000],
        source="hf:open-thoughts/OpenThoughts3-1.2M",
        stage="stage2_annealing",
        domain=mapped_dom,
        kind="qa_trace",
        license="Apache-2.0",
        verified=False,
        overlaps_kernelbench=False,
        cold_memory_eligible=(ml_ds_relevance_score(conv) >= 3),
        meta={"ot_domain": dom, "ot_source": row.get("source")},
    )


def adapt_openr1_math(row: dict[str, Any]) -> DatasetRecord | None:
    prob = str(row.get("problem") or "").strip()
    gens = row.get("generations")
    sol = ""
    if isinstance(gens, list) and gens:
        sol = str(gens[0]).strip()
    if not sol:
        sol = str(row.get("solution") or "").strip()
    if len(prob) < 40 or len(sol) < 200:
        return None
    text = f"<|problem|>\n{prob[:4000]}\n<|/problem|>\n\n<|reasoning_and_solution|>\n{sol[:16_000]}\n<|/reasoning_and_solution|>"
    return DatasetRecord(
        id=f"or1m_{content_hash(prob[:256] + sol[:256])}",
        text=text,
        source="hf:open-r1/OpenR1-Math-220k",
        stage="stage2_annealing",
        domain="math_reasoning",
        kind="qa_trace",
        license="Apache-2.0",
        verified=True,
        overlaps_kernelbench=False,
        cold_memory_eligible=False,
        meta={"problem_type": row.get("problem_type")},
    )


def adapt_jupyter_agent(row: dict[str, Any]) -> DatasetRecord | None:
    for col in ("messages", "conversations", "trajectory"):
        if col in row and isinstance(row[col], list):
            txt = _format_messages(row[col])
            break
    else:
        txt = str(row.get("text") or row.get("notebook") or "").strip()
    if len(txt) < 350 or has_generic_cpp_noise(txt):
        return None
    return DatasetRecord(
        id=f"jupa_{content_hash(txt[:512])}",
        text=txt[:22_000],
        source="hf:jupyter-agent/jupyter-agent-dataset",
        stage="stage2_annealing",
        domain="ds_opt",
        kind="notebook",
        license="Apache-2.0",
        verified=True,
        overlaps_kernelbench=False,
        cold_memory_eligible=(ml_ds_relevance_score(txt) >= 2),
    )


def adapt_swe_perf(row: dict[str, Any]) -> DatasetRecord | None:
    patch = str(row.get("patch") or "").strip()
    repo = str(row.get("repo") or "")
    if len(patch) < 120 or has_generic_cpp_noise(patch):
        return None
    desc = str(row.get("problem_statement") or row.get("hints_text") or "").strip()
    text = (
        f"# SWE-Perf Python Performance Patch | Repo: {repo}\n\n"
        f"{desc[:3000]}\n\n"
        f"## Performance Patch\n```diff\n{patch[:12_000]}\n```"
    )
    return DatasetRecord(
        id=f"swep_{content_hash(str(row.get('instance_id', '')) + patch[:256])}",
        text=text,
        source="hf:SWE-Perf/SWE-Perf",
        stage="stage2_annealing",
        domain="git_perf_diff",
        kind="perf_diff",
        license="MIT",
        verified=True,
        overlaps_kernelbench=False,
        cold_memory_eligible=True,
        meta={"repo": repo, "instance_id": row.get("instance_id")},
    )


def adapt_opc_annealing_py(row: dict[str, Any]) -> DatasetRecord | None:
    lang = str(row.get("lang") or "").lower()
    if lang and "python" not in lang:
        return None
    txt = str(row.get("text") or "").strip()
    if len(txt) < 250 or has_generic_cpp_noise(txt):
        return None
    return DatasetRecord(
        id=f"opc_{content_hash(txt[:512])}",
        text=txt[:24_000],
        source="hf:OpenCoder-LLM/opc-annealing-corpus",
        stage="stage1_foundation",
        domain="python_code",
        kind="raw_doc",
        license="open-weights",
        cold_memory_eligible=(ml_ds_relevance_score(txt) >= 3),
    )


def adapt_codeparrot_ml(row: dict[str, Any]) -> DatasetRecord | None:
    txt = str(row.get("content") or "")
    if not is_clean_python(txt):
        return None
    rel = ml_ds_relevance_score(txt)
    # Keep 100% of ML/DS/HPC Python files, and keep general clean Python deterministically at ~25%
    if rel == 0 and (hash(txt[:128]) & 3) != 0:
        return None
    repo = str(row.get("repo_name") or "")
    path = str(row.get("path") or "")
    full = f"# Repo: {repo} | File: {path}\n{txt.strip()}"
    return DatasetRecord(
        id=f"cp_{content_hash(full[:512])}",
        text=full,
        source="hf:codeparrot/codeparrot-clean",
        stage="stage1_foundation",
        domain="python_code",
        kind="raw_doc",
        license=str(row.get("license") or "permissive"),
        cold_memory_eligible=(rel >= 3),
        meta={"repo": repo, "path": path, "ml_score": rel},
    )


def adapt_openmath_reasoning(row: dict[str, Any]) -> DatasetRecord | None:
    prob = str(row.get("problem") or "").strip()
    sol = str(row.get("generated_solution") or "").strip()
    if len(prob) < 40 or len(sol) < 200 or has_generic_cpp_noise(sol):
        return None
    mode = str(row.get("inference_mode") or "tir")
    text = f"<|problem|>\n{prob[:4000]}\n<|/problem|>\n\n<|reasoning_and_solution|>\n{sol[:18_000]}\n<|/reasoning_and_solution|>"
    return DatasetRecord(
        id=f"omr_{content_hash(prob[:256] + sol[:256])}",
        text=text,
        source=f"hf:nvidia/OpenMathReasoning:{mode}",
        stage="stage2_annealing",
        domain="math_reasoning",
        kind="qa_trace",
        license="CC-BY-4.0",
        verified=True,
        overlaps_kernelbench=False,
        cold_memory_eligible=(ml_ds_relevance_score(sol) >= 2),
        meta={"inference_mode": mode, "problem_type": row.get("problem_type")},
    )


def adapt_finemath(row: dict[str, Any]) -> DatasetRecord | None:
    txt = str(row.get("text") or "").strip()
    if len(txt) < 250:
        return None
    return DatasetRecord(
        id=f"fm_{content_hash(txt[:512])}",
        text=txt[:24_000],
        source="hf:HuggingFaceTB/finemath",
        stage="stage1_foundation",
        domain="math_reasoning",
        kind="raw_doc",
        license="ODC-By",
        cold_memory_eligible=False,
    )


def adapt_cosmopedia_stem(row: dict[str, Any]) -> DatasetRecord | None:
    txt = str(row.get("text") or "").strip()
    if len(txt) < 400:
        return None
    if len(set(m.group(0).lower() for m in STEM_COSMO_RE.finditer(txt[:4000]))) < 2:
        return None
    if has_generic_cpp_noise(txt):
        return None
    return DatasetRecord(
        id=f"cosmo_{content_hash(txt[:512])}",
        text=txt[:24_000],
        source="hf:HuggingFaceTB/smollm-corpus:cosmopedia-v2",
        stage="stage1_foundation",
        domain="course",
        kind="raw_doc",
        license="Apache-2.0",
        cold_memory_eligible=False,
    )


# Registry of all verified HuggingFace streams & their target 5B-scale token budgets
HF_SOURCES: dict[str, dict[str, Any]] = {
    # Eval holdout (100% isolated)
    "kernelbench_eval": {
        "repo": "ScalingIntelligence/KernelBench",
        "config": None,
        "split": "level_1",  # We also collect level_2, level_3 automatically
        "extra_splits": ["level_2", "level_3"],
        "target_tokens": 5_000_000,
        "adapter": adapt_kernelbench_eval,
        "subdir": "eval_holdout",
    },
    # Stage 3 — Verified Kernels & GPU/DS
    "kernelbook": {
        "repo": "GPUMODE/KernelBook",
        "config": None,
        "split": "train",
        "target_tokens": 120_000_000,
        "adapter": adapt_kernelbook,
        "subdir": "stage3_hf",
    },
    "kernelbook_multiturn": {
        "repo": "ppbhatt500/kernelbook-triton-multiturn-reasoning-traces",
        "config": None,
        "split": "train",
        "target_tokens": 80_000_000,
        "adapter": adapt_kernelbook_multiturn,
        "subdir": "stage3_hf",
    },
    "drkernel_coldstart": {
        "repo": "hkust-nlp/drkernel-coldstart-8k",
        "config": None,
        "split": "train",
        "target_tokens": 50_000_000,
        "adapter": adapt_drkernel,
        "subdir": "stage3_hf",
    },
    "datakernelbench": {
        "repo": "kerneldf/datakernelbench",
        "config": None,
        "split": "train",
        "target_tokens": 20_000_000,
        "adapter": adapt_datakernelbench,
        "subdir": "stage3_hf",
    },
    # Stage 2 — Open-Weights Reasoning & Perf (Python-only!)
    "opencode_reasoning_py": {
        "repo": "nvidia/OpenCodeReasoning-2",
        "config": None,
        "split": "python",
        "target_tokens": 300_000_000,
        "adapter": adapt_opencode_reasoning_py,
        "subdir": "stage2_hf",
    },
    "openthoughts3": {
        "repo": "open-thoughts/OpenThoughts3-1.2M",
        "config": None,
        "split": "train",
        "target_tokens": 450_000_000,
        "adapter": adapt_openthoughts3,
        "subdir": "stage2_hf",
    },
    "openr1_math": {
        "repo": "open-r1/OpenR1-Math-220k",
        "config": "default",
        "split": "train",
        "target_tokens": 250_000_000,
        "adapter": adapt_openr1_math,
        "subdir": "stage2_hf",
    },
    "jupyter_agent": {
        "repo": "jupyter-agent/jupyter-agent-dataset",
        "config": None,
        "split": "thinking",
        "target_tokens": 120_000_000,
        "adapter": adapt_jupyter_agent,
        "subdir": "stage2_hf",
    },
    "swe_perf": {
        "repo": "SWE-Perf/SWE-Perf",
        "config": None,
        "split": "test",
        "target_tokens": 20_000_000,
        "adapter": adapt_swe_perf,
        "subdir": "stage2_hf",
    },
    # Stage 1 — Foundation Python ML/DS, Math, STEM Textbooks
    "opc_annealing_py": {
        "repo": "OpenCoder-LLM/opc-annealing-corpus",
        "config": "algorithmic_corpus",
        "split": "train",
        "target_tokens": 350_000_000,
        "adapter": adapt_opc_annealing_py,
        "subdir": "stage1_hf",
    },
    "codeparrot_ml": {
        "repo": "codeparrot/codeparrot-clean",
        "config": None,
        "split": "train",
        "target_tokens": 850_000_000,
        "adapter": adapt_codeparrot_ml,
        "subdir": "stage1_hf",
    },
    "finemath_4plus": {
        "repo": "HuggingFaceTB/finemath",
        "config": "finemath-4plus",
        "split": "train",
        "target_tokens": 500_000_000,
        "adapter": adapt_finemath,
        "subdir": "stage1_hf",
    },
    "infiwebmath_4plus": {
        "repo": "HuggingFaceTB/finemath",
        "config": "infiwebmath-4plus",
        "split": "train",
        "target_tokens": 500_000_000,
        "adapter": adapt_finemath,
        "subdir": "stage1_hf",
    },
    "openmath_tir": {
        "repo": "nvidia/OpenMathReasoning",
        "config": None,
        "split": "tir",
        "extra_splits": ["cot"],
        "target_tokens": 400_000_000,
        "adapter": adapt_openmath_reasoning,
        "subdir": "stage2_hf",
    },
    "cosmopedia_stem": {
        "repo": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "split": "train",
        "target_tokens": 600_000_000,
        "adapter": adapt_cosmopedia_stem,
        "subdir": "stage1_hf",
    },
}


def collect_one(name: str, spec: dict[str, Any], out_root: Path, scale: float, max_docs: int) -> dict[str, Any]:
    target_tok = max(50_000, int(spec["target_tokens"] * scale))
    out_dir = out_root / "raw" / spec["subdir"] / name
    stats_file = out_dir / f"{name}_stats.json"
    if stats_file.exists() and scale >= 0.99:
        try:
            import json as _json
            prev = _json.loads(stats_file.read_text(encoding="utf-8"))
            if int(prev.get("total_est_tokens", 0)) >= int(0.80 * target_tok):
                print(f"[hf:{name}] Already collected ({prev.get('total_est_tokens', 0):,} tok), skipping.", flush=True)
                return {"name": name, "skipped": True}
        except Exception:
            pass

    splits = [spec["split"], *spec.get("extra_splits", [])]
    adapter: Callable[[dict[str, Any]], DatasetRecord | None] = spec["adapter"]
    t0 = time.perf_counter()
    kept = 0
    scanned = 0
    est_tok = 0

    with ZstdShardWriter(out_dir, prefix=name) as writer:
        for sp in splits:
            if est_tok >= target_tok or (max_docs and kept >= max_docs):
                break
            print(f"[hf:{name}] Streaming {spec['repo']} ({spec['config'] or 'default'}/{sp}) -> target {target_tok/1e6:.2f}M est tok...", flush=True)
            try:
                ds = load_dataset(spec["repo"], spec["config"], split=sp, streaming=True)
            except Exception as e:
                # Fallback to first available split if requested split name differs
                try:
                    ds_dict = load_dataset(spec["repo"], spec["config"], streaming=True)
                    first_sp = next(iter(ds_dict.keys()))
                    print(f"  [INFO] Split '{sp}' unavailable ({e}); using '{first_sp}'", flush=True)
                    ds = ds_dict[first_sp]
                except Exception as e2:
                    print(f"  [WARN] Skipping {name}/{sp}: {e2}", flush=True)
                    continue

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
                if now - last_log >= 10.0:
                    writer.write_progress(
                        status="running",
                        target_tokens=target_tok,
                        scanned=scanned,
                        extra={"repo": spec["repo"], "split": sp},
                    )
                    print(
                        f"  [hf:{name}] scanned={scanned:,} | kept={kept:,} | "
                        f"{est_tok/1e6:.2f}M / {target_tok/1e6:.2f}M est tok",
                        flush=True,
                    )
                    last_log = now
                if est_tok >= target_tok or (max_docs and kept >= max_docs):
                    break

        dt = time.perf_counter() - t0
        writer.write_stats({"repo": spec["repo"], "scanned": scanned, "kept": kept, "elapsed_s": round(dt, 1)})
        print(f"[hf:{name}] DONE in {dt:.1f}s -> {kept:,} docs | ~{est_tok/1e6:.2f}M est tok", flush=True)
        return {"name": name, "kept": kept, "est_tokens": est_tok, "elapsed_s": round(dt, 1)}


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Stream & collect multi-stage HuggingFace OSS datasets.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["all"],
        help=f"Source names or 'all' / 'stage3' / 'stage2' / 'stage1' / 'eval'. Available: {list(HF_SOURCES.keys())}",
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor on token budgets (1.0 = ~5B total mix)")
    parser.add_argument("--max-docs-per-source", type=int, default=0, help="Optional cap per source for fast smoke tests")
    args = parser.parse_args()

    selected: list[str] = []
    for s in args.sources:
        if s == "all":
            selected.extend(HF_SOURCES.keys())
        elif s == "eval":
            selected.extend(k for k, v in HF_SOURCES.items() if v["subdir"] == "eval_holdout")
        elif s in ("stage1", "stage2", "stage3"):
            selected.extend(k for k, v in HF_SOURCES.items() if v["subdir"] == f"{s}_hf")
        elif s in HF_SOURCES:
            selected.append(s)
        else:
            raise SystemExit(f"Unknown source {s!r}. Choose from {list(HF_SOURCES.keys())}")
    # Preserve order, deduplicate
    seen: set[str] = set()
    ordered = [x for x in selected if not (x in seen or seen.add(x))]

    for name in ordered:
        collect_one(name, HF_SOURCES[name], args.out_root, args.scale, args.max_docs_per_source)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
