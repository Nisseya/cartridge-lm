"""Unit tests for the 5B-token Kernel & DS Optimization + Cold Memory dataset pipeline."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "dataset"))

from build_cold_memory import extract_trigger_ngrams  # noqa: E402
from dedup_and_clean import minhash_bands, normalize_for_exact  # noqa: E402
from schema import (  # noqa: E402
    DatasetRecord,
    ZstdShardWriter,
    extract_patterns,
    format_concept_block,
    format_reasoning_block,
    has_generic_cpp_noise,
    is_clean_python,
    iter_shard_dir,
    ml_ds_relevance_score,
)
from synthesize_deepseek import estimate_cost_usd, extract_json_object  # noqa: E402
from verify_sandbox import verify_pair  # noqa: E402


def test_zstd_shard_roundtrip_and_rotation(tmp_path: Path) -> None:
    recs = [
        DatasetRecord(
            id="",
            text=f"import triton\nimport triton.language as tl\n# block {i}\n" + ("x = tl.load(p)\n" * 20),
            source="test:triton",
            stage="stage3_verified",
            domain="triton_kernel",
            verified=True,
            cold_memory_eligible=True,
        )
        for i in range(5)
    ]
    with ZstdShardWriter(tmp_path, prefix="unit", max_records_per_shard=2) as w:
        for r in recs:
            w.write(r)
        stats_p = w.write_stats()

    assert len(w.shards_written) == 3
    assert stats_p.exists()
    loaded = list(iter_shard_dir(tmp_path))
    assert len(loaded) == 5
    assert "triton_jit" in loaded[0]["patterns"]
    assert loaded[0]["est_tokens"] > 10


def test_block_formatters_and_filters() -> None:
    blk = format_reasoning_block(
        domain="triton_kernel",
        pattern="online_softmax_fused",
        problem="Optimize softmax",
        analysis="Memory bound",
        plan="Single pass SRAM",
        solution="@triton.jit\ndef k(): pass",
        verify="compile=ok | speedup=4.2x",
        verified=True,
    )
    assert "<|block_start|>" in blk and "<|verify|>" in blk and "<|block_end|>" in blk

    cblk = format_concept_block(
        topic="roofline",
        source_ref="jax-ml/scaling-book",
        domain="tech_blog",
        intuition="Compare FLOPs to bytes",
        math_and_cost="AI = FLOPs / Bytes",
        pattern_code="ai = flops / nbytes",
        takeaways="Fuse memory-bound ops",
    )
    assert "<|concept_start|>" in cblk and "<|concept_end|>" in cblk

    assert has_generic_cpp_noise("#include <vector>\nstd::vector<int> v;")
    assert not has_generic_cpp_noise("import torch\nimport triton\nx = torch.randn(4)")
    assert is_clean_python("import torch\n\ndef f(x):\n    y = x * 2\n    z = y + 1\n    return z\n" * 5)
    assert ml_ds_relevance_score("import triton\nimport polars as pl\n# roofline hbm") >= 4
    assert "polars_lazy" in extract_patterns("df = pl.scan_parquet('x.parquet') # predicate pushdown")


def test_dedup_and_cold_memory_e2e(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_root = tmp_path / "out"

    dup_body = (
        "import torch\nimport triton\nimport triton.language as tl\n"
        "@triton.jit\ndef k(p): x = tl.load(p)\n"
        "# Fused RMSNorm kernel with roofline analysis and memory-bound optimization\n"
        + "def rmsnorm(x, w):\n    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w\n" * 8
    )
    with ZstdShardWriter(raw_dir / "s3", prefix="s3") as w:
        # Exact duplicate pair
        for k in range(2):
            w.write(
                DatasetRecord(
                    id=f"dup_{k}",
                    text=dup_body,
                    source="test:s3",
                    stage="stage3_verified",
                    domain="triton_kernel",
                    verified=True,
                    cold_memory_eligible=True,
                )
            )
        # KernelBench overlap (must be excluded from train!)
        w.write(
            DatasetRecord(
                id="kb_leak",
                text="import triton\n# overlaps kernelbench " + "a = tl.load(p)\n" * 30,
                source="test:leak",
                stage="stage3_verified",
                domain="triton_kernel",
                overlaps_kernelbench=True,
                cold_memory_eligible=True,
            )
        )
        # Strict holdout
        w.write(
            DatasetRecord(
                id="kb_eval_1",
                text="# KernelBench eval problem\nimport torch\nclass Model(torch.nn.Module):\n    pass\n" * 10,
                source="hf:ScalingIntelligence/KernelBench",
                stage="eval_holdout",
                domain="triton_kernel",
                overlaps_kernelbench=True,
            )
        )
        # Generic C++ noise (must be dropped!)
        w.write(
            DatasetRecord(
                id="cpp_noise",
                text="#include <iostream>\n#include <vector>\nstd::vector<int> f() { return {}; }\n" * 15,
                source="test:cpp",
                stage="stage1_foundation",
                domain="python_code",
            )
        )

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts" / "dataset"
    subprocess.run(
        [sys.executable, str(scripts_dir / "dedup_and_clean.py"), "--raw-dir", str(raw_dir), "--out-root", str(out_root), "--val-fraction", "0.0"],
        check=True,
    )
    manifest = json.loads((out_root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counters"]["drop_exact_dup"] == 1
    assert manifest["counters"]["drop_kb_overlap"] == 1
    assert manifest["counters"]["drop_cpp_noise"] == 1
    assert manifest["counters"]["kept_eval_holdout"] == 1
    assert manifest["stages"]["stage3_verified"]["records"] == 1

    subprocess.run(
        [sys.executable, str(scripts_dir / "build_cold_memory.py"), "--curated-dir", str(out_root / "curated"), "--out-dir", str(out_root / "cold_memory")],
        check=True,
    )
    db = out_root / "cold_memory" / "ngram_pattern_index.sqlite"
    assert db.exists()
    conn = sqlite3.connect(str(db))
    n_blocks = conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0]
    n_pat = conn.execute("SELECT COUNT(*) FROM pattern_map WHERE pattern = 'triton_jit'").fetchone()[0]
    conn.close()
    assert n_blocks == 1
    assert n_pat == 1


def test_verify_sandbox_cpu_and_helpers() -> None:
    ref = """
import numpy as np
def make_inputs(n):
    return (np.arange(n, dtype=np.float64),)
def reference_fn(x):
    return np.array([v * v + 1.0 for v in x], dtype=np.float64)
"""
    opt = """
import numpy as np
def optimized_fn(x):
    return x * x + 1.0
"""
    vr = verify_pair(
        ref_code=ref,
        opt_code=opt,
        test_configs=[{"n": 64}, {"n": 256}],
        bench_config={"n": 10_000},
        mode="cpu_ds",
    )
    assert vr.ok and vr.allclose_ok and vr.speedup > 1.5

    assert normalize_for_exact("  Hello   WORLD \n") == "hello world"
    assert len(minhash_bands(" ".join(f"tok_{i}" for i in range(40)))) == 8
    assert len(extract_trigger_ngrams("triton tl.load online softmax roofline hbm bandwidth")) > 0
    assert extract_json_object('prefix {"a": 1, "b": "ok"} suffix') == {"a": 1, "b": "ok"}
    assert estimate_cost_usd("deepseek/deepseek-r1", 1_000_000, 1_000_000) > 0
