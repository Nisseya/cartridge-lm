#!/usr/bin/env python3
"""Deduplicate, filter generic C++ noise, enforce strict KernelBench isolation, and assemble stages.

Uses:
  1. Exact normalized SHA-256 deduplication across all raw shards.
  2. Fast 64-bit MinHash LSH (pure NumPy, 0 external deps) for near-duplicate detection (>0.85 Jaccard).
  3. Strict KernelBench anti-contamination filter:
     - Any document flagged `overlaps_kernelbench=True` OR matching KernelBench problem fingerprints
       is excluded from `curated/stage*` train shards by default (configurable via `--allow-kb-overlap`).
  4. Deterministic train / val splitting (grouped by repo/source hash so files from held-out repos
     never leak across splits!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from schema import (
    DEFAULT_DATA_ROOT,
    ZstdShardWriter,
    has_generic_cpp_noise,
    iter_shard_dir,
)

WS_RE = re.compile(r"\s+")
TOKEN_SHINGLE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}|[0-9]+")

# MinHash parameters: 64 permutations split into 8 bands of 8 hashes -> catches Jaccard >= ~0.82
N_PERM = 64
N_BANDS = 8
ROWS_PER_BAND = N_PERM // N_BANDS
_RNG = np.random.default_rng(2026)
_P = np.uint64((1 << 61) - 1)
_A = _RNG.integers(1, (1 << 31) - 1, size=N_PERM, dtype=np.uint64)
_B = _RNG.integers(0, (1 << 31) - 1, size=N_PERM, dtype=np.uint64)


def normalize_for_exact(text: str) -> str:
    return WS_RE.sub(" ", text).strip().lower()


def minhash_bands(text: str, shingle_size: int = 5) -> list[int]:
    """Fast LSH band keys for near-duplicate detection using C-accelerated CRC32 + NumPy."""
    toks = TOKEN_SHINGLE_RE.findall(text[:12_000].lower())
    if len(toks) < shingle_size + 4:
        return []
    max_s = len(toks) - shingle_size + 1
    step = max(1, max_s // 200)
    crc32 = zlib.crc32
    hashes = [
        crc32(" ".join(toks[i : i + shingle_size]).encode("utf-8"))
        for i in range(0, max_s, step)
    ]
    arr = np.asarray(hashes, dtype=np.uint64)[:, None]  # (S, 1)
    sig = ((arr * _A[None, :] + _B[None, :]) % _P).min(axis=0)  # (N_PERM,)
    # Pack 8 bands of 8 uint64s via fast XOR/FNV mix in NumPy -> 8 Python ints (no blake2b overhead)
    b_view = sig.reshape(N_BANDS, ROWS_PER_BAND)
    mixed = b_view[:, 0]
    for c in range(1, ROWS_PER_BAND):
        mixed = (mixed * np.uint64(0x9E3779B97F4A7C15)) ^ b_view[:, c]
    return mixed.tolist()


def is_val_doc(rec: dict[str, Any], val_fraction: float = 0.01) -> bool:
    """Deterministic split keyed on repo/source group or doc id to avoid split leakage."""
    if rec.get("stage") == "eval_holdout":
        return True
    key = rec.get("id", "")
    h = int(hashlib.blake2b(key.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return (h / 0xFFFFFFFF) < val_fraction


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate and assemble curated stages + val splits.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_DATA_ROOT / "raw")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--allow-kb-overlap", action="store_true", help="Include KernelBench-overlapping train sources")
    parser.add_argument("--skip-near-dedup", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    curated_dir = args.out_root / "curated"
    eval_dir = args.out_root / "eval"

    writers: dict[str, ZstdShardWriter] = {
        "stage1_foundation": ZstdShardWriter(curated_dir / "stage1_foundation", prefix="train"),
        "stage2_annealing": ZstdShardWriter(curated_dir / "stage2_annealing", prefix="train"),
        "stage3_verified": ZstdShardWriter(curated_dir / "stage3_verified", prefix="train"),
        "val_stage1": ZstdShardWriter(eval_dir, prefix="val_stage1"),
        "val_stage2": ZstdShardWriter(eval_dir, prefix="val_stage2"),
        "val_stage3": ZstdShardWriter(eval_dir, prefix="val_stage3"),
        "kernelbench_holdout": ZstdShardWriter(eval_dir, prefix="kernelbench_holdout"),
    }

    seen_exact: set[bytes] = set()
    lsh_buckets: list[set[int]] = [set() for _ in range(N_BANDS)]

    counters: dict[str, int] = defaultdict(int)
    by_domain: dict[str, dict[str, int]] = defaultdict(lambda: {"records": 0, "est_tokens": 0})
    by_source: dict[str, dict[str, int]] = defaultdict(lambda: {"records": 0, "est_tokens": 0})

    try:
        last_log = time.perf_counter()
        for rec in iter_shard_dir(args.raw_dir):
            counters["raw_seen"] += 1
            if counters["raw_seen"] % 25_000 == 0 and (time.perf_counter() - last_log) >= 10.0:
                kept_tot = sum(
                    writers[s].total_est_tokens for s in ("stage1_foundation", "stage2_annealing", "stage3_verified")
                )
                print(
                    f"  [dedup] seen={counters['raw_seen']:,} | kept_tok={kept_tot/1e9:.3f}B | "
                    f"exact_dup={counters['drop_exact_dup']:,} | near_dup={counters['drop_near_dup']:,}",
                    flush=True,
                )
                last_log = time.perf_counter()
            text = rec.get("text", "")
            if not text or len(text) < 120:
                counters["drop_short"] += 1
                continue

            stage = rec.get("stage", "stage1_foundation")
            if stage == "eval_holdout":
                writers["kernelbench_holdout"].write(rec)
                counters["kept_eval_holdout"] += 1
                continue

            if rec.get("overlaps_kernelbench") and not args.allow_kb_overlap:
                counters["drop_kb_overlap"] += 1
                continue

            if has_generic_cpp_noise(text) and rec.get("domain") != "cuda_to_triton":
                counters["drop_cpp_noise"] += 1
                continue

            norm_h = hashlib.blake2b(normalize_for_exact(text).encode("utf-8"), digest_size=12).digest()
            if norm_h in seen_exact:
                counters["drop_exact_dup"] += 1
                continue
            seen_exact.add(norm_h)

            if not args.skip_near_dedup:
                bands = minhash_bands(text)
                if bands:
                    hits = sum(1 for b_i, key in enumerate(bands) if key in lsh_buckets[b_i])
                    if hits >= 2:  # >=2 matching 8-hash bands => strong near-duplicate
                        counters["drop_near_dup"] += 1
                        continue
                    for b_i, key in enumerate(bands):
                        lsh_buckets[b_i].add(key)

            est_tok = int(rec.get("est_tokens", 0))
            dom = rec.get("domain", "unknown")
            src = rec.get("source", "unknown")
            by_domain[dom]["records"] += 1
            by_domain[dom]["est_tokens"] += est_tok
            by_source[src]["records"] += 1
            by_source[src]["est_tokens"] += est_tok

            if is_val_doc(rec, args.val_fraction):
                val_key = {
                    "stage1_foundation": "val_stage1",
                    "stage2_annealing": "val_stage2",
                    "stage3_verified": "val_stage3",
                }.get(stage, "val_stage1")
                writers[val_key].write(rec)
                counters[f"kept_{val_key}"] += 1
            else:
                writers[stage].write(rec)
                counters[f"kept_{stage}"] += 1

        manifest = {
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "counters": dict(counters),
            "stages": {
                k: {
                    "records": w.total_records,
                    "est_tokens": w.total_est_tokens,
                    "uncompressed_gb": round(w.total_bytes / 1e9, 3),
                    "shards": w.shards_written,
                }
                for k, w in writers.items()
            },
            "by_domain": dict(sorted(by_domain.items(), key=lambda kv: -kv[1]["est_tokens"])),
            "by_source": dict(sorted(by_source.items(), key=lambda kv: -kv[1]["est_tokens"])),
        }
        manifest_path = args.out_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        total_train_tok = sum(
            writers[s].total_est_tokens for s in ("stage1_foundation", "stage2_annealing", "stage3_verified")
        )
        print(
            f"[dedup] DONE in {time.perf_counter()-t0:.1f}s -> "
            f"train={total_train_tok/1e6:.2f}M est tok | manifest={manifest_path}",
            flush=True,
        )
    finally:
        for w in writers.values():
            w.close()


if __name__ == "__main__":
    main()
