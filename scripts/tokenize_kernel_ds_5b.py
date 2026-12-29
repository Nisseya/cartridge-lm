#!/usr/bin/env python3
"""High-speed 24-core SmolLM2 (49,152 vocab) tokenizer for `data/kernel-ds-5b/`.

Produces an extensible multi-shard WSD dataset in `data/kernel-ds-5b-smollm2/`:
  - stage1_foundation/train_000.bin .. train_XXX.bin  (~500M tokens/shard; drop more anytime!)
  - stage2_annealing/train_000.bin .. train_XXX.bin   (WSD decay stage)
  - stage3_verified/train_000.bin                     (final verified Triton/roofline stage)
  - val.bin (stratified eval) + val_stage{1,2,3}.bin + val_kernelbench.bin
  - meta.json + tokenizer/

To append extra shards later during WSD Stable training:
  .venv/bin/python scripts/tokenize_kernel_ds_5b.py --append-glob "data/extra/*.jsonl.zst" --target-subdir stage1_foundation
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd
from tokenizers import Tokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("RAYON_NUM_THREADS", "12")

SRC_ROOT = Path("data/kernel-ds-5b")
OUT_ROOT = Path("data/kernel-ds-5b-smollm2")
TOKENIZER_JSON = OUT_ROOT / "tokenizer" / "tokenizer.json"
SHARD_TOKENS = 500_000_000  # ~1.0 GB per uint16 shard (fast memmap + easy to append)
BATCH_DOCS = 256            # Keep peak Rust tokenizer RAM < 500 MB even on long arXiv papers


def _iter_zst_texts(paths: list[Path]):
    dctx = zstd.ZstdDecompressor()
    for p in paths:
        with p.open("rb") as f, dctx.stream_reader(f) as reader:
            stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                txt = obj.get("text")
                if isinstance(txt, str) and txt:
                    yield txt


def tokenize_to_shards(
    tok: Tokenizer,
    eos_id: int,
    zst_files: list[Path],
    out_dir: Path,
    *,
    prefix: str = "train",
    start_shard_idx: int = 0,
    max_tokens_per_shard: int = SHARD_TOKENS,
    single_file_path: Path | None = None,
) -> dict[str, Any]:
    """Stream .jsonl.zst files -> Rust-multithreaded encode_batch -> uint16 .bin shard(s)."""
    t0 = time.perf_counter()
    if single_file_path is not None:
        single_file_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    shard_idx = start_shard_idx
    shard_toks = 0
    total_toks = 0
    total_docs = 0
    written_files: list[dict[str, Any]] = []

    def open_next() -> tuple[Path, Any]:
        nonlocal shard_idx, shard_toks
        if single_file_path is not None:
            p = single_file_path
        else:
            p = out_dir / f"{prefix}_{shard_idx:03d}.bin"
            shard_idx += 1
        shard_toks = 0
        return p, p.open("wb")

    cur_path, cur_fh = open_next()
    batch: list[str] = []

    def flush_batch() -> None:
        nonlocal cur_path, cur_fh, shard_toks, total_toks, total_docs
        if not batch:
            return
        encs = tok.encode_batch(batch)
        # Pack IDs + EOS separator into a single contiguous uint16 array
        total_len = sum(len(e.ids) + 1 for e in encs)
        arr = np.empty(total_len, dtype=np.uint16)
        pos = 0
        for e in encs:
            ids = e.ids
            n = len(ids)
            if n > 0:
                arr[pos : pos + n] = ids
                pos += n
            arr[pos] = eos_id
            pos += 1
        arr.tofile(cur_fh)
        shard_toks += total_len
        total_toks += total_len
        total_docs += len(batch)
        batch.clear()

        if single_file_path is None and shard_toks >= max_tokens_per_shard:
            cur_fh.close()
            written_files.append({"file": cur_path.name, "tokens": shard_toks})
            elapsed = time.perf_counter() - t0
            print(
                f"  [shard] {cur_path} -> {shard_toks/1e6:.1f}M tok "
                f"(cum={total_toks/1e6:.1f}M tok, {total_toks/max(elapsed,1e-6)/1e6:.2f}M tok/s)",
                flush=True,
            )
            cur_path, cur_fh = open_next()

    for txt in _iter_zst_texts(zst_files):
        batch.append(txt)
        if len(batch) >= BATCH_DOCS:
            flush_batch()
    flush_batch()

    cur_fh.close()
    if shard_toks > 0:
        written_files.append({"file": cur_path.name, "tokens": shard_toks})
    else:
        cur_path.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    print(
        f"DONE {single_file_path or out_dir}: {total_docs:,} docs -> {total_toks/1e6:.2f}M SmolLM2 tok "
        f"in {elapsed:.1f}s ({total_toks/max(elapsed,1e-6)/1e6:.2f}M tok/s)",
        flush=True,
    )
    return {"docs": total_docs, "tokens": total_toks, "shards": written_files, "seconds": round(elapsed, 1)}


def build_stratified_val(out_root: Path) -> int:
    """Concatenate balanced slices of val_stage1 + val_stage2 + val_stage3 into `val.bin`."""
    parts = [
        (out_root / "val_stage1.bin", 2_000_000),
        (out_root / "val_stage2.bin", 2_000_000),
        (out_root / "val_stage3.bin", 2_000_000),
    ]
    chunks: list[np.ndarray] = []
    for p, cap in parts:
        if p.exists():
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            chunks.append(np.asarray(mm[:cap], dtype=np.uint16))
    combined = np.concatenate(chunks)
    (out_root / "val.bin").write_bytes(combined.tobytes())
    print(f"Built stratified {out_root / 'val.bin'}: {len(combined)/1e6:.2f}M tokens", flush=True)
    return int(len(combined))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", type=str, default=str(SRC_ROOT))
    parser.add_argument("--out-root", type=str, default=str(OUT_ROOT))
    parser.add_argument(
        "--keep-eval-from",
        type=str,
        default=None,
        help="Optional existing SmolLM2 dir whose tokenizer/ and val*.bin are copied for 100% comparable val curves.",
    )
    parser.add_argument("--append-glob", type=str, default=None, help="Extra .jsonl.zst glob to append")
    parser.add_argument("--target-subdir", type=str, default="stage1_foundation")
    args = parser.parse_args()

    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.keep_eval_from:
        ref_dir = Path(args.keep_eval_from)
        tok_dst = out_root / "tokenizer"
        if not tok_dst.exists():
            shutil.copytree(ref_dir / "tokenizer", tok_dst)
        for vname in ("val.bin", "val_stage1.bin", "val_stage2.bin", "val_stage3.bin", "val_kernelbench.bin"):
            src_v = ref_dir / vname
            if src_v.exists():
                shutil.copy2(src_v, out_root / vname)
        print(f"Copied fixed eval splits + tokenizer from {ref_dir} -> {out_root}", flush=True)

    tok_json = out_root / "tokenizer" / "tokenizer.json"
    if not tok_json.exists():
        tok_json = TOKENIZER_JSON
    tok = Tokenizer.from_file(str(tok_json))
    eos_id = tok.token_to_id("<|endoftext|>")
    assert eos_id is not None and tok.get_vocab_size() <= 65535
    print(f"Loaded SmolLM2 Rust tokenizer: vocab={tok.get_vocab_size()}, eos_id={eos_id}", flush=True)

    if args.append_glob:
        extra_files = [Path(p) for p in sorted(glob.glob(args.append_glob))]
        if not extra_files:
            raise FileNotFoundError(f"No files matched {args.append_glob}")
        target_dir = out_root / args.target_subdir
        existing = sorted(target_dir.glob("train_*.bin"))
        next_idx = len(existing)
        tokenize_to_shards(tok, eos_id, extra_files, target_dir, start_shard_idx=next_idx)
        return

    meta: dict[str, Any] = {
        "tokenizer": "HuggingFaceTB/SmolLM2-135M",
        "tokenizer_dir": str(out_root / "tokenizer"),
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "dtype": "uint16",
        "stages": {},
        "evals": {},
    }

    # 1. Eval splits (keep original val.bin fixed if --keep-eval-from was passed, else build fresh)
    if args.keep_eval_from:
        eval_map = {
            "val_stage1_15b": sorted((src_root / "eval").glob("val_stage1_*.jsonl.zst")),
            "val_stage2_15b": sorted((src_root / "eval").glob("val_stage2_*.jsonl.zst")),
        }
        for name, files in eval_map.items():
            if files:
                meta["evals"][name] = tokenize_to_shards(
                    tok, eos_id, files, out_root, single_file_path=out_root / f"{name}.bin"
                )
        meta["evals"]["kept_fixed_eval_from"] = args.keep_eval_from
    else:
        eval_map_single = {
            "val_stage1": sorted((src_root / "eval").glob("val_stage1_*.jsonl.zst")),
            "val_stage2": sorted((src_root / "eval").glob("val_stage2_*.jsonl.zst")),
            "val_stage3": sorted((src_root / "eval").glob("val_stage3_*.jsonl.zst")),
            "val_kernelbench": sorted((src_root / "eval").glob("kernelbench_holdout_*.jsonl.zst")),
        }
        for name, files in eval_map_single.items():
            if files:
                meta["evals"][name] = tokenize_to_shards(
                    tok, eos_id, files, out_root, single_file_path=out_root / f"{name}.bin"
                )
        meta["evals"]["val_stratified_tokens"] = build_stratified_val(out_root)

    # 2. All 3 WSD training stages
    for stage in ("stage1_foundation", "stage2_annealing", "stage3_verified"):
        zst_files = sorted((src_root / "curated" / stage).glob("*.jsonl.zst"))
        print(f"\n=== Tokenizing {stage} ({len(zst_files)} .jsonl.zst files) ===", flush=True)
        meta["stages"][stage] = tokenize_to_shards(tok, eos_id, zst_files, out_root / stage)

    meta["total_train_tokens"] = sum(v["tokens"] for v in meta["stages"].values())
    (out_root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\nALL DONE! Total train tokens = {meta['total_train_tokens']/1e9:.3f}B | "
        f"Saved {out_root / 'meta.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
