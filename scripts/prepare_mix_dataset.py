#!/usr/bin/env python3
"""Build a high-quality ~2.5B-token mixed pre-training shard in `data/mix-2.5b-edu-code/`:
  - 47% FineWeb-Edu       (~1.17B tok — reused directly from data/fineweb-edu-1.5b/train.bin!)
  - 23% Cosmopedia v2     (~580M tok  — HuggingFaceTB/smollm-corpus, structured textbooks/tutorials)
  - 20% CodeParrot-Clean  (~500M tok  — codeparrot/codeparrot-clean, filtered real Python code)
  - 10% FineMath-4plus    (~250M tok  — HuggingFaceTB/finemath, score 4+ math reasoning)

Uses multiprocessing (`tiktoken` across CPU cores) and writes:
  - `train.bin`      (~2.5B uint16 tokens, block-shuffled at 64k-token granularity across all 4 domains)
  - `val.bin`        (5.0M uint16 tokens, balanced 1.25M per domain)
  - `val_{web,cosmo,python,math}.bin` (separate 1.25M domain eval shards!)
  - `meta.json`
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
from datasets import load_dataset

OUT_DIR = Path("data/mix-2.5b-edu-code")
FINEWEB_DIR = Path("data/fineweb-edu-1.5b")
EOT = 50256
BLOCK_SIZE = 65_536  # 64k-token shuffle blocks

_ENC = None


def _init_worker() -> None:
    global _ENC
    _ENC = tiktoken.get_encoding("gpt2")


def _encode_batch(texts: list[str]) -> np.ndarray:
    assert _ENC is not None
    toks: list[int] = []
    for t in texts:
        toks.extend(_ENC.encode_ordinary(t))
        toks.append(EOT)
    return np.asarray(toks, dtype=np.uint16)


def _is_clean_python(text: str) -> bool:
    n = len(text)
    if n < 150 or n > 25_000:
        return False
    if not any(kw in text for kw in ("def ", "class ", "import ", "from ")):
        return False
    # Reject auto-generated giant numeric/hex dumps (low alphabetic ratio)
    sample = text[:1000]
    alpha = sum(c.isalpha() for c in sample)
    return alpha >= 0.35 * len(sample)


def stream_tokenize_source(
    name: str,
    repo: str,
    config: str | None,
    col: str,
    target_train_tokens: int,
    target_val_tokens: int,
    out_train_bin: Path,
    out_val_bin: Path,
    python_filter: bool = False,
    num_workers: int = 12,
) -> tuple[int, int]:
    """Stream HF dataset, tokenize in parallel, and write uint16 train & val shards."""
    if out_train_bin.exists() and out_val_bin.exists():
        tr_n = out_train_bin.stat().st_size // 2
        va_n = out_val_bin.stat().st_size // 2
        if tr_n >= int(0.95 * target_train_tokens) and va_n >= int(0.95 * target_val_tokens):
            print(f"[{name}] Reusing existing shard: train={tr_n:,} tok, val={va_n:,} tok", flush=True)
            return tr_n, va_n

    print(f"[{name}] Streaming {repo} ({config or 'default'}) -> target {target_train_tokens/1e6:.0f}M train + {target_val_tokens/1e6:.2f}M val...", flush=True)
    ds = load_dataset(repo, config, split="train", streaming=True)
    t0 = time.perf_counter()

    val_written = 0
    train_written = 0
    batch_buf: list[str] = []
    batch_docs = 256
    in_flight: list[Any] = []

    with (
        mp.Pool(processes=num_workers, initializer=_init_worker) as pool,
        open(out_val_bin, "wb") as f_val,
        open(out_train_bin, "wb") as f_train,
    ):
        def flush_arr(arr: np.ndarray) -> None:
            nonlocal val_written, train_written
            if val_written < target_val_tokens:
                need = target_val_tokens - val_written
                take = min(len(arr), need)
                f_val.write(arr[:take].tobytes())
                val_written += take
                arr = arr[take:]
            if len(arr) > 0 and train_written < target_train_tokens:
                need = target_train_tokens - train_written
                take = min(len(arr), need)
                f_train.write(arr[:take].tobytes())
                train_written += take

        last_log = time.perf_counter()
        for row in ds:
            txt = row.get(col)
            if not isinstance(txt, str):
                continue
            if python_filter:
                if not _is_clean_python(txt):
                    continue
            elif len(txt) < 120:
                continue

            batch_buf.append(txt)
            if len(batch_buf) >= batch_docs:
                in_flight.append(pool.apply_async(_encode_batch, (batch_buf,)))
                batch_buf = []
                while len(in_flight) >= num_workers * 2:
                    flush_arr(in_flight.pop(0).get())
                    if train_written >= target_train_tokens and val_written >= target_val_tokens:
                        break
                now = time.perf_counter()
                if now - last_log >= 15.0:
                    rate = (train_written + val_written) / max(1e-3, now - t0) / 1e6
                    print(f"  [{name}] train={train_written/1e6:6.1f}M / {target_train_tokens/1e6:.0f}M | {rate:.2f}M tok/s", flush=True)
                    last_log = now
                if train_written >= target_train_tokens and val_written >= target_val_tokens:
                    break

        if batch_buf and (train_written < target_train_tokens or val_written < target_val_tokens):
            in_flight.append(pool.apply_async(_encode_batch, (batch_buf,)))
        for fut in in_flight:
            flush_arr(fut.get())

    dt = time.perf_counter() - t0
    print(f"[{name}] DONE in {dt:.1f}s -> train={train_written:,} tok, val={val_written:,} tok", flush=True)
    return train_written, val_written


def interleave_shards(
    source_paths: list[tuple[str, Path]],
    out_path: Path,
    block_size: int = BLOCK_SIZE,
    seed: int = 1337,
) -> int:
    """Interleave 64k-token blocks from all sources in a deterministic shuffled order."""
    rng = np.random.default_rng(seed)
    mmaps = [(name, np.memmap(p, dtype=np.uint16, mode="r")) for name, p in source_paths]
    blocks: list[tuple[int, int, int]] = []
    for s_idx, (_name, mm) in enumerate(mmaps):
        n_full = len(mm) // block_size
        for b_i in range(n_full):
            blocks.append((s_idx, b_i * block_size, (b_i + 1) * block_size))
    order = rng.permutation(len(blocks))
    total_toks = 0
    with open(out_path, "wb") as f_out:
        for idx in order:
            s_idx, st, en = blocks[int(idx)]
            f_out.write(np.asarray(mmaps[s_idx][1][st:en], dtype=np.uint16).tobytes())
            total_toks += en - st
    return total_toks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor on token counts (1.0 = ~2.5B)")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    val_per_dom = int(1_250_000 * min(1.0, args.scale))
    # 1. Reuse existing FineWeb-Edu shard directly (zero re-download!)
    fw_train = FINEWEB_DIR / "train.bin"
    fw_val = FINEWEB_DIR / "val.bin"
    assert fw_train.exists() and fw_val.exists(), "Missing data/fineweb-edu-1.5b!"

    # Slice val_web.bin cleanly
    val_web = OUT_DIR / "val_web.bin"
    fw_v_mm = np.memmap(fw_val, dtype=np.uint16, mode="r")
    val_web.write_bytes(np.asarray(fw_v_mm[:val_per_dom], dtype=np.uint16).tobytes())

    # 2. Cosmopedia v2 (~580M)
    cosmo_tr = tmp_dir / "train_cosmo.bin"
    val_cosmo = OUT_DIR / "val_cosmo.bin"
    c_tr, _ = stream_tokenize_source(
        "cosmopedia-v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text",
        target_train_tokens=int(580_000_000 * args.scale),
        target_val_tokens=val_per_dom,
        out_train_bin=cosmo_tr, out_val_bin=val_cosmo,
        python_filter=False, num_workers=args.workers,
    )

    # 3. CodeParrot-Clean Python (~500M)
    py_tr = tmp_dir / "train_python.bin"
    val_py = OUT_DIR / "val_python.bin"
    p_tr, _ = stream_tokenize_source(
        "codeparrot-python", "codeparrot/codeparrot-clean", None, "content",
        target_train_tokens=int(500_000_000 * args.scale),
        target_val_tokens=val_per_dom,
        out_train_bin=py_tr, out_val_bin=val_py,
        python_filter=True, num_workers=args.workers,
    )

    # 4. FineMath-4plus (~250M)
    math_tr = tmp_dir / "train_math.bin"
    val_math = OUT_DIR / "val_math.bin"
    m_tr, _ = stream_tokenize_source(
        "finemath-4plus", "HuggingFaceTB/finemath", "finemath-4plus", "text",
        target_train_tokens=int(250_000_000 * args.scale),
        target_val_tokens=val_per_dom,
        out_train_bin=math_tr, out_val_bin=val_math,
        python_filter=False, num_workers=args.workers,
    )

    # Interleave all 4 domains into train.bin and balanced val.bin!
    print("[mix] Interleaving 64k-token blocks into train.bin and val.bin...", flush=True)
    fw_limit = int((fw_train.stat().st_size // 2) * min(1.0, args.scale))
    fw_sub = fw_train
    if args.scale < 0.999:
        fw_sub = tmp_dir / "train_web_sub.bin"
        mm = np.memmap(fw_train, dtype=np.uint16, mode="r")
        fw_sub.write_bytes(np.asarray(mm[:fw_limit], dtype=np.uint16).tobytes())

    total_train = interleave_shards(
        [("web", fw_sub), ("cosmo", cosmo_tr), ("python", py_tr), ("math", math_tr)],
        OUT_DIR / "train.bin",
        block_size=BLOCK_SIZE,
        seed=1337,
    )
    total_val = interleave_shards(
        [("web", val_web), ("cosmo", val_cosmo), ("python", val_py), ("math", val_math)],
        OUT_DIR / "val.bin",
        block_size=16_384,
        seed=1338,
    )

    meta = {
        "dataset": "mix-2.5b-edu-code",
        "tokenizer": "gpt2",
        "vocab_size": 50257,
        "dtype": "uint16",
        "train_tokens": total_train,
        "val_tokens": total_val,
        "composition": {
            "fineweb_edu": fw_limit,
            "cosmopedia_v2": c_tr,
            "codeparrot_python": p_tr,
            "finemath_4plus": m_tr,
        },
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[mix] READY! train={total_train:,} tok ({total_train*2/1e9:.2f} GB) | val={total_val:,} tok -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
