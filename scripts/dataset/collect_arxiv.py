#!/usr/bin/env python3
"""Stream and curate arXiv papers in clean Markdown + LaTeX (`ragarwal/arxiv-markdown`).

Focuses on ML systems, GPU/compiler optimization, numerical methods, databases/columnar engines,
and core ML theory (`cs.LG`, `cs.DC`, `cs.PF`, `cs.AR`, `cs.DB`, `stat.ML`, `math.OC`, plus
filtered `cs.CL` architecture/efficiency papers).

Strips noisy References/Bibliography tails while preserving equations (`$...$`), theorems,
algorithms, roofline/complexity analyses, and ablations.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi
from schema import (
    DEFAULT_DATA_ROOT,
    DatasetRecord,
    ZstdShardWriter,
    content_hash,
    extract_patterns,
    load_dotenv,
)

CORE_CATEGORIES = {"cs.LG", "cs.DC", "cs.PF", "cs.AR", "cs.DB", "stat.ML", "math.OC"}
CONDITIONAL_CATEGORIES = {"cs.CL", "cs.AI", "cs.PL", "cs.MS", "cs.DS"}

HIGH_VALUE_RE = re.compile(
    r"\b(kernel|triton|flashattention|flash\s*attention|roofline|arithmetic\s+intensity|"
    r"memory\s+bandwidth|hbm|sram|tiling|quantization|fp8|fp4|int8|int4|bitnet|ternary|"
    r"kv\s*cache|mixture\s+of\s+experts|moe|sparse\s+attention|linear\s+attention|deltanet|"
    r"state\s+space|mamba|rwkv|torch\.compile|inductor|compiler|fusion|fused|vectoriz|"
    r"optimizer|muon|adamw|scaling\s+law|distributed\s+training|tensor\s+parallel|fsdp|zero|"
    r"speculative\s+decoding|test[- ]time\s+training|recurrent\s+depth|looped\s+transformer|"
    r"product\s+key\s+memory|engram|n-?gram\s+memory|columnar|query\s+optimization|"
    r"gradient\s+boosting|xgboost|lightgbm|matrix\s+multiplication|gemm|softmax|rmsnorm)\b",
    re.I,
)

REFERENCES_CUT_RE = re.compile(
    r"\n#{1,3}\s*(References|Bibliography|Acknowledgements?|Acknowledgments?)\s*\n",
    re.I,
)
MULTI_BLANK_RE = re.compile(r"\n{3,}")


def clean_paper_markdown(text: str, max_chars: int = 80_000) -> str:
    m = REFERENCES_CUT_RE.search(text)
    if m and m.start() > 1500:
        text = text[: m.start()]
    text = MULTI_BLANK_RE.sub("\n\n", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0]
    return text


def parse_categories(raw_cats: str | list[str] | None) -> set[str]:
    if isinstance(raw_cats, list):
        return {str(c).strip() for c in raw_cats}
    if not isinstance(raw_cats, str):
        return set()
    return {c.strip() for c in re.split(r"[;,\s]+", raw_cats) if c.strip()}


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Collect curated arXiv ML-sys & DS papers (Markdown + LaTeX).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_ROOT / "raw" / "arxiv")
    parser.add_argument("--divisions", nargs="+", default=["cs", "stat", "math"])
    parser.add_argument("--min-year", type=int, default=2017)
    parser.add_argument("--max-year", type=int, default=2099)
    parser.add_argument("--target-tokens", type=int, default=800_000_000)
    parser.add_argument("--max-docs", type=int, default=0, help="Optional hard cap on docs (0 = unlimited)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    kept = 0
    scanned = 0
    est_tokens = 0
    elite_count = 0

    api = HfApi()
    all_parquets = [
        f for f in api.list_repo_files("ragarwal/arxiv-markdown", repo_type="dataset") if f.endswith(".parquet")
    ]

    with ZstdShardWriter(args.out_dir, prefix="arxiv_ml_sys") as writer:
        for div in args.divisions:
            if est_tokens >= args.target_tokens or (args.max_docs and kept >= args.max_docs):
                break
            # Select ONLY shards from `year >= min_year`, newest year first (2026 -> min_year)!
            div_files: list[tuple[int, str]] = []
            prefix = f"{div}/"
            for f in all_parquets:
                if not f.startswith(prefix):
                    continue
                parts = f.split("/")
                if len(parts) >= 3 and parts[1].isdigit():
                    yr = int(parts[1])
                    if args.min_year <= yr <= args.max_year:
                        div_files.append((yr, f))
            div_files.sort(key=lambda t: (-t[0], t[1]))
            selected_files = [f for _, f in div_files]
            if not selected_files:
                print(f"  [WARN] No parquet shards found for division={div}, min_year={args.min_year}", flush=True)
                continue
            print(
                f"[arxiv] Streaming ragarwal/arxiv-markdown ({div}, {len(selected_files)} shards, "
                f"newest first {div_files[0][0]}..{div_files[-1][0]})...",
                flush=True,
            )
            try:
                ds = load_dataset(
                    "ragarwal/arxiv-markdown",
                    data_files={"train": selected_files},
                    split="train",
                    streaming=True,
                )
            except Exception as e:
                print(f"  [WARN] Could not open division={div}: {e}", flush=True)
                continue

            last_log = time.perf_counter()
            for row in ds:
                scanned += 1
                year = row.get("year")
                try:
                    year_i = int(year) if year is not None else 0
                except (ValueError, TypeError):
                    year_i = 0
                if year_i and year_i < args.min_year:
                    continue

                cats = parse_categories(row.get("categories"))
                is_core = bool(cats & CORE_CATEGORIES)
                is_cond = bool(cats & CONDITIONAL_CATEGORIES)
                if not (is_core or is_cond):
                    continue

                title = (row.get("title") or "").strip()
                abstract = (row.get("abstract") or "").strip()
                body_raw = row.get("text") or ""
                if not isinstance(body_raw, str) or len(body_raw) < 1500:
                    continue

                # Score relevance on title + abstract + head
                probe = f"{title}\n{abstract}\n{body_raw[:4000]}"
                kw_hits = len(set(m.group(0).lower() for m in HIGH_VALUE_RE.finditer(probe)))
                if is_cond and not is_core and kw_hits < 2:
                    continue
                if is_core and year_i < 2020 and kw_hits < 1:
                    continue

                cleaned = clean_paper_markdown(body_raw)
                if len(cleaned) < 1200:
                    continue

                arxiv_id = str(row.get("arxiv_id") or "")
                cats_str = ", ".join(sorted(cats))
                full_text = (
                    f"# arXiv:{arxiv_id} ({year_i}) [{cats_str}]\n"
                    f"# Title: {title}\n\n"
                    f"## Abstract\n{abstract}\n\n"
                    f"{cleaned}"
                )

                patterns = extract_patterns(full_text)
                is_elite = kw_hits >= 4 or len(patterns) >= 3
                stage = "stage2_annealing" if (is_elite and year_i >= 2022) else "stage1_foundation"
                if is_elite:
                    elite_count += 1

                rec = DatasetRecord(
                    id=f"arxiv_{arxiv_id.replace('/', '_') or content_hash(full_text)}",
                    text=full_text,
                    source=f"arxiv:{div}",
                    stage=stage,
                    domain="ml_paper",
                    kind="raw_doc",
                    license="arXiv",
                    verified=False,
                    overlaps_kernelbench=False,
                    cold_memory_eligible=is_elite,
                    patterns=patterns,
                    meta={
                        "arxiv_id": arxiv_id,
                        "year": year_i,
                        "categories": sorted(cats),
                        "kw_hits": kw_hits,
                        "title": title[:200],
                    },
                )
                rec.finalize()
                writer.write(rec)
                kept += 1
                est_tokens += rec.est_tokens

                now = time.perf_counter()
                if now - last_log >= 10.0:
                    writer.write_progress(
                        status="running",
                        target_tokens=args.target_tokens,
                        scanned=scanned,
                        extra={"division": div, "elite_cold_eligible": elite_count},
                    )
                    print(
                        f"  [arxiv:{div}] scanned={scanned:,} | kept={kept:,} (elite={elite_count:,}) | "
                        f"est_tok={est_tokens/1e6:.1f}M / {args.target_tokens/1e6:.0f}M",
                        flush=True,
                    )
                    last_log = now

                if est_tokens >= args.target_tokens or (args.max_docs and kept >= args.max_docs):
                    break

        stats_p = writer.write_stats(
            {"scanned": scanned, "kept": kept, "elite_cold_eligible": elite_count, "elapsed_s": round(time.perf_counter() - t0, 1)}
        )
        print(
            f"[arxiv] DONE in {time.perf_counter()-t0:.1f}s -> "
            f"kept={kept:,} papers ({elite_count:,} elite) | ~{est_tokens/1e6:.2f}M est tok | stats={stats_p}",
            flush=True,
        )
    # Clean exit after all shards are flushed & closed (avoids datasets/pyarrow prefetch thread teardown crash on early break)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
