#!/usr/bin/env python3
"""Build the Cold Memory Knowledge Bank & N-gram/Pattern Index for external or Engram-aligned lookup.

Reads curated shards (`stage2_annealing`, `stage3_verified`, and eligible `stage1_foundation` docs)
where `cold_memory_eligible=True` and produces:
  1. `data/kernel-ds-5b/cold_memory/reasoning_blocks.jsonl.zst`
     (Clean atomic reasoning blocks, distilled paper/blog concepts, verified kernels, perf diffs)
  2. `data/kernel-ds-5b/cold_memory/ngram_pattern_index.sqlite`
     (SQLite FTS5 + exact token bigram/trigram + pattern tag lookup table so an external cold
     memory / n-gram table can retrieve matching reasoning blocks in <1ms!)
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

from schema import DEFAULT_DATA_ROOT, ZstdShardWriter, iter_shard_dir

KEY_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_\.]{2,}")
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "not", "but", "can", "all", "into", "using", "use", "used",
    "def", "return", "none", "true", "false", "self", "import", "class",
}


def extract_trigger_ngrams(text: str, max_ngrams: int = 24) -> list[str]:
    """Extract high-signal technical unigrams & bigrams to serve as cold-memory trigger keys."""
    toks = [t.lower() for t in KEY_TOKEN_RE.findall(text[:8000]) if t.lower() not in STOPWORDS]
    if not toks:
        return []
    counts: Counter[str] = Counter()
    for t in toks:
        if "." in t or "_" in t or len(t) >= 5:
            counts[t] += 2
    for a, b in zip(toks, toks[1:], strict=False):
        if a != b:
            counts[f"{a} {b}"] += 1
    return [k for k, _ in counts.most_common(max_ngrams)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Cold Memory Bank & SQLite n-gram/pattern index.")
    parser.add_argument("--curated-dir", type=Path, default=DEFAULT_DATA_ROOT / "curated")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_ROOT / "cold_memory")
    parser.add_argument("--max-blocks", type=int, default=250_000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.out_dir / "ngram_pattern_index.sqlite"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = OFF;
        CREATE TABLE blocks (
            id TEXT PRIMARY KEY,
            domain TEXT,
            kind TEXT,
            source TEXT,
            verified INTEGER,
            est_tokens INTEGER,
            patterns_json TEXT,
            text TEXT
        );
        CREATE TABLE pattern_map (
            pattern TEXT,
            block_id TEXT
        );
        CREATE TABLE ngram_map (
            ngram TEXT,
            block_id TEXT
        );
        CREATE INDEX idx_pattern_map ON pattern_map(pattern);
        CREATE INDEX idx_ngram_map ON ngram_map(ngram);
        CREATE VIRTUAL TABLE blocks_fts USING fts5(id UNINDEXED, patterns, text);
        """
    )

    n_blocks = 0
    pattern_counts: Counter[str] = Counter()
    with ZstdShardWriter(args.out_dir, prefix="reasoning_blocks") as writer:
        # Prioritize stage3_verified -> stage2_annealing -> stage1_foundation
        for stage in ("stage3_verified", "stage2_annealing", "stage1_foundation"):
            stage_dir = args.curated_dir / stage
            if not stage_dir.exists():
                continue
            for rec in iter_shard_dir(stage_dir):
                if n_blocks >= args.max_blocks:
                    break
                if not rec.get("cold_memory_eligible"):
                    continue
                text = rec.get("text", "")
                if len(text) < 200 or len(text) > 32_000:
                    continue

                patterns = rec.get("patterns") or []
                ngrams = extract_trigger_ngrams(text)
                bid = rec["id"]

                writer.write(rec)
                cur.execute(
                    "INSERT OR IGNORE INTO blocks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        bid,
                        rec.get("domain", ""),
                        rec.get("kind", ""),
                        rec.get("source", ""),
                        1 if rec.get("verified") else 0,
                        int(rec.get("est_tokens", 0)),
                        json.dumps(patterns),
                        text,
                    ),
                )
                for pat in patterns:
                    cur.execute("INSERT INTO pattern_map VALUES (?, ?)", (pat, bid))
                    pattern_counts[pat] += 1
                for ng in ngrams:
                    cur.execute("INSERT INTO ngram_map VALUES (?, ?)", (ng, bid))
                cur.execute("INSERT INTO blocks_fts VALUES (?, ?, ?)", (bid, " ".join(patterns), text[:6000]))
                n_blocks += 1

                if n_blocks % 5000 == 0:
                    conn.commit()
                    print(f"  [cold_memory] indexed {n_blocks:,} blocks ({time.perf_counter()-t0:.1f}s)...", flush=True)

        conn.commit()
        stats_p = writer.write_stats(
            {
                "db_path": str(db_path),
                "top_patterns": pattern_counts.most_common(30),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        )
    conn.close()
    print(
        f"[cold_memory] DONE in {time.perf_counter()-t0:.1f}s -> "
        f"{n_blocks:,} cold reasoning/concept blocks indexed in {db_path} | stats: {stats_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
