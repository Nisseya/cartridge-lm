#!/usr/bin/env python3
"""Mine real Python / Triton / Data Science performance optimization commits from OSS Git repos.

For each matching performance commit on `.py` files (strictly excluding C/C++), extracts:
  - Commit message & hash
  - Before code (`parent:path`) and After code (`commit:path`) + unified diff
  - Formatted training document (Stage 2) + structured metadata so `synthesize_deepseek.py`
    can reverse-engineer the expert roofline/bottleneck reasoning trace!
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from schema import (
    DEFAULT_DATA_ROOT,
    DatasetRecord,
    ZstdShardWriter,
    content_hash,
    has_generic_cpp_noise,
)


@dataclass(frozen=True)
class PerfRepoSpec:
    slug: str
    domain: str
    license: str
    path_prefixes: tuple[str, ...] = ()
    max_commits: int = 400
    clone_depth: int = 1500


PERF_REPOS: list[PerfRepoSpec] = [
    PerfRepoSpec("linkedin/Liger-Kernel", "triton_kernel", "BSD-2-Clause", ("src/liger_kernel",), max_commits=300, clone_depth=1200),
    PerfRepoSpec("fla-org/flash-linear-attention", "triton_kernel", "MIT", ("fla/ops", "fla/modules"), max_commits=400, clone_depth=1500),
    PerfRepoSpec("triton-lang/triton", "triton_kernel", "MIT", ("python/triton", "python/tutorials"), max_commits=400, clone_depth=2000),
    PerfRepoSpec("unslothai/unsloth", "triton_kernel", "Apache-2.0", ("unsloth/kernels",), max_commits=300, clone_depth=1200),
    PerfRepoSpec("vllm-project/vllm", "pytorch_opt", "Apache-2.0", ("vllm/model_executor", "vllm/attention", "vllm/compilation"), max_commits=400, clone_depth=1500),
    PerfRepoSpec("pola-rs/polars", "ds_opt", "MIT", ("py-polars/polars",), max_commits=350, clone_depth=2000),
    PerfRepoSpec("numpy/numpy", "ds_opt", "BSD-3-Clause", ("numpy",), max_commits=300, clone_depth=2000),
    PerfRepoSpec("scipy/scipy", "ds_opt", "BSD-3-Clause", ("scipy",), max_commits=300, clone_depth=2000),
    PerfRepoSpec("numba/numba", "ds_opt", "BSD-2-Clause", ("numba",), max_commits=300, clone_depth=2000),
    PerfRepoSpec("scikit-learn/scikit-learn", "ds_opt", "BSD-3-Clause", ("sklearn",), max_commits=300, clone_depth=2000),
]

PERF_MSG_RE = re.compile(
    r"\b(perf|optimiz|optimi[sz]e|faster|speedup|speed\s*up|fuse|fused|fusion|triton|"
    r"vectoriz|coalesc|tiling|tile|shared\s*mem|bandwidth|latency|throughput|"
    r"reduce\s*memory|memory\s*usage|zero[- ]copy|avoid\s*copy|in[- ]place|"
    r"autotune|compile|inductor|flash|kernel|batching|caching|bottleneck|accelerat)\b",
    re.I,
)

SKIP_MSG_RE = re.compile(r"\b(revert|bump\s+version|typo|lint|ruff|flake8|mypy|format|ci:|docs?:)\b", re.I)


def run_git(repo_dir: Path, args: list[str], timeout: int = 60) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout


def clone_for_mining(spec: PerfRepoSpec, dest: Path) -> bool:
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{spec.slug}.git"
    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                str(spec.clone_depth),
                "--no-checkout",
                "--filter=blob:limit=256k",
                url,
                str(dest),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=240,
        )
        return True
    except Exception as e:
        print(f"  [WARN] Clone failed for {spec.slug}: {e}", flush=True)
        return False


def list_candidate_commits(repo_dir: Path, spec: PerfRepoSpec) -> list[tuple[str, str, str]]:
    """Return (sha, date_iso, subject_and_body) for non-merge commits touching target paths."""
    cmd = [
        "log",
        "--no-merges",
        f"-n{spec.clone_depth}",
        "--pretty=format:%H\x1f%cs\x1f%s\x1f%b\x1e",
        "--",
        *spec.path_prefixes,
    ]
    out = run_git(repo_dir, cmd, timeout=90)
    results: list[tuple[str, str, str]] = []
    for entry in out.split("\x1e"):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split("\x1f")
        if len(parts) < 3:
            continue
        sha, date_iso, subj = parts[0].strip(), parts[1].strip(), parts[2].strip()
        body = parts[3].strip() if len(parts) > 3 else ""
        full_msg = f"{subj}\n{body}".strip() if body else subj
        if SKIP_MSG_RE.search(subj):
            continue
        if PERF_MSG_RE.search(full_msg):
            results.append((sha, date_iso, full_msg[:1500]))
        if len(results) >= spec.max_commits:
            break
    return results


def mine_commit(repo_dir: Path, spec: PerfRepoSpec, sha: str, date_iso: str, msg: str) -> list[DatasetRecord]:
    # Inspect changed files & line stats
    numstat = run_git(repo_dir, ["diff-tree", "--no-commit-id", "--numstat", "-r", sha, "--", *spec.path_prefixes])
    if not numstat:
        return []

    records: list[DatasetRecord] = []
    for line in numstat.splitlines():
        cols = line.split("\t")
        if len(cols) != 3:
            continue
        add_s, del_s, path = cols
        if not path.endswith(".py"):
            continue
        if "/tests/" in f"/{path}" or Path(path).name.startswith("test_"):
            continue
        try:
            added, deleted = int(add_s), int(del_s)
        except ValueError:
            continue
        changed = added + deleted
        if changed < 5 or changed > 220 or deleted == 0:
            continue

        diff = run_git(repo_dir, ["show", "--format=", "-U8", sha, "--", path])
        if not diff or len(diff) < 160 or len(diff) > 22_000:
            continue
        if has_generic_cpp_noise(diff):
            continue

        # Also fetch compact before/after snippets if the file isn't huge (valuable for DeepSeek reverse-engineering)
        before_code = run_git(repo_dir, ["show", f"{sha}^:{path}"])
        after_code = run_git(repo_dir, ["show", f"{sha}:{path}"])
        if not before_code or not after_code:
            continue
        keep_full = len(before_code) <= 12_000 and len(after_code) <= 12_000

        text = (
            f"# Real OSS Performance Optimization Commit\n"
            f"# Repository: {spec.slug} | File: {path} | Date: {date_iso} | Commit: {sha[:12]}\n\n"
            f"## Commit Description\n{msg}\n\n"
            f"## Unified Optimization Diff (`+{added} / -{deleted}` lines)\n```diff\n{diff.strip()}\n```\n"
        )
        if keep_full:
            text += f"\n## Optimized File After Commit\n```python\n{after_code.strip()}\n```\n"

        rec = DatasetRecord(
            id=f"gitperf_{content_hash(spec.slug + sha + path)}",
            text=text,
            source=f"git_perf:{spec.slug}",
            stage="stage2_annealing",
            domain="git_perf_diff",
            kind="perf_diff",
            license=spec.license,
            verified=False,
            overlaps_kernelbench=False,
            cold_memory_eligible=True,
            meta={
                "repo": spec.slug,
                "commit": sha,
                "date": date_iso,
                "path": path,
                "added": added,
                "deleted": deleted,
                "commit_msg": msg,
                "diff": diff[:8000],
                "before_code": before_code if keep_full else "",
                "after_code": after_code if keep_full else "",
            },
        )
        records.append(rec)
        if len(records) >= 3:  # cap files per commit to avoid huge refactors
            break
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine Python/Triton/DS performance commits from OSS Git repos.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_ROOT / "raw" / "git_perf")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/rsi_git_perf_clones"))
    parser.add_argument("--repos", nargs="*", default=None)
    parser.add_argument("--max-commits-per-repo", type=int, default=None)
    parser.add_argument("--keep-clones", action="store_true")
    args = parser.parse_args()

    selected = PERF_REPOS
    if args.repos:
        wanted = set(args.repos)
        selected = [r for r in PERF_REPOS if r.slug in wanted]

    t0 = time.perf_counter()
    summary: dict[str, Any] = {}
    with ZstdShardWriter(args.out_dir, prefix="git_perf") as writer:
        for spec in selected:
            if args.max_commits_per_repo is not None:
                spec = PerfRepoSpec(
                    spec.slug,
                    spec.domain,
                    spec.license,
                    spec.path_prefixes,
                    max_commits=args.max_commits_per_repo,
                    clone_depth=min(spec.clone_depth, max(200, args.max_commits_per_repo * 6)),
                )
            r0 = time.perf_counter()
            dest = args.work_dir / spec.slug.replace("/", "__")
            print(f"[git_perf] Mining {spec.slug} (depth={spec.clone_depth})...", flush=True)
            if not clone_for_mining(spec, dest):
                summary[spec.slug] = {"ok": False, "records": 0}
                continue

            commits = list_candidate_commits(dest, spec)
            n_rec = 0
            n_tok = 0
            for sha, date_iso, msg in commits:
                for rec in mine_commit(dest, spec, sha, date_iso, msg):
                    rec.finalize()
                    writer.write(rec)
                    n_rec += 1
                    n_tok += rec.est_tokens

            if not args.keep_clones and dest.exists():
                shutil.rmtree(dest, ignore_errors=True)

            dt = time.perf_counter() - r0
            summary[spec.slug] = {
                "ok": True,
                "candidate_commits": len(commits),
                "records": n_rec,
                "est_tokens": n_tok,
                "elapsed_s": round(dt, 1),
            }
            print(
                f"  -> {spec.slug}: {len(commits)} perf commits -> {n_rec} clean Python/Triton diffs | "
                f"~{n_tok/1e6:.2f}M est tok ({dt:.1f}s)",
                flush=True,
            )

        stats_path = writer.write_stats({"repos": summary})
        print(
            f"\n[git_perf] DONE in {time.perf_counter()-t0:.1f}s -> "
            f"{writer.total_records:,} perf diffs | ~{writer.total_est_tokens/1e6:.2f}M est tok | stats: {stats_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
