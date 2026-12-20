#!/usr/bin/env python3
"""Collect clean books, technical blogs, courses, DeepSeek reports, and ML/DS docs from OSS Git repos.

Extracts Markdown (`.md`, `.mdx`), reStructuredText (`.rst`), Jupyter notebooks (`.ipynb`, parsed via
stdlib json), and curated Python tutorial files (`.py`), stripping HTML/frontmatter noise while
preserving LaTeX equations and Python/Triton code blocks.

Zero generic C/C++ files are ingested.
"""

from __future__ import annotations

import argparse
import json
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
    is_clean_python,
)


@dataclass(frozen=True)
class KnowledgeRepoSpec:
    slug: str
    domain: str  # tech_blog | course | ml_paper | triton_kernel | ds_opt
    stage: str
    license: str
    include_paths: tuple[str, ...] = ()  # empty => whole repo
    extensions: tuple[str, ...] = (".md", ".mdx", ".rst", ".ipynb", ".py")
    exclude_substrings: tuple[str, ...] = (
        "node_modules",
        ".github",
        "__pycache__",
        "CHANGELOG",
        "LICENSE",
        "CONTRIBUTING",
        "CODE_OF_CONDUCT",
        "SECURITY",
        "translations/",
        "i18n/",
        "assets/",
        "images/",
    )
    cold_memory: bool = True
    python_only_code: bool = True


KNOWLEDGE_REPOS: list[KnowledgeRepoSpec] = [
    # --- Elite Books, Blogs, Courses & Tech Reports ---
    KnowledgeRepoSpec(
        slug="jax-ml/scaling-book",
        domain="course",
        stage="stage2_annealing",
        license="Apache-2.0",
        extensions=(".md", ".mdx", ".ipynb"),
    ),
    KnowledgeRepoSpec(
        slug="modal-labs/gpu-glossary",
        domain="tech_blog",
        stage="stage2_annealing",
        license="MIT",
        extensions=(".md", ".mdx"),
    ),
    KnowledgeRepoSpec(
        slug="lilianweng/lilianweng.github.io",
        domain="tech_blog",
        stage="stage2_annealing",
        license="MIT",
        include_paths=("content/posts", "_posts"),
        extensions=(".md",),
    ),
    KnowledgeRepoSpec(
        slug="huggingface/blog",
        domain="tech_blog",
        stage="stage2_annealing",
        license="Apache-2.0",
        extensions=(".md",),
    ),
    KnowledgeRepoSpec(
        slug="gpu-mode/lectures",
        domain="course",
        stage="stage2_annealing",
        license="MIT",
        extensions=(".md", ".ipynb", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="srush/Triton-Puzzles",
        domain="triton_kernel",
        stage="stage3_verified",
        license="MIT",
        extensions=(".md", ".ipynb", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="srush/GPU-Puzzles",
        domain="course",
        stage="stage2_annealing",
        license="MIT",
        extensions=(".md", ".ipynb", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="rasbt/LLMs-from-scratch",
        domain="course",
        stage="stage2_annealing",
        license="Apache-2.0",
        extensions=(".md", ".ipynb", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="rasbt/reasoning-from-scratch",
        domain="course",
        stage="stage2_annealing",
        license="Apache-2.0",
        extensions=(".md", ".ipynb", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="karpathy/nn-zero-to-hero",
        domain="course",
        stage="stage2_annealing",
        license="MIT",
        extensions=(".md", ".ipynb", ".py"),
    ),
    # --- DeepSeek Technical Repos & Docs (Markdown + Python kernels only, no C++) ---
    KnowledgeRepoSpec(
        slug="deepseek-ai/DeepSeek-V3",
        domain="ml_paper",
        stage="stage2_annealing",
        license="MIT",
        extensions=(".md", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="deepseek-ai/DeepSeek-R1",
        domain="ml_paper",
        stage="stage2_annealing",
        license="MIT",
        extensions=(".md", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="deepseek-ai/DeepGEMM",
        domain="triton_kernel",
        stage="stage2_annealing",
        license="MIT",
        extensions=(".md", ".py"),
    ),
    # --- Pure Python/Triton Kernel & PyTorch Tutorial Repos ---
    KnowledgeRepoSpec(
        slug="triton-lang/triton",
        domain="triton_kernel",
        stage="stage2_annealing",
        license="MIT",
        include_paths=("python/tutorials", "docs"),
        extensions=(".md", ".rst", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="linkedin/Liger-Kernel",
        domain="triton_kernel",
        stage="stage3_verified",
        license="BSD-2-Clause",
        include_paths=("src/liger_kernel", "docs", "README.md"),
        extensions=(".md", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="fla-org/flash-linear-attention",
        domain="triton_kernel",
        stage="stage3_verified",
        license="MIT",
        include_paths=("fla/ops", "fla/modules", "README.md"),
        extensions=(".md", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="pytorch/tutorials",
        domain="pytorch_opt",
        stage="stage2_annealing",
        license="BSD-3-Clause",
        include_paths=(
            "intermediate_source",
            "advanced_source",
            "recipes_source",
            "prototype_source",
        ),
        extensions=(".py", ".rst", ".md"),
    ),
    # --- Data Science Performance Docs ---
    KnowledgeRepoSpec(
        slug="pola-rs/polars",
        domain="ds_opt",
        stage="stage2_annealing",
        license="MIT",
        include_paths=("docs/source",),
        extensions=(".md", ".py"),
    ),
    KnowledgeRepoSpec(
        slug="duckdb/duckdb-web",
        domain="ds_opt",
        stage="stage2_annealing",
        license="MIT",
        include_paths=("docs",),
        extensions=(".md",),
    ),
    KnowledgeRepoSpec(
        slug="numba/numba",
        domain="ds_opt",
        stage="stage2_annealing",
        license="BSD-2-Clause",
        include_paths=("docs/source/user", "docs/source/cuda", "docs/source/reference"),
        extensions=(".rst", ".md"),
    ),
]

FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
HTML_IMG_BADGE_RE = re.compile(r"\[!\[.*?\]\(.*?\)\]\(.*?\)|!\[.*?\]\(data:image/[^)]+\)")
HTML_TAG_NOISE_RE = re.compile(r"<(img|br|hr|div|span|p|a|svg|iframe|script|style)[^>]*>|</(div|span|p|a|svg|iframe|script|style)>", re.I)
MULTI_BLANK_RE = re.compile(r"\n{3,}")


def clean_markdown(text: str) -> str:
    text = FRONTMATTER_RE.sub("", text)
    text = HTML_IMG_BADGE_RE.sub("", text)
    text = HTML_TAG_NOISE_RE.sub("", text)
    text = MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def parse_ipynb(path: Path) -> str | None:
    """Convert a Jupyter notebook into clean Markdown + fenced Python code blocks."""
    try:
        nb = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        return None

    parts: list[str] = []
    for cell in cells:
        ctype = cell.get("cell_type")
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        src = src.strip()
        if not src:
            continue
        if ctype == "markdown":
            cleaned = clean_markdown(src)
            if cleaned:
                parts.append(cleaned)
        elif ctype == "code":
            # Skip shell-only pip install noise
            if src.startswith(("!pip ", "%pip ", "!apt-get ")):
                continue
            parts.append(f"```python\n{src}\n```")
            # Keep short, informative text/stdout outputs (e.g. benchmark timings / shapes)
            outputs = cell.get("outputs", [])
            out_lines: list[str] = []
            for o in outputs[:2]:
                if o.get("output_type") == "stream":
                    t = "".join(o.get("text", []))
                    if 0 < len(t) <= 600:
                        out_lines.append(t.strip())
                elif o.get("output_type") == "execute_result":
                    t = "".join(o.get("data", {}).get("text/plain", []))
                    if 0 < len(t) <= 400 and "<matplotlib" not in t:
                        out_lines.append(t.strip())
            if out_lines:
                parts.append("Output:\n```\n" + "\n".join(out_lines)[:800] + "\n```")
    if not parts:
        return None
    return "\n\n".join(parts)


def shallow_clone(slug: str, dest: Path, sparse_paths: tuple[str, ...] = ()) -> bool:
    url = f"https://github.com/{slug}.git"
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if sparse_paths:
            subprocess.run(
                ["git", "clone", "--depth", "1", "--filter=blob:limit=2m", "--sparse", url, str(dest)],
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
            )
            subprocess.run(
                ["git", "-C", str(dest), "sparse-checkout", "set", *sparse_paths],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
        else:
            subprocess.run(
                ["git", "clone", "--depth", "1", "--filter=blob:limit=2m", url, str(dest)],
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
            )
        return True
    except Exception as e:
        print(f"  [WARN] Failed to clone {slug}: {e}", flush=True)
        return False


def iter_spec_files(repo_dir: Path, spec: KnowledgeRepoSpec) -> list[Path]:
    roots: list[Path] = []
    if spec.include_paths:
        for rel in spec.include_paths:
            p = repo_dir / rel
            if p.exists():
                roots.append(p)
        if not roots:
            roots = [repo_dir]
    else:
        roots = [repo_dir]

    files: list[Path] = []
    for r in roots:
        if r.is_file():
            files.append(r)
            continue
        for p in sorted(r.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in spec.extensions:
                continue
            rel_s = p.relative_to(repo_dir).as_posix()
            if any(ex in rel_s for ex in spec.exclude_substrings):
                continue
            files.append(p)
    return files


def extract_file(path: Path, rel_path: str, spec: KnowledgeRepoSpec) -> DatasetRecord | None:
    suf = path.suffix.lower()
    try:
        if path.stat().st_size > 2_500_000:  # skip >2.5MB generated files
            return None
    except OSError:
        return None

    if suf == ".ipynb":
        body = parse_ipynb(path)
        kind = "notebook"
    else:
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return None
        if suf == ".py":
            if not is_clean_python(raw, min_chars=200, max_chars=60_000):
                return None
            body = f"# Repository: {spec.slug}\n# File: {rel_path}\n\n{raw.strip()}"
            kind = "raw_doc"
        else:
            body = clean_markdown(raw)
            kind = "raw_doc"

    if not body or len(body) < 300:
        return None
    if spec.python_only_code and has_generic_cpp_noise(body):
        return None

    # Prepend clean provenance header so Cold Memory & Core learn source/topic anchors
    if not body.startswith("# Repository:"):
        header = f"# Source: {spec.slug} | Path: {rel_path}\n\n"
        text = header + body
    else:
        text = body

    return DatasetRecord(
        id=f"know_{content_hash(spec.slug + ':' + rel_path + ':' + text[:256])}",
        text=text,
        source=f"knowledge:{spec.slug}",
        stage=spec.stage,
        domain=spec.domain,
        kind=kind,
        license=spec.license,
        verified=False,
        overlaps_kernelbench=False,
        cold_memory_eligible=spec.cold_memory,
        meta={"repo": spec.slug, "path": rel_path},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect technical blogs, books, courses, and Python/Triton repos.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_ROOT / "raw" / "knowledge")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/rsi_knowledge_clones"))
    parser.add_argument("--repos", nargs="*", default=None, help="Optional subset of repo slugs to collect")
    parser.add_argument("--keep-clones", action="store_true")
    args = parser.parse_args()

    selected = KNOWLEDGE_REPOS
    if args.repos:
        wanted = set(args.repos)
        selected = [r for r in KNOWLEDGE_REPOS if r.slug in wanted]

    t0 = time.perf_counter()
    summary: dict[str, Any] = {}
    with ZstdShardWriter(args.out_dir, prefix="knowledge") as writer:
        for spec in selected:
            r0 = time.perf_counter()
            dest = args.work_dir / spec.slug.replace("/", "__")
            print(f"[knowledge] Cloning {spec.slug}...", flush=True)
            ok = shallow_clone(spec.slug, dest, sparse_paths=spec.include_paths)
            if not ok:
                summary[spec.slug] = {"ok": False, "records": 0, "est_tokens": 0}
                continue

            files = iter_spec_files(dest, spec)
            n_rec = 0
            n_tok = 0
            for fp in files:
                rel = fp.relative_to(dest).as_posix()
                rec = extract_file(fp, rel, spec)
                if rec is None:
                    continue
                rec.finalize()
                writer.write(rec)
                n_rec += 1
                n_tok += rec.est_tokens

            if not args.keep_clones and dest.exists():
                shutil.rmtree(dest, ignore_errors=True)

            dt = time.perf_counter() - r0
            summary[spec.slug] = {"ok": True, "records": n_rec, "est_tokens": n_tok, "elapsed_s": round(dt, 1)}
            print(f"  -> {spec.slug}: {n_rec:,} docs | ~{n_tok/1e6:.2f}M est tokens ({dt:.1f}s)", flush=True)

        stats_path = writer.write_stats({"repos": summary})
        print(
            f"\n[knowledge] DONE in {time.perf_counter()-t0:.1f}s -> "
            f"{writer.total_records:,} docs | ~{writer.total_est_tokens/1e6:.2f}M est tokens | stats: {stats_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
