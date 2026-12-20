"""Canonical schema, Zstd-JSONL shard I/O, block formatters, and quality filters.

All documents are stored tokenizer-agnostically as `.jsonl.zst` shards using PyArrow's
native Zstandard streaming codec (no external zstandard wheel required).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa

DEFAULT_DATA_ROOT = Path("data/kernel-ds-5b")


def load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from repo `.env` into `os.environ` without overwriting existing vars."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    for p in candidates:
        if p and p.exists() and p.is_file():
            for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
            break

STAGES = (
    "stage1_foundation",
    "stage2_annealing",
    "stage3_verified",
    "eval_holdout",
)

# High-signal domain patterns used both for quality scoring and Cold Memory Bank indexing.
PATTERN_REGEXES: dict[str, re.Pattern[str]] = {
    # GPU / Triton / PyTorch Kernel primitives
    "triton_jit": re.compile(r"@triton\.(jit|autotune)|tl\.(load|store|dot|program_id)"),
    "triton_dot": re.compile(r"\btl\.dot\b"),
    "triton_atomic": re.compile(r"\btl\.atomic_(add|max|min|cas|xchg)\b"),
    "triton_autotune": re.compile(r"@triton\.autotune|\btriton\.Config\b"),
    "torch_compile": re.compile(r"torch\.compile|torch\._inductor|torch\._dynamo|FlexAttention|flex_attention"),
    "flash_attention": re.compile(r"flash[_\-\s]?attention|online\s+softmax|safe\s+softmax", re.I),
    "linear_attention_deltanet": re.compile(r"deltanet|delta[\s_-]rule|gated\s+delta|linear\s+attention|wy\s+representation|gla\b|mamba|rwkv", re.I),
    "fused_norm": re.compile(r"rmsnorm|rms_norm|layernorm|layer_norm|fused.*norm", re.I),
    "fused_activation": re.compile(r"swiglu|geglu|fused.*silu|fused.*gelu|cross_entropy.*fused|chunked.*cross.?entropy", re.I),
    "rope_embedding": re.compile(r"rotary[_\s]?emb|apply_rotary|\brope\b", re.I),
    "quantization": re.compile(r"\bfp8\b|\bint8\b|\bint4\b|\bnf4\b|\bmxfp4\b|bitnet|1\.58.?bit|quantiz|dequant", re.I),
    "moe_routing": re.compile(r"mixture[\s-]of[\s-]experts|\bmoe\b|top.?k\s+routing|load\s+balanc|aux.?loss", re.I),
    "sparse_memory": re.compile(r"product\s+key\s+memory|\bpkm\b|\bengram\b|cold\s+memory|n-?gram\s+table|mixture[\s-]of[\s-]depths", re.I),
    "roofline_analysis": re.compile(r"roofline|arithmetic\s+intensity|memory[\s-]bound|compute[\s-]bound|hbm\s+bandwidth|bytes\s+transferred", re.I),
    "gpu_hierarchy": re.compile(r"shared\s+memory|\bsram\b|bank\s+conflict|coalesc|warp\s+shuffle|tensor\s+core|occupancy|register\s+spill|l2\s+swizzl", re.I),
    "optimizers_training": re.compile(r"\bmuon\b|newton[\s-]schulz|\badamw\b|\bwsd\b|warmup.?stable.?decay|multi.?token\s+predict|\bmtp\b|zero-[123]|fsdp|tensor\s+parallel", re.I),
    # Data Science & Numerical Python optimization
    "polars_lazy": re.compile(r"\bpolars\b|pl\.(LazyFrame|scan_parquet|col|Expr)|predicate\s+pushdown|projection\s+pushdown", re.I),
    "duckdb_analytical": re.compile(r"\bduckdb\b|vectorized\s+execution|columnar|parquet.*pushdown|window\s+function", re.I),
    "numpy_vectorization": re.compile(r"np\.(einsum|lib\.stride_tricks|as_strided|broadcast_to|ufunc|add\.at|bincount|searchsorted)|vectoriz", re.I),
    "scipy_sparse_opt": re.compile(r"scipy\.(sparse|optimize|linalg|spatial|ndimage|signal)|csr_matrix|csc_matrix|kdtree", re.I),
    "numba_jit": re.compile(r"@(njit|numba\.jit|vectorize|guvectorize)|prange\b"),
    "gbdt_ml": re.compile(r"\b(xgboost|lightgbm|catboost)\b|hist\s+tree|feature\s+engineering|cross[\s-]validation|hyperparameter", re.I),
    "jax_xla": re.compile(r"\bjax\.(jit|vmap|pmap|grad|lax)\b|\bxla\b|sharding", re.I),
    "profiling_bench": re.compile(r"do_bench|cuda\.Event|torch\.profiler|cProfile|line_profiler|nsight|\bncu\b|tflops|gb/s", re.I),
}

ML_DS_IMPORT_RE = re.compile(
    r"\b(torch|triton|numpy|scipy|polars|duckdb|numba|sklearn|scikit-learn|"
    r"xgboost|lightgbm|catboost|jax|cupy|einops|pandas|pyarrow|optuna|transformers|flash_attn|fla)\b"
)

GENERIC_CPP_RE = re.compile(
    r"#include\s*<(iostream|vector|string|map|unordered_map|algorithm|memory|thread|fstream)>|"
    r"\bstd::(vector|string|map|shared_ptr|unique_ptr|cout|cin)\b|"
    r"\bcmake_minimum_required\b"
)


def estimate_tokens(text: str) -> int:
    """Fast tokenizer-agnostic token count estimate (~3.6 chars/tok for code+math+tech prose)."""
    if not text:
        return 0
    return max(1, int(round(len(text) / 3.6)))


def content_hash(text: str, prefix_len: int = 16) -> str:
    """Stable SHA-256 hex prefix for deduplication & deterministic IDs."""
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:prefix_len]


def extract_patterns(text: str, max_patterns: int = 12) -> list[str]:
    """Extract canonical domain/optimization patterns present in a text."""
    # Scan head + tail for very long docs to stay fast while capturing both intro and code.
    sample = text if len(text) <= 24_000 else (text[:16_000] + "\n" + text[-8_000:])
    found: list[str] = []
    for name, rx in PATTERN_REGEXES.items():
        if rx.search(sample):
            found.append(name)
            if len(found) >= max_patterns:
                break
    return found


def has_generic_cpp_noise(text: str) -> bool:
    """Detect generic C/C++ boilerplate we want to avoid in our Python/Triton-first model."""
    return bool(GENERIC_CPP_RE.search(text[:12_000]))


def is_clean_python(text: str, min_chars: int = 180, max_chars: int = 40_000) -> bool:
    """Filter out trivial, auto-generated, or non-code Python files."""
    n = len(text)
    if n < min_chars or n > max_chars:
        return False
    if not any(kw in text for kw in ("def ", "class ", "import ", "from ", "@triton", "@njit")):
        return False
    sample = text[:2000]
    alpha = sum(c.isalpha() for c in sample)
    if alpha < 0.30 * len(sample):
        return False
    lines = text.splitlines()
    if len(lines) < 6:
        return False
    avg_len = n / max(1, len(lines))
    if avg_len > 180:  # minified / giant single-line dumps
        return False
    return True


def ml_ds_relevance_score(text: str) -> int:
    """Score how strongly a document relates to kernels, ML systems, or Data Science optimization."""
    sample = text[:16_000]
    score = len(set(ML_DS_IMPORT_RE.findall(sample)))
    score += 2 * len(extract_patterns(sample, max_patterns=8))
    return score


@dataclass(slots=True)
class DatasetRecord:
    """Canonical tokenizer-agnostic document record."""

    id: str
    text: str
    source: str
    stage: str
    domain: str
    kind: str = "raw_doc"
    license: str = "unknown"
    est_tokens: int = 0
    verified: bool = False
    overlaps_kernelbench: bool = False
    cold_memory_eligible: bool = False
    patterns: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def finalize(self) -> DatasetRecord:
        if not self.id:
            self.id = f"{self.domain}_{content_hash(self.text)}"
        if self.est_tokens <= 0:
            self.est_tokens = estimate_tokens(self.text)
        if not self.patterns:
            self.patterns = extract_patterns(self.text)
        if self.stage not in STAGES:
            raise ValueError(f"Invalid stage={self.stage!r}; expected one of {STAGES}")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetRecord:
        return cls(**data)


def format_reasoning_block(
    *,
    domain: str,
    pattern: str,
    problem: str,
    analysis: str,
    plan: str,
    solution: str,
    verify: str = "",
    hw: str = "rtx5080_sm120",
    speedup: str = "",
    verified: bool = False,
) -> str:
    """Format a canonical reasoning block designed for both Core reasoning and Cold Memory lookup."""
    meta_parts = [f"domain={domain}", f"pattern={pattern}", f"hw={hw}"]
    if speedup:
        meta_parts.append(f"speedup={speedup}")
    meta_parts.append(f"verified={'true' if verified else 'false'}")
    lines = [
        "<|block_start|>",
        f"<|meta|>{'; '.join(meta_parts)}<|/meta|>",
        "<|problem|>",
        problem.strip(),
        "<|/problem|>",
        "<|analysis|>",
        analysis.strip(),
        "<|/analysis|>",
        "<|plan|>",
        plan.strip(),
        "<|/plan|>",
        "<|solution|>",
        solution.strip(),
        "<|/solution|>",
    ]
    if verify.strip():
        lines.extend(["<|verify|>", verify.strip(), "<|/verify|>"])
    lines.append("<|block_end|>")
    return "\n".join(lines)


def format_concept_block(
    *,
    topic: str,
    source_ref: str,
    domain: str,
    intuition: str,
    math_and_cost: str,
    pattern_code: str,
    takeaways: str,
) -> str:
    """Format a distilled paper/blog concept block for the Cold Memory Knowledge Bank."""
    lines = [
        "<|concept_start|>",
        f"<|meta|>domain={domain}; topic={topic}; source={source_ref}<|/meta|>",
        "<|intuition|>",
        intuition.strip(),
        "<|/intuition|>",
        "<|math_and_cost|>",
        math_and_cost.strip(),
        "<|/math_and_cost|>",
        "<|pattern_code|>",
        pattern_code.strip(),
        "<|/pattern_code|>",
        "<|takeaways|>",
        takeaways.strip(),
        "<|/takeaways|>",
        "<|concept_end|>",
    ]
    return "\n".join(lines)


class ZstdShardWriter:
    """Rotating `.jsonl.zst` writer backed by PyArrow's native Zstd streaming codec."""

    def __init__(
        self,
        out_dir: str | Path,
        prefix: str = "shard",
        max_records_per_shard: int = 25_000,
        max_uncompressed_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_records_per_shard = max_records_per_shard
        self.max_uncompressed_bytes = max_uncompressed_bytes

        self._shard_idx = 0
        self._shard_records = 0
        self._shard_bytes = 0
        self._stream: pa.NativeFile | None = None
        self._current_path: Path | None = None

        self.total_records = 0
        self.total_est_tokens = 0
        self.total_bytes = 0
        self.shards_written: list[str] = []

    def _open_next_shard(self) -> None:
        self._close_current_shard()
        path = self.out_dir / f"{self.prefix}_{self._shard_idx:05d}.jsonl.zst"
        self._current_path = path
        self._stream = pa.output_stream(str(path), compression="zstd")
        self._shard_records = 0
        self._shard_bytes = 0
        self._shard_idx += 1
        self.shards_written.append(path.name)

    def _close_current_shard(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def write(self, record: DatasetRecord | dict[str, Any]) -> None:
        if isinstance(record, DatasetRecord):
            record.finalize()
            payload = record.to_dict()
            est_tok = record.est_tokens
        else:
            payload = record
            est_tok = int(payload.get("est_tokens") or estimate_tokens(payload.get("text", "")))

        raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        if (
            self._stream is None
            or self._shard_records >= self.max_records_per_shard
            or self._shard_bytes + len(raw) > self.max_uncompressed_bytes
        ):
            self._open_next_shard()

        assert self._stream is not None
        self._stream.write(raw)
        self._shard_records += 1
        self._shard_bytes += len(raw)
        self.total_records += 1
        self.total_bytes += len(raw)
        self.total_est_tokens += est_tok

    def write_progress(
        self,
        *,
        status: str = "running",
        target_tokens: int = 0,
        scanned: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Write atomic live progress heartbeat for the web dashboard."""
        prog: dict[str, Any] = {
            "prefix": self.prefix,
            "status": status,
            "updated_at": time.time(),
            "total_records": self.total_records,
            "total_est_tokens": self.total_est_tokens,
            "target_tokens": target_tokens,
            "scanned": scanned,
            "total_uncompressed_bytes": self.total_bytes,
            "shards": list(self.shards_written),
        }
        if extra:
            prog.update(extra)
        p = self.out_dir / f"{self.prefix}_progress.json"
        tmp = self.out_dir / f".{self.prefix}_progress.tmp"
        tmp.write_text(json.dumps(prog, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        return p

    def write_stats(self, extra: dict[str, Any] | None = None) -> Path:
        self.write_progress(status="done", extra=extra)
        stats = {
            "prefix": self.prefix,
            "total_records": self.total_records,
            "total_est_tokens": self.total_est_tokens,
            "total_uncompressed_bytes": self.total_bytes,
            "shards": self.shards_written,
        }
        if extra:
            stats.update(extra)
        p = self.out_dir / f"{self.prefix}_stats.json"
        p.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    def close(self) -> None:
        self._close_current_shard()

    def __enter__(self) -> ZstdShardWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def iter_zstd_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line from a `.jsonl.zst` (or plain `.jsonl`) file.

    Resilient to truncated tail frames: yields all complete JSON lines and warns on EOF truncation.
    """
    p = Path(path)
    if p.suffix == ".zst":
        try:
            with pa.input_stream(str(p), compression="zstd") as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8", errors="replace")
                for line in text_stream:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        except OSError as e:
            print(f"  [WARN] Truncated Zstd tail in {p.name} (valid prefix preserved): {e}", flush=True)
    else:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def iter_shard_dir(root: str | Path) -> Iterator[dict[str, Any]]:
    """Iterate all records across all `.jsonl.zst` / `.jsonl` files under a directory."""
    root_p = Path(root)
    files = sorted(
        list(root_p.rglob("*.jsonl.zst")) + list(root_p.rglob("*.jsonl")),
    )
    for fp in files:
        yield from iter_zstd_jsonl(fp)
