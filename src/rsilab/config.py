"""Typed experiment configuration with YAML serialization and CLI overrides."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    arch: str = "baseline_gpt"
    vocab_size: int = 50304  # GPT-2 (50257) padded to multiple of 64 for Tensor Cores
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int | None = None  # Defaults to n_head (MHA); set < n_head for GQA
    d_model: int = 384
    d_ff: int | None = None  # Defaults to SwiGLU ~8/3 * d_model rounded to 64
    max_seq_len: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    qk_norm: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})")
        return self.d_model // self.n_head

    @property
    def effective_kv_heads(self) -> int:
        kv = self.n_head if self.n_kv_head is None else self.n_kv_head
        if self.n_head % kv != 0:
            raise ValueError(f"n_head ({self.n_head}) must be divisible by n_kv_head ({kv})")
        return kv

    @property
    def effective_d_ff(self) -> int:
        if self.d_ff is not None:
            return self.d_ff
        # Standard SwiGLU hidden dim (~8/3 * d_model) rounded to multiple of 64
        raw = int(8 * self.d_model / 3)
        return ((raw + 63) // 64) * 64


@dataclass
class DataConfig:
    source: str = "synthetic_mqar"  # memmap | synthetic_mqar | synthetic_reasoning | synthetic_copy
    data_dir: str = "data/tinystories"
    seq_len: int = 512
    tokenizer: str = "gpt2"
    num_workers: int = 2
    synthetic_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    run_name: str = "exp"
    output_dir: str = "runs"
    seed: int = 1337
    max_steps: int = 1000
    batch_size: int = 32
    grad_accum_steps: int = 1
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    lr_schedule: str = "cosine"  # cosine | wsd
    wsd_decay_frac: float = 0.15  # Fraction of total steps for final WSD decay phase
    optimizer: str = "adamw"  # adamw | muon
    muon_lr: float | None = None  # Defaults to 2.0 * lr (Moonlight RMS-matched scaling)
    muon_momentum: float = 0.95
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 100
    precision: str = "bf16"  # bf16 | fp16 | fp32
    use_fp8: bool = False    # Blackwell/Hopper FP8 Tensor-Core Linear (torch._scaled_mm)
    compile_model: bool = False
    eval_interval: int = 100
    eval_batches: int = 20
    log_interval: int = 10
    save_interval: int = 500
    use_tensorboard: bool = True
    device: str = "auto"  # auto | cuda | cpu
    resume_from: str | None = None  # Exact resume (model + optimizer + step)
    init_from: str | None = None  # Weight-only transfer (new optimizer / WSD annealing / seq_len)


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    notes: str = ""
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        model_cfg = ModelConfig(**raw.get("model", {}))
        data_cfg = DataConfig(**raw.get("data", {}))
        train_cfg = TrainConfig(**raw.get("train", {}))
        return cls(
            model=model_cfg,
            data=data_cfg,
            train=train_cfg,
            notes=raw.get("notes", ""),
            tags=list(raw.get("tags", [])),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)


_SCI_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def _parse_override_value(raw_val: str) -> Any:
    val = yaml.safe_load(raw_val)
    # PyYAML (YAML 1.1) parses '3e-3' without a decimal point as str; coerce scientific notation.
    if isinstance(val, str) and _SCI_FLOAT_RE.match(val.strip()):
        return float(val)
    return val


def apply_overrides(cfg: ExperimentConfig, overrides: list[str]) -> ExperimentConfig:
    """Apply dotted key=value CLI overrides (e.g. 'train.max_steps=500', 'model.extra.loops=4')."""
    data = cfg.to_dict()
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected key=value.")
        key_path, raw_val = item.split("=", 1)
        val = _parse_override_value(raw_val)
        keys = key_path.split(".")
        cursor: Any = data
        for k in keys[:-1]:
            if k not in cursor or not isinstance(cursor[k], dict):
                cursor[k] = {}
            cursor = cursor[k]
        cursor[keys[-1]] = val
    return ExperimentConfig.from_dict(data)
