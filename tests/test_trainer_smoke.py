"""End-to-end smoke test for the training engine and config override pipeline."""

from __future__ import annotations

from pathlib import Path

from rsilab.config import ExperimentConfig, apply_overrides
from rsilab.engine import train
from rsilab.utils import JsonlLogger


def test_trainer_smoke_cpu(tmp_path: Path) -> None:
    cfg = ExperimentConfig()
    cfg = apply_overrides(
        cfg,
        [
            "model.vocab_size=64",
            "model.n_layer=1",
            "model.n_head=2",
            "model.d_model=32",
            "model.max_seq_len=32",
            "data.source=synthetic_mqar",
            "data.seq_len=32",
            "data.num_workers=0",
            "data.synthetic_kwargs.num_kv_pairs=4",
            "data.synthetic_kwargs.train_samples=64",
            "data.synthetic_kwargs.val_samples=32",
            f"train.output_dir={tmp_path}",
            "train.run_name=smoke_test",
            "train.max_steps=5",
            "train.batch_size=8",
            "train.eval_interval=5",
            "train.eval_batches=2",
            "train.log_interval=5",
            "train.save_interval=5",
            "train.use_tensorboard=false",
            "train.device=cpu",
            "train.precision=fp32",
        ],
    )

    summary = train(cfg)
    run_dir = Path(summary["run_dir"])
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "best.pt").exists()

    records = JsonlLogger.read(run_dir / "metrics.jsonl")
    assert any(r["type"] == "eval" for r in records)
    assert summary["tokens_seen"] == 5 * 8 * 32


def test_override_parses_scientific_notation() -> None:
    cfg = apply_overrides(ExperimentConfig(), ["train.lr=3e-3", "model.extra.loops=4"])
    assert isinstance(cfg.train.lr, float)
    assert cfg.train.lr == 3e-3
    assert cfg.model.extra["loops"] == 4
