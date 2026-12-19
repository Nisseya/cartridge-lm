"""Unit tests for the observability, diagnostics, and pedagogical digest engine."""

from __future__ import annotations

import json
from pathlib import Path

from rsilab.engine.observability import (
    ARCHITECTURE_CARDS,
    GLOSSARY,
    collect_lab_state,
    generate_digest_markdown,
)


def _write_fake_run(
    run_dir: Path,
    run_name: str,
    arch: str,
    completed: bool = True,
    val_losses: tuple[float, float] = (6.0, 5.1),
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        f"model:\n  arch: {arch}\n  n_layer: 6\n  d_model: 384\n  n_head: 6\n"
        f"data:\n  source: memmap\n  data_dir: data/fineweb-edu-25m\n  seq_len: 256\n  tokenizer: gpt2\n"
        f"train:\n  run_name: {run_name}\n  max_steps: 100\n  lr: 0.0008\n  precision: bf16\n",
        encoding="utf-8",
    )
    records = [
        {
            "type": "train",
            "step": 50,
            "tokens_seen": 819200,
            "flops_seen": 5e13,
            "train_loss": val_losses[0] - 0.1,
            "grad_norm": 0.7,
            "lr": 0.0006,
            "tok_per_sec": 180000.0,
            "peak_vram_mb": 5200.0,
            "elapsed_s": 5.0,
        },
        {
            "type": "eval",
            "step": 50,
            "tokens_seen": 819200,
            "flops_seen": 5e13,
            "elapsed_s": 5.2,
            "peak_vram_mb": 5200.0,
            "val_loss": val_losses[0],
            "val_ppl": 403.4,
            "val_acc": 0.18,
        },
        {
            "type": "train",
            "step": 100 if completed else 70,
            "tokens_seen": 1638400 if completed else 1146880,
            "flops_seen": 1e14 if completed else 7e13,
            "train_loss": val_losses[1] - 0.1,
            "grad_norm": 0.65,
            "lr": 0.0001,
            "tok_per_sec": 182000.0,
            "peak_vram_mb": 5200.0,
            "elapsed_s": 10.0,
        },
        {
            "type": "eval",
            "step": 100 if completed else 70,
            "tokens_seen": 1638400 if completed else 1146880,
            "flops_seen": 1e14 if completed else 7e13,
            "elapsed_s": 10.2,
            "peak_vram_mb": 5200.0,
            "val_loss": val_losses[1],
            "val_ppl": 164.0,
            "val_acc": 0.23,
            "val_effective_depth": 6.0,
        },
    ]
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    if completed:
        summary = {
            "run_dir": str(run_dir),
            "run_name": run_name,
            "arch": arch,
            "data_source": "memmap",
            "params_total": 29939328,
            "params_non_embedding": 10622592,
            "steps": 100,
            "tokens_seen": 1638400,
            "flops_seen": 1e14,
            "best_val_loss": min(val_losses),
            "final_val_loss": val_losses[-1],
            "final_val_ppl": 164.0,
            "final_val_acc": 0.23,
            "avg_tok_per_sec": 181000.0,
            "peak_vram_mb": 5200.0,
            "elapsed_s": 10.2,
            "device": "RTX 5080",
            "precision": "bf16",
        }
        (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_collect_lab_state_detects_completed_and_live_runs(tmp_path: Path) -> None:
    _write_fake_run(tmp_path / "bench_suite" / "run_base", "fw_baseline_6L", "baseline_gpt", completed=True)
    _write_fake_run(
        tmp_path / "bench_suite" / "run_loop",
        "fw_t1_looped_3Lx2",
        "looped_gpt",
        completed=False,
        val_losses=(6.2, 5.05),
    )

    state = collect_lab_state(tmp_path, include_gpu=False)

    assert state["overview"]["total_runs"] == 2
    assert state["overview"]["completed_runs"] == 1
    assert state["overview"]["active_runs"] == 1
    assert len(state["families"]) == 1
    assert state["families"][0]["id"] == "fineweb_bpe"
    assert len(state["families"][0]["insights"]) >= 2

    by_name = {r["run_name"]: r for r in state["runs"]}
    assert by_name["fw_baseline_6L"]["status"] == "completed"
    assert by_name["fw_t1_looped_3Lx2"]["status"] == "running"
    assert by_name["fw_t1_looped_3Lx2"]["progress_pct"] == 70.0
    assert by_name["fw_t1_looped_3Lx2"]["eta_s"] is not None
    assert "val_effective_depth" in by_name["fw_t1_looped_3Lx2"]["custom_metrics"]
    assert by_name["fw_baseline_6L"]["best_bpb"] is not None

    # Narrative brief checks
    nar = state["narrative"]
    assert nar["headline"]
    assert len(nar["views"]) == 1
    assert nar["views"][0]["id"] == "fineweb_bpe"
    assert len(nar["views"][0]["rows"]) == 2
    assert any(r["artifact_href"] == "artifacts/track1_looped.html" for r in nar["views"][0]["rows"])


def test_generate_digest_markdown_and_knowledge_base(tmp_path: Path) -> None:
    _write_fake_run(tmp_path / "r1", "fw_baseline_6L", "baseline_gpt", completed=True)
    state = collect_lab_state(tmp_path, include_gpu=False)
    md = generate_digest_markdown(state)

    assert "# Journal Pédagogique du Labo `rsilab`" in md
    assert "fw_baseline_6L" in md
    assert "Mini-Guide" in md
    assert len(ARCHITECTURE_CARDS) == 8
    assert len(GLOSSARY) >= 6
