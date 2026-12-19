"""Training and evaluation engine exports."""

from rsilab.engine.metrics import load_run_summaries, plot_runs, print_comparison_table
from rsilab.engine.muon import MuonWithAuxAdam, partition_muon_params
from rsilab.engine.observability import collect_lab_state, generate_digest_markdown
from rsilab.engine.trainer import evaluate_model, train

__all__ = [
    "MuonWithAuxAdam",
    "collect_lab_state",
    "evaluate_model",
    "generate_digest_markdown",
    "load_run_summaries",
    "partition_muon_params",
    "plot_runs",
    "print_comparison_table",
    "train",
]
