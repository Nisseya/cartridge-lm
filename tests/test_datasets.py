"""Unit tests for synthetic benchmarks and memmap binary dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rsilab.data import (
    IGNORE_INDEX,
    MemmapTokenDataset,
    ModularReasoningDataset,
    MQARDataset,
    PointerChasingDataset,
    SelectiveCopyDataset,
)


def test_mqar_dataset_validity() -> None:
    ds = MQARDataset(num_samples=16, seq_len=64, vocab_size=128, num_kv_pairs=8, seed=42)
    x, y = ds[0]
    assert x.shape == (64,)
    assert y.shape == (64,)
    valid = y != IGNORE_INDEX
    # Exactly 8 recall positions
    assert int(valid.sum().item()) == 8
    # Verify recalled values match the earlier KV pairs in the prefix
    kv_map = {int(x[2 * i]): int(x[2 * i + 1]) for i in range(8)}
    for pos in torch.nonzero(valid, as_tuple=False).flatten().tolist():
        query_key = int(x[pos])
        expected_val = int(y[pos])
        assert kv_map[query_key] == expected_val


def test_modular_reasoning_dataset_validity() -> None:
    ds = ModularReasoningDataset(
        num_samples=16,
        seq_len=96,
        vocab_size=128,
        num_hops=5,
        modulus=17,
        shuffle_clauses=True,
        seed=7,
    )
    x, y = ds[0]
    assert x.shape == (96,)
    assert y.shape == (96,)
    valid = y != IGNORE_INDEX
    assert int(valid.sum().item()) == 1
    ans = int(y[valid].item())
    assert ds.val_offset <= ans < ds.val_offset + ds.modulus


def test_selective_copy_dataset() -> None:
    ds = SelectiveCopyDataset(num_samples=10, seq_len=64, vocab_size=32, num_signal=8, seed=9)
    x, y = ds[0]
    assert x.shape == (64,)
    assert y.shape == (64,)
    valid = y != IGNORE_INDEX
    assert int(valid.sum().item()) == 8


def test_pointer_chasing_dataset() -> None:
    ds = PointerChasingDataset(
        num_samples=16,
        seq_len=128,
        vocab_size=256,
        num_chains=4,
        num_hops=5,
        num_values=16,
        query_all_hops=True,
        seed=123,
    )
    x, y = ds[0]
    assert x.shape == (128,)
    assert y.shape == (128,)
    valid = y != IGNORE_INDEX
    assert int(valid.sum().item()) == 6
    for ans in y[valid].tolist():
        assert ds.val_offset <= ans < ds.val_offset + ds.num_values


def test_memmap_dataset_roundtrip(tmp_path: Path) -> None:
    arr = np.arange(0, 1000, dtype=np.uint16)
    bin_path = tmp_path / "train.bin"
    arr.tofile(bin_path)

    ds = MemmapTokenDataset(bin_path, seq_len=16, dtype="uint16", deterministic_strided=True)
    x, y = ds[0]
    assert x.shape == (16,)
    assert y.shape == (16,)
    assert torch.equal(x + 1, y)
