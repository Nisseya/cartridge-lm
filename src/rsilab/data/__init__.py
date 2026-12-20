"""Data factory building train/val PyTorch DataLoaders from DataConfig."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader, Dataset

from rsilab.config import DataConfig
from rsilab.data.memmap import MemmapTokenDataset, MultiShardMemmapDataset, load_shard_meta
from rsilab.data.synthetic import (
    IGNORE_INDEX,
    ModularReasoningDataset,
    MQARDataset,
    PointerChasingDataset,
    SelectiveCopyDataset,
)


def build_datasets(
    cfg: DataConfig,
    vocab_size: int,
    seed: int = 1337,
) -> tuple[Dataset, Dataset]:
    """Return (train_dataset, val_dataset) matching `cfg.source`."""
    src = cfg.source
    kw = dict(cfg.synthetic_kwargs)

    if src == "memmap":
        data_dir = Path(cfg.data_dir)
        meta = load_shard_meta(data_dir)
        dtype = meta.get("dtype", "uint16")
        train_subdir = kw.get("train_subdir")
        val_file = kw.get("val_file", "val.bin")

        if train_subdir:
            shard_dir = data_dir / str(train_subdir)
            shards = sorted(shard_dir.glob("*.bin"))
            train_ds: Dataset = MultiShardMemmapDataset(
                bin_paths=shards,
                seq_len=cfg.seq_len,
                dtype=dtype,
                num_samples=kw.get("train_samples"),
                seed=seed,
                deterministic_strided=False,
            )
        elif (data_dir / "train.bin").exists():
            train_ds = MemmapTokenDataset(
                bin_path=data_dir / "train.bin",
                seq_len=cfg.seq_len,
                dtype=dtype,
                num_samples=kw.get("train_samples"),
                seed=seed,
                deterministic_strided=False,
            )
        else:
            shards = sorted(data_dir.glob("train_*.bin"))
            train_ds = MultiShardMemmapDataset(
                bin_paths=shards,
                seq_len=cfg.seq_len,
                dtype=dtype,
                num_samples=kw.get("train_samples"),
                seed=seed,
                deterministic_strided=False,
            )

        val_ds = MemmapTokenDataset(
            bin_path=data_dir / str(val_file),
            seq_len=cfg.seq_len,
            dtype=dtype,
            seed=seed + 99991,
            deterministic_strided=True,
        )
        return train_ds, val_ds

    if src == "synthetic_mqar":
        train_ds = MQARDataset(
            num_samples=kw.get("train_samples", 50_000),
            seq_len=cfg.seq_len,
            vocab_size=vocab_size,
            num_kv_pairs=kw.get("num_kv_pairs", 16),
            seed=seed,
        )
        val_ds = MQARDataset(
            num_samples=kw.get("val_samples", 2_000),
            seq_len=cfg.seq_len,
            vocab_size=vocab_size,
            num_kv_pairs=kw.get("num_kv_pairs", 16),
            seed=seed + 1_000_000,
        )
        return train_ds, val_ds

    if src == "synthetic_reasoning":
        train_ds = ModularReasoningDataset(
            num_samples=kw.get("train_samples", 50_000),
            seq_len=cfg.seq_len,
            vocab_size=vocab_size,
            num_hops=kw.get("num_hops", 6),
            modulus=kw.get("modulus", 32),
            shuffle_clauses=kw.get("shuffle_clauses", True),
            seed=seed,
        )
        val_ds = ModularReasoningDataset(
            num_samples=kw.get("val_samples", 2_000),
            seq_len=cfg.seq_len,
            vocab_size=vocab_size,
            num_hops=kw.get("num_hops", 6),
            modulus=kw.get("modulus", 32),
            shuffle_clauses=kw.get("shuffle_clauses", True),
            seed=seed + 1_000_000,
        )
        return train_ds, val_ds

    if src == "synthetic_copy":
        train_ds = SelectiveCopyDataset(
            num_samples=kw.get("train_samples", 50_000),
            seq_len=cfg.seq_len,
            vocab_size=vocab_size,
            num_signal=kw.get("num_signal", 16),
            seed=seed,
        )
        val_ds = SelectiveCopyDataset(
            num_samples=kw.get("val_samples", 2_000),
            seq_len=cfg.seq_len,
            vocab_size=vocab_size,
            num_signal=kw.get("num_signal", 16),
            seed=seed + 1_000_000,
        )
        return train_ds, val_ds

    if src == "synthetic_pointer":
        train_ds = PointerChasingDataset(
            num_samples=kw.get("train_samples", 80_000),
            seq_len=cfg.seq_len,
            vocab_size=vocab_size,
            num_chains=kw.get("num_chains", 4),
            num_hops=kw.get("num_hops", 5),
            num_values=kw.get("num_values", 16),
            query_all_hops=kw.get("query_all_hops", True),
            seed=seed,
        )
        val_ds = PointerChasingDataset(
            num_samples=kw.get("val_samples", 2_000),
            seq_len=cfg.seq_len,
            vocab_size=vocab_size,
            num_chains=kw.get("num_chains", 4),
            num_hops=kw.get("num_hops", 5),
            num_values=kw.get("num_values", 16),
            query_all_hops=kw.get("query_all_hops", True),
            seed=seed + 1_000_000,
        )
        return train_ds, val_ds

    raise ValueError(
        f"Unknown data source '{src}'. Choose from: "
        "memmap, synthetic_mqar, synthetic_reasoning, synthetic_copy, synthetic_pointer."
    )


def build_dataloaders(
    cfg: DataConfig,
    vocab_size: int,
    batch_size: int,
    seed: int = 1337,
    pin_memory: bool = True,
) -> tuple[DataLoader, DataLoader]:
    train_ds, val_ds = build_datasets(cfg, vocab_size=vocab_size, seed=seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(2, cfg.num_workers),
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader


__all__ = [
    "IGNORE_INDEX",
    "MemmapTokenDataset",
    "MQARDataset",
    "ModularReasoningDataset",
    "PointerChasingDataset",
    "SelectiveCopyDataset",
    "build_dataloaders",
    "build_datasets",
]
