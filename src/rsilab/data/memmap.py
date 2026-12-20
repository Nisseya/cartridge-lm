"""Fast zero-copy binary memmap datasets for single-file or multi-shard pre-tokenized corpora."""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class MemmapTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-mapped contiguous token array yielding (input_ids, targets) chunks."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        dtype: str = "uint16",
        num_samples: int | None = None,
        seed: int = 1337,
        deterministic_strided: bool = False,
    ) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(
                f"Token shard not found: {self.bin_path}. "
                f"Run `uv run python scripts/prepare_data.py --help` to build shards."
            )
        self.seq_len = seq_len
        self.np_dtype = np.dtype(dtype)
        self.data = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        self.total_tokens = len(self.data)
        if self.total_tokens <= seq_len + 1:
            raise ValueError(
                f"Shard {self.bin_path} has only {self.total_tokens} tokens, "
                f"which is too small for seq_len={seq_len}."
            )
        self.max_start = self.total_tokens - seq_len - 1
        self.deterministic_strided = deterministic_strided
        self.seed = seed

        if deterministic_strided:
            self._num_samples = max(1, (self.total_tokens - 1) // seq_len)
        else:
            self._num_samples = num_samples or max(1, (self.total_tokens - 1) // seq_len)

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.deterministic_strided:
            start = (idx * self.seq_len) % self.max_start
        else:
            # Exact non-overlapping tiling across the full shard; DataLoader(shuffle=True)
            # randomizes chunk order while guaranteeing 100% unique token coverage per epoch.
            base = (idx * self.seq_len) % self.max_start
            jitter = (self.seed * 1009 + idx * 31) % min(self.seq_len, max(1, self.max_start - base))
            start = min(base + jitter, self.max_start - 1)

        chunk = np.asarray(self.data[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class MultiShardMemmapDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Extensible zero-copy memmap dataset spanning an arbitrary list of `.bin` shards.

    Drop additional `train_XXX.bin` shards into the directory at any time between WSD Stable
    checkpoints and resume seamlessly without changing code or re-packing earlier shards!
    """

    def __init__(
        self,
        bin_paths: list[Path],
        seq_len: int,
        dtype: str = "uint16",
        num_samples: int | None = None,
        seed: int = 1337,
        deterministic_strided: bool = False,
    ) -> None:
        if not bin_paths:
            raise FileNotFoundError("MultiShardMemmapDataset received an empty shard list.")
        self.bin_paths = [Path(p) for p in bin_paths]
        self.seq_len = seq_len
        self.np_dtype = np.dtype(dtype)
        self.deterministic_strided = deterministic_strided
        self.seed = seed

        self.shards: list[np.memmap] = []
        self.shard_max_starts: list[int] = []
        self.cum_samples: list[int] = []
        total_toks = 0
        running_samples = 0

        for p in self.bin_paths:
            mm = np.memmap(p, dtype=self.np_dtype, mode="r")
            n = len(mm)
            if n <= seq_len + 1:
                continue
            self.shards.append(mm)
            self.shard_max_starts.append(n - seq_len - 1)
            total_toks += n
            running_samples += (n - 1) // seq_len
            self.cum_samples.append(running_samples)

        if not self.shards:
            raise ValueError(
                f"No shard in {self.bin_paths[0].parent} has > {seq_len + 1} tokens."
            )
        self.total_tokens = total_toks
        self.total_natural_samples = running_samples
        self._num_samples = running_samples if deterministic_strided else (num_samples or running_samples)

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        gidx = idx % self.total_natural_samples
        shard_idx = bisect.bisect_right(self.cum_samples, gidx)
        prev_cum = self.cum_samples[shard_idx - 1] if shard_idx > 0 else 0
        local_idx = gidx - prev_cum

        mm = self.shards[shard_idx]
        max_start = self.shard_max_starts[shard_idx]
        if self.deterministic_strided:
            start = (local_idx * self.seq_len) % max_start
        else:
            base = (local_idx * self.seq_len) % max_start
            jitter = (self.seed * 1009 + gidx * 31) % min(self.seq_len, max(1, max_start - base))
            start = min(base + jitter, max_start - 1)

        chunk = np.asarray(mm[start : start + self.seq_len + 1], dtype=np.int64)
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])


def load_shard_meta(data_dir: str | Path) -> dict[str, Any]:
    meta_path = Path(data_dir) / "meta.json"
    if not meta_path.exists():
        return {"dtype": "uint16", "vocab_size": 50304}
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)
