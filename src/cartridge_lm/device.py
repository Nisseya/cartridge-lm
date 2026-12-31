"""Device & Autocast Abstraction for Linux/Windows CUDA (Blackwell NVFP4 / Basalt), macOS Apple Silicon (MPS / Strata), and CPU."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch


def resolve_device(preferred: str = "auto") -> torch.device:
    """Resolve `auto` to `cuda` -> `mps` (Apple Silicon Metal) -> `cpu`."""
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_dtype(device: torch.device) -> torch.dtype:
    """Return best mixed-precision dtype supported natively on `device`."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        # Apple Silicon M2/M3/M4 on PyTorch >= 2.3 supports native bfloat16; fallback cleanly to float16 if not.
        try:
            _ = (torch.ones(2, device="mps", dtype=torch.bfloat16) + 1.0)
            return torch.bfloat16
        except Exception:
            return torch.float16
    return torch.float32


@contextlib.contextmanager
def device_autocast(device: torch.device) -> Iterator[None]:
    """Cross-platform `torch.amp.autocast` (`cuda`, `mps`; native FP32 on `cpu` to avoid slow software BF16 emulation)."""
    dt = resolve_amp_dtype(device)
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=dt):
            yield
    elif device.type == "mps":
        try:
            with torch.amp.autocast("mps", dtype=dt):
                yield
        except Exception:
            yield
    else:
        yield


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()
