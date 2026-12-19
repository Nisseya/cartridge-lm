"""Hardware detection, seeding, precision helpers, and FLOPs utilities."""

from __future__ import annotations

import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def ensure_c_compiler() -> str | None:
    """Ensure a C compiler is available for Triton / torch.compile.

    Uses system CC/gcc/clang if present, otherwise falls back automatically
    to the bundled userspace ziglang wrapper (`scripts/zig_cc.sh`).
    """
    existing = os.environ.get("CC")
    if existing and (shutil.which(existing) or Path(existing).is_file()):
        return existing
    for candidate in ("gcc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found

    # Locate scripts/zig_cc.sh relative to package root
    repo_root = Path(__file__).resolve().parents[3]
    zig_wrapper = repo_root / "scripts" / "zig_cc.sh"
    if zig_wrapper.is_file():
        os.environ["CC"] = str(zig_wrapper)
        os.environ.setdefault("ZIG_GLOBAL_CACHE_DIR", "/tmp/zig_cache")
        os.environ.setdefault("ZIG_LOCAL_CACHE_DIR", "/tmp/zig_cache")
        return str(zig_wrapper)
    return None


def ensure_triton_cache() -> None:
    """Ensure Triton cache points to a writable directory."""
    if "TRITON_CACHE_DIR" in os.environ:
        return
    default_dir = Path.home() / ".triton"
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        os.environ["TRITON_CACHE_DIR"] = "/tmp/triton_cache"


@dataclass
class DeviceInfo:
    device: torch.device
    name: str
    is_cuda: bool
    bf16_supported: bool
    vram_gb: float
    capability: tuple[int, int] | None


def resolve_device(requested: str = "auto") -> DeviceInfo:
    if requested == "auto":
        use_cuda = torch.cuda.is_available()
    elif requested.startswith("cuda"):
        use_cuda = True
    else:
        use_cuda = False

    if use_cuda and torch.cuda.is_available():
        device = torch.device(requested if requested.startswith("cuda") else "cuda")
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        return DeviceInfo(
            device=device,
            name=props.name,
            is_cuda=True,
            bf16_supported=torch.cuda.is_bf16_supported(),
            vram_gb=props.total_memory / (1024**3),
            capability=(props.major, props.minor),
        )

    return DeviceInfo(
        device=torch.device("cpu"),
        name="CPU",
        is_cuda=False,
        bf16_supported=False,
        vram_gb=0.0,
        capability=None,
    )


def configure_torch_backends(enable_tf32: bool = True) -> None:
    """Configure fast math backends (TF32, cuDNN, Triton cache & C compiler) for training."""
    ensure_c_compiler()
    ensure_triton_cache()
    if enable_tf32 and torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_autocast_dtype(precision: str, device_info: DeviceInfo) -> torch.dtype | None:
    if precision == "fp32" or not device_info.is_cuda:
        return None
    if precision == "bf16":
        if not device_info.bf16_supported:
            return torch.float16
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported precision: {precision}")


def peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024**2)
