"""High-performance Triton & memory-efficient CUDA kernels with pure-PyTorch Mac MPS / CPU fallbacks."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rsilab.kernels.fp8_linear import FP8Linear, convert_linears_to_fp8
from rsilab.kernels.gated_delta_triton import chunked_gated_delta_rule, exact_wy_gated_delta_rule

try:
    from rsilab.kernels.chunked_ce import chunked_linear_cross_entropy
except ImportError:
    def chunked_linear_cross_entropy(
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_tokens: int = 2048,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Pure-PyTorch chunked linear cross-entropy fallback for macOS MPS / CPU (no Triton required)."""
        flat_h = hidden.reshape(-1, hidden.size(-1))
        flat_y = targets.reshape(-1)
        valid = (flat_y != ignore_index).sum().clamp_min(1)
        total = flat_h.new_zeros((), dtype=torch.float32)
        for s in range(0, flat_h.size(0), chunk_tokens):
            logits_c = F.linear(flat_h[s : s + chunk_tokens], lm_head_weight.to(flat_h.dtype))
            total = total + F.cross_entropy(
                logits_c.float(), flat_y[s : s + chunk_tokens], ignore_index=ignore_index, reduction="sum"
            )
        return total / valid.float()

try:
    from rsilab.kernels.fp8_rowwise import (
        FP8RowwiseLinear,
        convert_linears_to_fp8_rowwise,
        fp8_quant_colwise_transpose,
        fp8_quant_rowwise,
    )
except ImportError:
    FP8RowwiseLinear = FP8Linear  # type: ignore[misc,assignment]
    convert_linears_to_fp8_rowwise = convert_linears_to_fp8  # type: ignore[assignment]
    fp8_quant_colwise_transpose = None  # type: ignore[assignment]
    fp8_quant_rowwise = None  # type: ignore[assignment]

__all__ = [
    "FP8Linear",
    "FP8RowwiseLinear",
    "chunked_gated_delta_rule",
    "chunked_linear_cross_entropy",
    "convert_linears_to_fp8",
    "convert_linears_to_fp8_rowwise",
    "exact_wy_gated_delta_rule",
    "fp8_quant_colwise_transpose",
    "fp8_quant_rowwise",
]
