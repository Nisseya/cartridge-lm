"""High-performance Triton & memory-efficient CUDA kernels for RTX 5080 (Blackwell sm_120)."""

from rsilab.kernels.chunked_ce import chunked_linear_cross_entropy
from rsilab.kernels.gated_delta_triton import chunked_gated_delta_rule, exact_wy_gated_delta_rule

__all__ = [
    "chunked_gated_delta_rule",
    "chunked_linear_cross_entropy",
    "exact_wy_gated_delta_rule",
]
