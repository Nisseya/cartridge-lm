"""Model registry exports. Import new architecture modules here to auto-register them."""

from rsilab.models import (  # noqa: F401
    baseline_gpt,
    bitnet_gpt,
    block_diffusion_gpt,
    brain_cerebellum,
    entropy_patch_gpt,
    looped_gpt,
    micro_qwen4,
    pkm_gpt,
    ttt_gpt,
)
from rsilab.models.registry import BaseLM, ModelOutput, build_model, list_models, register_model

__all__ = [
    "BaseLM",
    "ModelOutput",
    "build_model",
    "list_models",
    "register_model",
]
