"""Model base interface and plugin registry for rapid architecture prototyping."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsilab.config import ModelConfig


@dataclass
class ModelOutput:
    """Standardized output returned by every architecture in rsilab."""

    logits: torch.Tensor | None
    loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    metrics: dict[str, float | torch.Tensor] = field(default_factory=dict)


class BaseLM(nn.Module):
    """Common interface for all language model architectures (AR, Looped, TTT, Diffusion, etc.)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        raise NotImplementedError

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb = 0
        for _name, module in self.named_modules():
            if isinstance(module, nn.Embedding):
                emb += sum(p.numel() for p in module.parameters())
        return {
            "total": total,
            "trainable": trainable,
            "non_embedding": max(0, total - emb),
        }

    def estimate_flops_per_token(self, seq_len: int | None = None) -> float:
        """Estimate training FLOPs (forward + backward) per token.

        Defaults to the standard dense Transformer approximation:
        6 * N_non_emb + 12 * L * d_model * T (attention term).
        Subclasses (e.g. Looped, MoE, TTT, Block Diffusion) should override this
        for accurate iso-FLOPs comparisons.
        """
        t = seq_len or self.cfg.max_seq_len
        n_non_emb = self.count_parameters()["non_embedding"]
        attn_flops = 12.0 * self.cfg.n_layer * self.cfg.d_model * t
        return 6.0 * n_non_emb + attn_flops

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int | None = 50,
    ) -> torch.Tensor:
        """Simple autoregressive generation baseline; override for non-AR architectures."""
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            out = self(idx_cond)
            logits = out.logits[:, -1, :]
            if temperature <= 0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx


_MODEL_REGISTRY: dict[str, type[BaseLM]] = {}


def register_model(name: str) -> Callable[[type[BaseLM]], type[BaseLM]]:
    """Decorator to register an architecture class under a short string name."""

    def decorator(cls: type[BaseLM]) -> type[BaseLM]:
        if name in _MODEL_REGISTRY:
            raise ValueError(f"Model architecture '{name}' is already registered.")
        _MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def build_model(cfg: ModelConfig) -> BaseLM:
    if cfg.arch not in _MODEL_REGISTRY:
        available = ", ".join(sorted(_MODEL_REGISTRY))
        raise KeyError(f"Unknown model arch '{cfg.arch}'. Available: [{available}]")
    return _MODEL_REGISTRY[cfg.arch](cfg)


def list_models() -> list[str]:
    return sorted(_MODEL_REGISTRY)
