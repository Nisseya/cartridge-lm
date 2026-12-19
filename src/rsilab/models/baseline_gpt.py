"""Modern Pre-Norm Transformer baseline (Llama/SmolLM-style) for iso-FLOPs comparisons."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsilab.config import ModelConfig
from rsilab.kernels import chunked_linear_cross_entropy
from rsilab.models.layers import RMSNorm, RotaryEmbedding, TransformerBlock
from rsilab.models.registry import BaseLM, ModelOutput, register_model


@register_model("baseline_gpt")
class BaselineGPT(BaseLM):
    """Clean modern autoregressive Transformer baseline (RoPE, RMSNorm, SwiGLU, GQA, SDPA)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.rope = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=cfg.d_model,
                    n_head=cfg.n_head,
                    n_kv_head=cfg.effective_kv_heads,
                    d_ff=cfg.effective_d_ff,
                    dropout=cfg.dropout,
                    qk_norm=cfg.qk_norm,
                )
                for _ in range(cfg.n_layer)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Scaled residual init on output projections (GPT-2 / Llama style)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        _, t = input_ids.shape
        x = self.drop(self.tok_emb(input_ids))
        cos, sin = self.rope(t, x.dtype)

        for block in self.blocks:
            x = block(x, cos, sin, is_causal=True)

        x = self.final_norm(x)
        use_chunked_ce = bool(self.cfg.extra.get("use_chunked_ce", False))
        if targets is not None and use_chunked_ce and self.training:
            loss = chunked_linear_cross_entropy(x, self.lm_head.weight, targets)
            return ModelOutput(logits=None, loss=loss)

        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return ModelOutput(logits=logits, loss=loss)
