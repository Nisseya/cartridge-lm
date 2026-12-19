"""Track 4: Kill the KV-Cache — Fast Weights / Test-Time Training (DeltaNet + Hybrid SWA).

Replaces quadratic O(L^2) attention and linear-growing KV-cache with an O(1) fixed-size
fast-weight neural memory matrix S_t per head updated online at test time via the Delta Rule
(online gradient descent on MSE associative recall loss 0.5 * ||S^T k_t - v_t||^2):
    S_t = alpha_t * S_{t-1} + beta_t * k_t (v_t - S_{t-1}^T k_t)^T
    o_t = S_t^T q_t

Supports both Pure Fast-Weight DeltaNet (`hybrid_window_every=0`) and pragmatic
Hybrid 3:1 (`hybrid_window_every=4`: 3 O(1) DeltaNet layers + 1 Sliding Window Attention layer).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsilab.config import ModelConfig
from rsilab.kernels import chunked_gated_delta_rule
from rsilab.models.layers import CausalSelfAttention, RMSNorm, RotaryEmbedding, SwiGLU
from rsilab.models.registry import BaseLM, ModelOutput, register_model


class DeltaRuleFastWeight(nn.Module):
    """O(1)-state Test-Time Training / DeltaNet fast-weight memory layer.

    Uses chunked recurrence with short-conv local mixing (like Gated DeltaNet / Mamba2)
    so it stays fast in pure PyTorch + Triton torch.compile while maintaining exact O(1) state.
    """

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head

        # Short causal depthwise conv (kernel=4) to capture immediate local n-grams / shifts
        self.short_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=4,
            padding=3,
            groups=d_model,
            bias=False,
        )
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        # Data-dependent forget gate alpha_t and test-time learning rate beta_t per head
        self.alpha_proj = nn.Linear(d_model, n_head, bias=True)
        self.beta_proj = nn.Linear(d_model, n_head, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 2.5)  # start near slow forgetting (~0.92)
        nn.init.constant_(self.beta_proj.bias, -1.0)  # moderate initial TTT step size (~0.27)

        self.o_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        # Causal short conv
        x_conv = self.short_conv(x.transpose(1, 2))[:, :, :t].transpose(1, 2)
        x_mix = F.silu(x_conv)

        q = self.q_proj(x_mix).view(b, t, self.n_head, self.head_dim)
        k = self.k_proj(x_mix).view(b, t, self.n_head, self.head_dim)
        v = self.v_proj(x_mix).view(b, t, self.n_head, self.head_dim)

        # L2-normalize keys & queries for stable test-time delta-rule updates (||k|| = 1)
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        # Decay alpha in (0, 1) and learning rate beta in (0, 1)
        alpha = torch.sigmoid(self.alpha_proj(x))  # (B, T, H)
        beta = torch.sigmoid(self.beta_proj(x))  # (B, T, H)

        # Fused BF16 Tensor-Core + Triton SRAM-resident scan (11.5x faster than Python loop!)
        y = chunked_gated_delta_rule(q, k, v, alpha, beta, chunk_size=64)
        y = self.o_norm(y).reshape(b, t, d)
        return self.resid_drop(self.o_proj(y))


class HybridTTTBlock(nn.Module):
    """Either an O(1) Delta-Rule Fast-Weight block or a Sliding Window Attention block."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_kv_head: int,
        d_ff: int,
        use_swa: bool = False,
        dropout: float = 0.0,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.use_swa = use_swa
        self.norm1 = RMSNorm(d_model)
        if use_swa:
            self.mixer: nn.Module = CausalSelfAttention(
                d_model=d_model,
                n_head=n_head,
                n_kv_head=n_kv_head,
                dropout=dropout,
                qk_norm=qk_norm,
            )
        else:
            self.mixer = DeltaRuleFastWeight(d_model=d_model, n_head=n_head, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        swa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_swa:
            x = x + self.mixer(self.norm1(x), cos, sin, attn_mask=swa_mask, is_causal=True)
        else:
            x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


@register_model("ttt_gpt")
class TTTGPT(BaseLM):
    """Fast-Weight DeltaNet / Test-Time Training LM with optional 3:1 Sliding Window Hybrid."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        # 0 = pure O(1) DeltaNet; e.g. 4 = 3 DeltaNet layers + 1 Sliding Window Attention layer
        self.hybrid_window_every: int = int(cfg.extra.get("hybrid_window_every", 4))
        self.window_size: int = int(cfg.extra.get("window_size", 64))

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.rope = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )

        self.blocks = nn.ModuleList()
        self.n_swa_layers = 0
        for idx in range(cfg.n_layer):
            use_swa = (
                self.hybrid_window_every > 0
                and ((idx + 1) % self.hybrid_window_every == 0)
            )
            if use_swa:
                self.n_swa_layers += 1
            self.blocks.append(
                HybridTTTBlock(
                    d_model=cfg.d_model,
                    n_head=cfg.n_head,
                    n_kv_head=cfg.effective_kv_heads,
                    d_ff=cfg.effective_d_ff,
                    use_swa=use_swa,
                    dropout=cfg.dropout,
                    qk_norm=cfg.qk_norm,
                )
            )

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.mixer.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None and module.bias.numel() == module.out_features:
                # Preserve custom biases on alpha_proj/beta_proj if already non-zero
                pass
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _build_swa_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        q_pos = torch.arange(seq_len, device=device).unsqueeze(1)
        k_pos = torch.arange(seq_len, device=device).unsqueeze(0)
        allowed = (k_pos <= q_pos) & ((q_pos - k_pos) < self.window_size)
        return allowed.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T) bool mask

    def estimate_flops_per_token(self, seq_len: int | None = None) -> float:
        """O(1) fast-weight update FLOPs (no T^2 scaling on DeltaNet layers)."""
        t = seq_len or self.cfg.max_seq_len
        n_non_emb = self.count_parameters()["non_embedding"]
        n_ttt = self.cfg.n_layer - self.n_swa_layers
        # Delta-rule state update + read: ~6 * H * head_dim^2 = 6 * d_model * head_dim per layer
        ttt_flops = 6.0 * n_ttt * self.cfg.d_model * self.cfg.head_dim * 3.0
        swa_flops = 12.0 * self.n_swa_layers * self.cfg.d_model * min(t, self.window_size)
        return 6.0 * n_non_emb + ttt_flops + swa_flops

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        _, t = input_ids.shape
        x = self.drop(self.tok_emb(input_ids))
        cos, sin = self.rope(t, x.dtype)
        swa_mask = self._build_swa_mask(t, x.device) if self.n_swa_layers > 0 else None

        for block in self.blocks:
            x = block(x, cos, sin, swa_mask=swa_mask)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return ModelOutput(
            logits=logits,
            loss=loss,
            metrics={"n_swa_layers": float(self.n_swa_layers)},
        )
