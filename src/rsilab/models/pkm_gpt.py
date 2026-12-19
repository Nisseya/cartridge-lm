"""Track 2: Brain vs Hard Drive — Sparse Product Key Memory (PKM) Transformer.

Separates compact dense reasoning layers ("brain") from a large sparse addressable
key-value memory table ("hard drive") queried only at selected middle layers.
Only top-k memory slots out of K = sqrt(K) x sqrt(K) are accessed per token,
keeping >99% of memory parameters cold on every forward pass.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsilab.config import ModelConfig
from rsilab.models.layers import RMSNorm, RotaryEmbedding, TransformerBlock
from rsilab.models.registry import BaseLM, ModelOutput, register_model


class ProductKeyMemory(nn.Module):
    """Product Key Memory layer (Lample et al., 2019 / Meta Memory Layers).

    Factorizes K = n_keys^2 memory slots into two sub-key tables of size `n_keys` each,
    finding exact top-k matches in O(sqrt(K)) instead of O(K) and gathering only top-k values.
    """

    def __init__(
        self,
        d_model: int,
        n_keys: int = 128,  # Total slots K = n_keys^2 (128^2 = 16,384)
        k_dim: int = 128,
        v_dim: int | None = None,
        n_heads: int = 4,
        top_k: int = 16,
    ) -> None:
        super().__init__()
        if k_dim % 2 != 0:
            raise ValueError(f"k_dim ({k_dim}) must be even.")
        self.d_model = d_model
        self.n_keys = n_keys
        self.num_slots = n_keys * n_keys
        self.k_dim = k_dim
        self.half_k = k_dim // 2
        self.v_dim = v_dim or d_model
        self.n_heads = n_heads
        self.top_k = min(top_k, self.num_slots)

        self.q_proj = nn.Linear(d_model, n_heads * k_dim, bias=False)
        self.q_norm = RMSNorm(k_dim)

        # Sub-key tables: (n_heads, 2, n_keys, k_dim // 2)
        self.sub_keys = nn.Parameter(
            torch.randn(n_heads, 2, n_keys, self.half_k) / math.sqrt(self.half_k)
        )
        # Large cold value memory table: (num_slots, v_dim)
        self.values = nn.Embedding(self.num_slots, self.v_dim)
        nn.init.normal_(self.values.weight, mean=0.0, std=0.02)

        self.out_proj = nn.Linear(self.v_dim, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (memory_output, slot_utilization_entropy)."""
        b, t, _ = x.shape
        bt = b * t
        q = self.q_proj(x).view(bt, self.n_heads, self.k_dim)
        q = self.q_norm(q)
        q1, q2 = q.chunk(2, dim=-1)  # (BT, H, half_k)

        # Sub-key scores: (BT, H, n_keys)
        s1 = torch.einsum("bhd,hkd->bhk", q1, self.sub_keys[:, 0].to(q.dtype))
        s2 = torch.einsum("bhd,hkd->bhk", q2, self.sub_keys[:, 1].to(q.dtype))

        cand = min(self.top_k, self.n_keys)
        top_s1, idx1 = torch.topk(s1, k=cand, dim=-1)  # (BT, H, cand)
        top_s2, idx2 = torch.topk(s2, k=cand, dim=-1)

        # Cartesian combination of top candidates: (BT, H, cand * cand)
        comb_scores = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).reshape(bt, self.n_heads, -1)
        comb_indices = (
            idx1.unsqueeze(-1) * self.n_keys + idx2.unsqueeze(-2)
        ).reshape(bt, self.n_heads, -1)

        # Final top-k slots per head
        final_scores, best_pos = torch.topk(comb_scores, k=self.top_k, dim=-1)  # (BT, H, top_k)
        final_indices = torch.gather(comb_indices, dim=-1, index=best_pos)  # (BT, H, top_k)
        weights = F.softmax(final_scores.float(), dim=-1).to(x.dtype)

        # Gather ONLY active top-k memory rows (sparse lookup)
        vals = self.values(final_indices)  # (BT, H, top_k, v_dim)
        # Weighted sum over top_k and average over heads
        mem = torch.einsum("bhk,bhkd->bhd", weights, vals).mean(dim=1)  # (BT, v_dim)
        out = self.out_proj(mem).view(b, t, self.d_model)

        # Compute approximate active-weight entropy (health check against slot collapse)
        with torch.no_grad():
            p = weights.float().clamp_min(1e-8)
            entropy = -(p * p.log()).sum(dim=-1).mean()
        return out, entropy


@register_model("pkm_gpt")
class PKMGPT(BaseLM):
    """Compact Transformer brain + sparse Product Key Memory hard drive (Track 2)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.pkm_n_keys: int = int(cfg.extra.get("pkm_n_keys", 128))  # 16,384 slots
        self.pkm_k_dim: int = int(cfg.extra.get("pkm_k_dim", 128))
        self.pkm_v_dim: int = int(cfg.extra.get("pkm_v_dim", cfg.d_model))
        self.pkm_heads: int = int(cfg.extra.get("pkm_heads", 4))
        self.pkm_top_k: int = int(cfg.extra.get("pkm_top_k", 16))
        default_layers = [cfg.n_layer // 2]
        self.pkm_layers: set[int] = set(cfg.extra.get("pkm_layers", default_layers))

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

        self.pkm_modules = nn.ModuleDict()
        self.pkm_norms = nn.ModuleDict()
        for idx in sorted(self.pkm_layers):
            if 0 <= idx < cfg.n_layer:
                self.pkm_norms[str(idx)] = RMSNorm(cfg.d_model)
                self.pkm_modules[str(idx)] = ProductKeyMemory(
                    d_model=cfg.d_model,
                    n_keys=self.pkm_n_keys,
                    k_dim=self.pkm_k_dim,
                    v_dim=self.pkm_v_dim,
                    n_heads=self.pkm_heads,
                    top_k=self.pkm_top_k,
                )

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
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

    def estimate_flops_per_token(self, seq_len: int | None = None) -> float:
        """Count ONLY active compute FLOPs (dense brain + O(sqrt(K)) key lookup + top-k gather).

        Cold memory table parameters are excluded because >99% are untouched per token.
        """
        t = seq_len or self.cfg.max_seq_len
        dense_params = sum(p.numel() for p in self.blocks.parameters())
        attn_flops = 12.0 * self.cfg.n_layer * self.cfg.d_model * t

        # Active PKM FLOPs per layer: q_proj + sub-key dot products + top-k weighted sum + out_proj
        pkm_flops = 0.0
        for _ in self.pkm_modules.values():
            active_params = (
                self.cfg.d_model * self.pkm_heads * self.pkm_k_dim
                + self.pkm_heads * self.pkm_n_keys * self.pkm_k_dim
                + self.pkm_heads * self.pkm_top_k * self.pkm_v_dim
                + self.pkm_v_dim * self.cfg.d_model
            )
            pkm_flops += 6.0 * active_params

        return 6.0 * dense_params + attn_flops + pkm_flops

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        _, t = input_ids.shape
        x = self.drop(self.tok_emb(input_ids))
        cos, sin = self.rope(t, x.dtype)

        entropies: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks):
            x = block(x, cos, sin, is_causal=True)
            key = str(idx)
            if key in self.pkm_modules:
                mem_out, ent = self.pkm_modules[key](self.pkm_norms[key](x))
                x = x + mem_out
                entropies.append(ent)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        metrics: dict[str, float | torch.Tensor] = {
            "pkm_active_pct": 100.0 * self.pkm_top_k / (self.pkm_n_keys**2),
        }
        if entropies:
            metrics["pkm_entropy"] = torch.stack(entropies).mean()

        return ModelOutput(logits=logits, loss=loss, metrics=metrics)
