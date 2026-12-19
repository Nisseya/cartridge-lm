"""Track 1: Recurrent-Depth / Looped Transformer (Adaptive Latent Compute).

A compact stack of `n_layer` shared Transformer blocks is iterated `num_loops` times
in latent space before projecting to vocabulary logits.

Stabilization mechanisms built in:
- Input injection: gated anchor back to token embeddings at each loop step to prevent drift.
- Iteration embeddings: lightweight step embedding telling shared weights which loop k they run.
- Inter-loop RMSNorm: bounds latent state norms across arbitrary recurrence depth.
- Optional deep supervision: auxiliary loss on intermediate loop states for anytime / early-exit.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsilab.config import ModelConfig
from rsilab.models.layers import RMSNorm, RotaryEmbedding, TransformerBlock, apply_rotary_emb
from rsilab.models.registry import BaseLM, ModelOutput, register_model


@register_model("looped_gpt")
class LoopedGPT(BaseLM):
    """Weight-tied Recurrent-Depth Transformer (Track 1 prototype)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.num_loops: int = int(cfg.extra.get("num_loops", 4))
        self.inject_input: bool = bool(cfg.extra.get("inject_input", True))
        self.use_loop_norm: bool = bool(cfg.extra.get("use_loop_norm", False))
        self.use_adaln: bool = bool(cfg.extra.get("use_adaln", True))
        self.loop_lora_rank: int = int(cfg.extra.get("loop_lora_rank", 0))
        self.deep_supervision: bool = bool(cfg.extra.get("deep_supervision", False))
        self.deep_sup_weight: float = float(cfg.extra.get("deep_sup_weight", 0.25))
        self.max_loops: int = max(self.num_loops, int(cfg.extra.get("max_loops", self.num_loops)))

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.rope = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )

        # Shared recurrent core blocks
        self.core_blocks = nn.ModuleList(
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

        # Lightweight per-iteration conditioning & stabilization
        self.step_emb = nn.Embedding(self.max_loops, cfg.d_model)
        self.loop_norm: nn.Module = RMSNorm(cfg.d_model) if self.use_loop_norm else nn.Identity()
        if self.use_adaln:
            # Per-loop FiLM / AdaLN modulation (scale + shift + residual gate) for each core block
            # Allows shared weights to specialize cleanly per loop iteration at <1% parameter cost.
            self.loop_mod = nn.Parameter(torch.zeros(self.max_loops, cfg.n_layer, 6, cfg.d_model))
        else:
            self.register_parameter("loop_mod", None)
        if self.loop_lora_rank > 0:
            # Tiny per-iteration low-rank attention Q/K/V/O adapters (breaks loop symmetry cleanly!)
            r = self.loop_lora_rank
            d = cfg.d_model
            kv_d = cfg.effective_kv_heads * cfg.head_dim
            self.lora_q_a = nn.Parameter(torch.randn(self.max_loops, cfg.n_layer, d, r) * 0.02)
            self.lora_q_b = nn.Parameter(torch.randn(self.max_loops, cfg.n_layer, r, d) * 0.02)
            self.lora_k_a = nn.Parameter(torch.randn(self.max_loops, cfg.n_layer, d, r) * 0.02)
            self.lora_k_b = nn.Parameter(torch.randn(self.max_loops, cfg.n_layer, r, kv_d) * 0.02)
            self.lora_v_a = nn.Parameter(torch.randn(self.max_loops, cfg.n_layer, d, r) * 0.02)
            self.lora_v_b = nn.Parameter(torch.randn(self.max_loops, cfg.n_layer, r, kv_d) * 0.02)
            self.lora_o_a = nn.Parameter(torch.randn(self.max_loops, cfg.n_layer, d, r) * 0.02)
            self.lora_o_b = nn.Parameter(torch.randn(self.max_loops, cfg.n_layer, r, d) * 0.02)
        else:
            self.register_parameter("lora_q_a", None)
        if self.inject_input:
            # Learned per-iteration scalar gate for anchoring to input embeddings
            self.input_gates = nn.Parameter(torch.full((self.max_loops,), 0.2))
        else:
            self.register_parameter("input_gates", None)

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Zero-init step embeddings so loop 0 starts identically to a clean standard Transformer
        nn.init.zeros_(self.step_emb.weight)
        effective_depth = max(1, cfg.n_layer * self.num_loops)
        resid_std = 0.02 / math.sqrt(2 * effective_depth)
        for block in self.core_blocks:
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

    def _run_attn(
        self,
        block: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loop_idx: int,
        block_idx: int,
    ) -> torch.Tensor:
        if self.loop_lora_rank <= 0 or self.lora_q_a is None:
            return block.attn(x, cos, sin, is_causal=True)

        attn = block.attn
        b, t, _ = x.shape
        q = attn.q_proj(x) + (x @ self.lora_q_a[loop_idx, block_idx].to(x.dtype)) @ self.lora_q_b[loop_idx, block_idx].to(x.dtype)
        k = attn.k_proj(x) + (x @ self.lora_k_a[loop_idx, block_idx].to(x.dtype)) @ self.lora_k_b[loop_idx, block_idx].to(x.dtype)
        v = attn.v_proj(x) + (x @ self.lora_v_a[loop_idx, block_idx].to(x.dtype)) @ self.lora_v_b[loop_idx, block_idx].to(x.dtype)

        q = attn.q_norm(q.view(b, t, attn.n_head, attn.head_dim).transpose(1, 2))
        k = attn.k_norm(k.view(b, t, attn.n_kv_head, attn.head_dim).transpose(1, 2))
        v = v.view(b, t, attn.n_kv_head, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_emb(q, k, cos, sin)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=attn.dropout if self.training else 0.0,
            is_causal=True,
            enable_gqa=attn.n_rep > 1,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, attn.n_head * attn.head_dim)
        out = attn.o_proj(y) + (y @ self.lora_o_a[loop_idx, block_idx].to(y.dtype)) @ self.lora_o_b[loop_idx, block_idx].to(y.dtype)
        return attn.resid_drop(out)

    def estimate_flops_per_token(self, seq_len: int | None = None) -> float:
        """Accurate training FLOPs per token accounting for `num_loops` shared passes."""
        t = seq_len or self.cfg.max_seq_len
        core_params = sum(p.numel() for p in self.core_blocks.parameters())
        # Forward + backward through core blocks repeated `num_loops` times + attention term
        effective_layers = self.cfg.n_layer * self.num_loops
        attn_flops = 12.0 * effective_layers * self.cfg.d_model * t
        return 6.0 * core_params * self.num_loops + attn_flops

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        num_loops: int | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        _, t = input_ids.shape
        loops = self.num_loops if num_loops is None else num_loops
        if loops > self.max_loops:
            raise ValueError(f"Requested loops={loops} exceeds max_loops={self.max_loops}.")

        x_in = self.drop(self.tok_emb(input_ids))
        cos, sin = self.rope(t, x_in.dtype)

        h = x_in
        aux_losses: list[torch.Tensor] = []

        for k in range(loops):
            if k > 0:
                if self.use_loop_norm:
                    h = self.loop_norm(h)
                if self.inject_input and self.input_gates is not None:
                    h = h + self.input_gates[k].to(h.dtype) * x_in
                h = h + self.step_emb.weight[k].to(h.dtype)

            for b_idx, block in enumerate(self.core_blocks):
                if self.use_adaln and self.loop_mod is not None:
                    mod = self.loop_mod[k, b_idx].to(h.dtype)
                    s1, b1, g1, s2, b2, g2 = mod.unbind(dim=0)
                    h_attn = block.norm1(h) * (1.0 + s1) + b1
                    attn_out = self._run_attn(block, h_attn, cos, sin, k, b_idx)
                    h = h + (1.0 + g1) * attn_out
                    h_ffn = block.norm2(h) * (1.0 + s2) + b2
                    h = h + (1.0 + g2) * block.ffn(h_ffn)
                else:
                    h_attn = block.norm1(h)
                    h = h + self._run_attn(block, h_attn, cos, sin, k, b_idx)
                    h = h + block.ffn(block.norm2(h))

            if self.deep_supervision and targets is not None and k < loops - 1:
                inter_logits = self.lm_head(self.final_norm(h))
                inter_loss = F.cross_entropy(
                    inter_logits.reshape(-1, inter_logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
                aux_losses.append(inter_loss)

        h_out = self.final_norm(h)
        logits = self.lm_head(h_out)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        aux_loss = None
        if aux_losses:
            aux_loss = self.deep_sup_weight * (sum(aux_losses) / len(aux_losses))

        state_norm = h.detach().float().norm(dim=-1).mean()

        return ModelOutput(
            logits=logits,
            loss=loss,
            aux_loss=aux_loss,
            metrics={
                "effective_depth": float(self.cfg.n_layer * loops),
                "state_norm": state_norm,
            },
        )
