"""Track 5: Sub-Byte Native (BitNet b1.58 Ternary QAT) + Structural Mixed Precision + Micro-MoE.

Quantizes inner projection weights natively to ternary {-1, 0, +1} via Straight-Through
Estimator (STE) with absmean scaling and per-token INT8 activation quantization,
while keeping critical layers (embeddings, first/last blocks if configured) in BF16.
Optionally replaces dense FFN with fine-grained sparse ternary Micro-MoE.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsilab.config import ModelConfig
from rsilab.models.layers import RMSNorm, RotaryEmbedding, apply_rotary_emb
from rsilab.models.registry import BaseLM, ModelOutput, register_model


class BitLinear(nn.Linear):
    """BitNet b1.58 Ternary Linear layer ({-1, 0, +1} weights + INT8 absmax activations via STE)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        ternary: bool = True,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.ternary = ternary

    def quantize_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weight
        scale = w.detach().abs().mean().clamp_min(1e-5)
        w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0)
        w_ste = w + (w_q * scale - w).detach()
        return w_ste, w_q

    @staticmethod
    def quantize_activations(x: torch.Tensor) -> torch.Tensor:
        scale = 127.0 / x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
        x_q = torch.clamp(torch.round(x * scale), -128.0, 127.0) / scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.ternary:
            return F.linear(x, self.weight, self.bias)
        x_q = self.quantize_activations(x)
        w_q, _ = self.quantize_weights()
        return F.linear(x_q, w_q, self.bias)


class BitCausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_kv_head: int,
        ternary: bool = True,
        dropout: float = 0.0,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = d_model // n_head
        self.n_rep = n_head // n_kv_head
        self.dropout = dropout

        self.q_proj = BitLinear(d_model, n_head * self.head_dim, ternary=ternary)
        self.k_proj = BitLinear(d_model, n_kv_head * self.head_dim, ternary=ternary)
        self.v_proj = BitLinear(d_model, n_kv_head * self.head_dim, ternary=ternary)
        self.o_proj = BitLinear(n_head * self.head_dim, d_model, ternary=ternary)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2))
        v = self.v_proj(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_emb(q, k, cos, sin)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
            enable_gqa=self.n_rep > 1,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, self.n_head * self.head_dim)
        return self.resid_drop(self.o_proj(y))


class BitSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, ternary: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = BitLinear(d_model, 2 * d_ff, ternary=ternary)
        self.w_down = BitLinear(d_ff, d_model, ternary=ternary)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.w_down(F.silu(gate) * up))


class TernaryMicroMoE(nn.Module):
    """Fine-grained sparse ternary Micro-MoE (many small experts, top-k active per token)."""

    def __init__(
        self,
        d_model: int,
        expert_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        ternary: bool = True,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        # Router stays in full BF16 precision (structural mixed precision)
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [BitSwiGLU(d_model, expert_dim, ternary=ternary) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        x_flat = x.reshape(-1, d)  # (N, D)
        logits = self.router(x_flat)  # (N, E)
        probs = F.softmax(logits.float(), dim=-1)

        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (N, K)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)

        # Standard Switch-Transformer load-balancing loss
        one_hot = F.one_hot(top_idx, num_classes=self.num_experts).float().sum(dim=1) / self.top_k
        f_i = one_hot.mean(dim=0)
        p_i = probs.mean(dim=0)
        aux_loss = self.num_experts * (f_i * p_i).sum()

        out = torch.zeros_like(x_flat)
        for e_idx, expert in enumerate(self.experts):
            # Find tokens routed to expert e_idx
            mask = top_idx == e_idx  # (N, K)
            token_indices, slot_indices = torch.where(mask)
            if token_indices.numel() == 0:
                continue
            e_out = expert(x_flat[token_indices])
            w = top_w[token_indices, slot_indices].unsqueeze(-1)
            out.index_add_(0, token_indices, e_out * w)

        return out.view(b, t, d), aux_loss


class BitTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_kv_head: int,
        d_ff: int,
        ternary: bool = True,
        num_experts: int = 0,
        top_k_experts: int = 2,
        dropout: float = 0.0,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.use_moe = num_experts > 1
        self.norm1 = RMSNorm(d_model)
        self.attn = BitCausalSelfAttention(
            d_model=d_model,
            n_head=n_head,
            n_kv_head=n_kv_head,
            ternary=ternary,
            dropout=dropout,
            qk_norm=qk_norm,
        )
        self.norm2 = RMSNorm(d_model)
        if self.use_moe:
            expert_dim = max(64, ((d_ff // top_k_experts + 31) // 32) * 32)
            self.ffn: nn.Module = TernaryMicroMoE(
                d_model=d_model,
                expert_dim=expert_dim,
                num_experts=num_experts,
                top_k=top_k_experts,
                ternary=ternary,
            )
        else:
            self.ffn = BitSwiGLU(d_model=d_model, d_ff=d_ff, ternary=ternary, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = x + self.attn(self.norm1(x), cos, sin)
        if self.use_moe:
            ffn_out, aux = self.ffn(self.norm2(x))
            return x + ffn_out, aux
        return x + self.ffn(self.norm2(x)), None


@register_model("bitnet_gpt")
class BitNetGPT(BaseLM):
    """BitNet b1.58 Ternary QAT + Structural Mixed Precision + Optional Micro-MoE (Track 5)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.keep_ends_bf16: bool = bool(cfg.extra.get("keep_ends_bf16", True))
        self.num_experts: int = int(cfg.extra.get("num_experts", 0))
        self.top_k_experts: int = int(cfg.extra.get("top_k_experts", 2))
        self.moe_aux_weight: float = float(cfg.extra.get("moe_aux_weight", 0.01))

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.rope = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )

        self.blocks = nn.ModuleList()
        for idx in range(cfg.n_layer):
            is_end = self.keep_ends_bf16 and (idx == 0 or idx == cfg.n_layer - 1)
            self.blocks.append(
                BitTransformerBlock(
                    d_model=cfg.d_model,
                    n_head=cfg.n_head,
                    n_kv_head=cfg.effective_kv_heads,
                    d_ff=cfg.effective_d_ff,
                    ternary=not is_end,
                    num_experts=self.num_experts,
                    top_k_experts=self.top_k_experts,
                    dropout=cfg.dropout,
                    qk_norm=cfg.qk_norm,
                )
            )

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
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

    def quantization_stats(self) -> dict[str, float]:
        """Compute ternary weight share, natural zero sparsity, and theoretical compressed size."""
        ternary_params = 0
        bf16_params = 0
        zeros = 0
        for module in self.modules():
            if isinstance(module, BitLinear):
                n = module.weight.numel()
                if module.ternary:
                    ternary_params += n
                    with torch.no_grad():
                        _, w_q = module.quantize_weights()
                        zeros += int((w_q == 0).sum().item())
                else:
                    bf16_params += n
        total = self.count_parameters()["total"]
        other_bf16 = max(0, total - ternary_params)
        # Theoretical size: ternary = 1.58 bits/weight, rest = 16 bits/weight (BF16)
        total_bits = ternary_params * 1.58496 + other_bf16 * 16.0
        bf16_bits = total * 16.0
        return {
            "ternary_pct": 100.0 * ternary_params / max(1, total),
            "ternary_zero_pct": 100.0 * zeros / max(1, ternary_params),
            "effective_bits": total_bits / max(1, total),
            "size_mb_compressed": total_bits / 8.0 / (1024**2),
            "size_mb_bf16": bf16_bits / 8.0 / (1024**2),
        }

    def estimate_flops_per_token(self, seq_len: int | None = None) -> float:
        t = seq_len or self.cfg.max_seq_len
        if self.num_experts > 1:
            # Active parameters per token with sparse top-k experts
            total_non_emb = self.count_parameters()["non_embedding"]
            expert_params = sum(
                p.numel()
                for m in self.modules()
                if isinstance(m, TernaryMicroMoE)
                for p in m.experts.parameters()
            )
            active_non_emb = (
                total_non_emb - expert_params + expert_params * (self.top_k_experts / self.num_experts)
            )
        else:
            active_non_emb = self.count_parameters()["non_embedding"]
        attn_flops = 12.0 * self.cfg.n_layer * self.cfg.d_model * t
        return 6.0 * active_non_emb + attn_flops

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        _, t = input_ids.shape
        x = self.drop(self.tok_emb(input_ids))
        cos, sin = self.rope(t, x.dtype)

        aux_list: list[torch.Tensor] = []
        for block in self.blocks:
            x, aux = block(x, cos, sin)
            if aux is not None:
                aux_list.append(aux)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        aux_loss = None
        if aux_list:
            aux_loss = self.moe_aux_weight * (sum(aux_list) / len(aux_list))

        return ModelOutput(logits=logits, loss=loss, aux_loss=aux_loss)
