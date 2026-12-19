"""Track 3: Dynamic Entropy Patching (Byte Latent Transformer / BLT-style).

Escapes fixed BPE tokenization by operating directly on raw bytes (vocab=256):
1. A lightweight local causal byte encoder predicts per-byte entropy H_t.
2. Predictable low-entropy spans (H_t < threshold) are dynamically merged into
   single latent patches; high-entropy surprises allocate dedicated patches.
3. The heavy Transformer backbone runs ONLY on the compressed patch sequence (P << L),
   slashing quadratic attention cost, then a lightweight local byte decoder predicts
   every next byte conditioned on its causal patch context.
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


@register_model("entropy_patch_gpt")
class EntropyPatchGPT(BaseLM):
    """Byte-level Dynamic Entropy Patching Transformer (Track 3)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.entropy_threshold: float = float(cfg.extra.get("entropy_threshold", 1.8))
        self.max_patch_len: int = int(cfg.extra.get("max_patch_len", 8))
        self.local_dim: int = int(cfg.extra.get("local_dim", max(128, cfg.d_model // 2)))
        self.local_layers: int = int(cfg.extra.get("local_layers", 1))
        self.entropy_loss_weight: float = float(cfg.extra.get("entropy_loss_weight", 0.25))

        # Stage 1: Lightweight local byte encoder + causal entropy head
        self.byte_emb = nn.Embedding(cfg.vocab_size, self.local_dim)
        self.local_rope = RotaryEmbedding(
            head_dim=self.local_dim // max(2, cfg.n_head // 2),
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        local_heads = max(2, cfg.n_head // 2)
        local_ff = ((int(8 * self.local_dim / 3) + 63) // 64) * 64
        self.local_encoder = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=self.local_dim,
                    n_head=local_heads,
                    n_kv_head=local_heads,
                    d_ff=local_ff,
                    dropout=cfg.dropout,
                )
                for _ in range(self.local_layers)
            ]
        )
        self.enc_norm = RMSNorm(self.local_dim)
        self.entropy_lm_head = nn.Linear(self.local_dim, cfg.vocab_size, bias=False)

        # Projection between local byte space and latent patch backbone
        self.to_patch = nn.Linear(self.local_dim, cfg.d_model, bias=False)
        self.from_patch = nn.Linear(cfg.d_model, self.local_dim, bias=False)

        # Stage 2: Heavy Latent Backbone operating ONLY on compressed patches
        self.patch_rope = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.backbone = nn.ModuleList(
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
        self.backbone_norm = RMSNorm(cfg.d_model)

        # Stage 3: Lightweight local byte decoder
        self.local_decoder = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=self.local_dim,
                    n_head=local_heads,
                    n_kv_head=local_heads,
                    d_ff=local_ff,
                    dropout=cfg.dropout,
                )
                for _ in range(self.local_layers)
            ]
        )
        self.dec_norm = RMSNorm(self.local_dim)
        self.byte_head = nn.Linear(self.local_dim, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * max(1, cfg.n_layer))
        for block in self.backbone:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

        if cfg.tie_embeddings:
            self.byte_head.weight = self.byte_emb.weight

        # Track running empirical compression ratio for FLOPs reporting
        self._last_compression_ratio: float = 2.5

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def _compute_patch_ids(self, entropy: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Assign each byte position t to a causal patch id in [0 .. P-1].

        Starts a new patch whenever previous-position entropy exceeds `entropy_threshold`
        or when a patch reaches `max_patch_len`. Strictly causal!
        """
        b, t = entropy.shape
        device = entropy.device
        # Boundary at t=0 always; at t>0 if entropy[t-1] > threshold
        high_ent = entropy[:, :-1] > self.entropy_threshold  # (B, T-1)
        boundaries = torch.zeros((b, t), dtype=torch.bool, device=device)
        boundaries[:, 0] = True
        boundaries[:, 1:] = high_ent

        # Enforce max_patch_len cap via simple stride fallback on long uniform spans
        if self.max_patch_len > 1:
            pos = torch.arange(t, device=device)
            cap_mask = (pos % self.max_patch_len) == 0
            # Only force cap when no boundary occurred within the last max_patch_len tokens
            boundaries = boundaries | cap_mask.unsqueeze(0)

        patch_ids = boundaries.long().cumsum(dim=1) - 1  # (B, T), values in [0 .. P_b - 1]
        max_patches = int(patch_ids.max().item()) + 1
        return patch_ids, max_patches

    def estimate_flops_per_token(self, seq_len: int | None = None) -> float:
        """FLOPs per byte accounting for dynamic patch compression on the heavy backbone."""
        t = seq_len or self.cfg.max_seq_len
        comp = max(1.0, self._last_compression_ratio)
        p_len = t / comp

        local_params = (
            sum(p.numel() for p in self.local_encoder.parameters())
            + sum(p.numel() for p in self.local_decoder.parameters())
        )
        backbone_params = sum(p.numel() for p in self.backbone.parameters())

        local_flops = 6.0 * local_params + 12.0 * (2 * self.local_layers) * self.local_dim * t
        # Heavy backbone runs only once per `comp` bytes on sequence length `t / comp`!
        backbone_flops = (6.0 * backbone_params + 12.0 * self.cfg.n_layer * self.cfg.d_model * p_len) / comp
        return local_flops + backbone_flops

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        b, t = input_ids.shape
        h_local = self.byte_emb(input_ids)
        l_cos, l_sin = self.local_rope(t, h_local.dtype)

        for block in self.local_encoder:
            h_local = block(h_local, l_cos, l_sin, is_causal=True)
        h_enc = self.enc_norm(h_local)

        # Micro-LM next-byte entropy estimation
        ent_logits = self.entropy_lm_head(h_enc)
        with torch.no_grad():
            probs = F.softmax(ent_logits.float(), dim=-1).clamp_min(1e-8)
            entropy = -(probs * probs.log()).sum(dim=-1)  # (B, T) in nats
            patch_ids, p_max = self._compute_patch_ids(entropy)
            mean_patches = (patch_ids.max(dim=1).values + 1).float().mean()
            comp_ratio = t / mean_patches.clamp_min(1.0)
            self._last_compression_ratio = float(comp_ratio.item())

        # Pool bytes into latent patches by mean-pooling per patch_id
        patch_proj = self.to_patch(h_enc)  # (B, T, D)
        patch_sum = torch.zeros((b, p_max, self.cfg.d_model), device=h_enc.device, dtype=patch_proj.dtype)
        patch_cnt = torch.zeros((b, p_max, 1), device=h_enc.device, dtype=patch_proj.dtype)
        idx_exp = patch_ids.unsqueeze(-1).expand(-1, -1, self.cfg.d_model)
        patch_sum.scatter_add_(1, idx_exp, patch_proj)
        patch_cnt.scatter_add_(1, patch_ids.unsqueeze(-1), torch.ones((b, t, 1), device=h_enc.device, dtype=patch_proj.dtype))
        patches = patch_sum / patch_cnt.clamp_min(1.0)

        # Heavy latent backbone runs ONLY on P << T patches!
        p_cos, p_sin = self.patch_rope(p_max, patches.dtype)
        for block in self.backbone:
            patches = block(patches, p_cos, p_sin, is_causal=True)
        patches = self.backbone_norm(patches)

        # Strictly causal patch-to-byte broadcast: byte t inside patch p only sees
        # COMPLETED previous patches (patch p-1), NEVER future bytes inside patch p!
        prev_patch_ids = (patch_ids - 1).clamp_min(0)
        has_prev = (patch_ids > 0).unsqueeze(-1).to(patches.dtype)
        gathered_patch = torch.gather(
            patches,
            dim=1,
            index=prev_patch_ids.unsqueeze(-1).expand(-1, -1, self.cfg.d_model),
        )
        patch_ctx = self.from_patch(gathered_patch) * has_prev

        # Stage 3: Lightweight causal byte decoder fuses local bytes + latent patch context
        h_dec = h_enc + patch_ctx
        for block in self.local_decoder:
            h_dec = block(h_dec, l_cos, l_sin, is_causal=True)
        logits = self.byte_head(self.dec_norm(h_dec))

        loss = None
        aux_loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            ent_loss = F.cross_entropy(
                ent_logits.reshape(-1, ent_logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            aux_loss = self.entropy_loss_weight * ent_loss

        metrics: dict[str, float | torch.Tensor] = {
            "compression_ratio": comp_ratio,
            "mean_entropy": entropy.mean(),
        }
        if loss is not None:
            metrics["bpb"] = loss.detach() / math.log(2.0)

        return ModelOutput(logits=logits, loss=loss, aux_loss=aux_loss, metrics=metrics)
