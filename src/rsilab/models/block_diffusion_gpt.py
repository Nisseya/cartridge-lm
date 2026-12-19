"""Track 6: Block Diffusion (BD3-LM — Hybrid Autoregressive + Discrete Absorbing Diffusion).

Generates text block-by-block causally (block_size = 8 or 16), while denoising all tokens
INSIDE each block in parallel via iterative discrete unmasking.

Training uses the exact BD3-LM concatenated [x_noisy || x_clean] forward pass with a
structured block-causal attention mask:
- Clean blocks attend block-causally to all blocks <= current block.
- Noisy block b attends bidirectionally within noisy block b AND causally to all
  strictly earlier clean blocks (< b).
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


@register_model("block_diffusion_gpt")
class BlockDiffusionGPT(BaseLM):
    """Hybrid Autoregressive-across-blocks + Discrete-Diffusion-within-blocks LM (Track 6)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.block_size: int = int(cfg.extra.get("block_size", 16))
        self.min_mask_rate: float = float(cfg.extra.get("min_mask_rate", 0.1))
        self.max_mask_rate: float = float(cfg.extra.get("max_mask_rate", 1.0))
        # Reserve an extra token ID for [MASK] cleanly outside the normal vocab
        self.mask_token_id: int = cfg.vocab_size

        self.tok_emb = nn.Embedding(cfg.vocab_size + 1, cfg.d_model)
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
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

        self._mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _get_bd3_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Build the (1, 1, 2T, 2T) BD3-LM boolean attention mask for [x_noisy || x_clean]."""
        key = (seq_len, device)
        if key in self._mask_cache:
            return self._mask_cache[key]

        blk = torch.arange(seq_len, device=device) // self.block_size  # (T,)
        q_blk = blk.unsqueeze(1)  # (T, 1)
        k_blk = blk.unsqueeze(0)  # (1, T)

        # Top-left (noisy -> noisy): bidirectional ONLY inside the same block
        n_to_n = q_blk == k_blk
        # Top-right (noisy -> clean): strictly earlier clean blocks
        n_to_c = k_blk < q_blk
        # Bottom-left (clean -> noisy): forbidden
        c_to_n = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=device)
        # Bottom-right (clean -> clean): block-causal (blocks <= current block)
        c_to_c = k_blk <= q_blk

        top = torch.cat([n_to_n, n_to_c], dim=1)
        bot = torch.cat([c_to_n, c_to_c], dim=1)
        full = torch.cat([top, bot], dim=0).unsqueeze(0).unsqueeze(0)  # (1, 1, 2T, 2T)
        self._mask_cache[key] = full
        return full

    def estimate_flops_per_token(self, seq_len: int | None = None) -> float:
        """BD3-LM processes [x_noisy || x_clean] (2x token activations) during training."""
        t = seq_len or self.cfg.max_seq_len
        n_non_emb = self.count_parameters()["non_embedding"]
        # 2x backbone pass for noisy + clean streams, with sparse block attention
        attn_flops = 12.0 * self.cfg.n_layer * self.cfg.d_model * (2 * t)
        return 2.0 * 6.0 * n_non_emb + attn_flops

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        mask_rate: float | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        b, t = input_ids.shape
        device = input_ids.device

        # Sample per-block masking probabilities p_b in [min_mask_rate, max_mask_rate]
        n_blocks = (t + self.block_size - 1) // self.block_size
        if mask_rate is not None:
            p_blk = torch.full((b, n_blocks), mask_rate, device=device)
        else:
            p_blk = torch.empty((b, n_blocks), device=device).uniform_(
                self.min_mask_rate, self.max_mask_rate
            )

        # Expand block mask rate to token positions
        blk_idx = torch.arange(t, device=device) // self.block_size
        p_tok = p_blk[:, blk_idx]  # (B, T)
        mask = torch.rand((b, t), device=device) < p_tok
        # Guarantee at least 1 masked token per sequence so loss is always well-defined
        if not mask.any():
            mask[:, -1] = True

        x_noisy = input_ids.masked_fill(mask, self.mask_token_id)

        # Concatenate [x_noisy || x_clean] with matching positional RoPE (pos 0..T-1 repeated)
        x_cat = torch.cat([x_noisy, input_ids], dim=1)  # (B, 2T)
        h = self.drop(self.tok_emb(x_cat))
        cos_t, sin_t = self.rope(t, h.dtype)
        cos = torch.cat([cos_t, cos_t], dim=2)
        sin = torch.cat([sin_t, sin_t], dim=2)
        attn_mask = self._get_bd3_mask(t, device)

        for block in self.blocks:
            h = block(h, cos, sin, attn_mask=attn_mask, is_causal=False)

        # Take predictions for the noisy half [:, :T]
        noisy_logits = self.lm_head(self.final_norm(h[:, :t]))

        loss = None
        metrics: dict[str, float | torch.Tensor] = {
            "mask_frac": mask.float().mean(),
        }
        if targets is not None:
            # Predict the ORIGINAL clean token `input_ids` at every masked position
            # (Note: standard trainer passes shifted `targets`; for diffusion we reconstruct `input_ids`)
            diff_targets = input_ids.masked_fill(~mask, -100)
            loss = F.cross_entropy(
                noisy_logits.reshape(-1, noisy_logits.size(-1)),
                diff_targets.reshape(-1),
                ignore_index=-100,
            )
            with torch.no_grad():
                preds = noisy_logits.argmax(dim=-1)
                masked_acc = (preds[mask] == input_ids[mask]).float().mean()
                metrics["masked_acc"] = masked_acc

        return ModelOutput(logits=noisy_logits, loss=loss, metrics=metrics)

    @torch.no_grad()
    def evaluate_denoising_schedule(
        self,
        clean_tokens: torch.Tensor,
        denoise_steps: int = 4,
    ) -> dict[str, float]:
        """Evaluate iterative parallel block denoising (test-time compute lever).

        Masks the final block completely and iteratively unmasks the highest-confidence
        tokens over `denoise_steps` steps, measuring reconstruction accuracy and final NLL.
        """
        self.eval()
        b, t = clean_tokens.shape
        device = clean_tokens.device
        blk_len = min(self.block_size, t)
        prefix = clean_tokens[:, :-blk_len]
        target_blk = clean_tokens[:, -blk_len:]

        cur_blk = torch.full((b, blk_len), self.mask_token_id, device=device, dtype=torch.long)
        is_masked = torch.ones((b, blk_len), device=device, dtype=torch.bool)

        total_nll = 0.0
        total_unmasked = 0

        for step in range(denoise_steps):
            seq = torch.cat([prefix, cur_blk], dim=1)
            h = self.tok_emb(seq)
            cos, sin = self.rope(seq.shape[1], h.dtype)
            # Clean prefix attends causally; current block attends bidirectionally + to prefix
            q_pos = torch.arange(seq.shape[1], device=device)
            p_len = prefix.shape[1]
            q_in_blk = q_pos >= p_len
            k_in_blk = q_pos >= p_len
            causal = q_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            bidir_blk = q_in_blk.unsqueeze(1) & k_in_blk.unsqueeze(0)
            mask = (causal | bidir_blk).unsqueeze(0).unsqueeze(0)

            for block in self.blocks:
                h = block(h, cos, sin, attn_mask=mask, is_causal=False)
            logits = self.lm_head(self.final_norm(h[:, -blk_len:]))  # (B, blk_len, V)
            probs = F.softmax(logits.float(), dim=-1)
            conf, pred = probs.max(dim=-1)  # (B, blk_len)

            # Decide how many tokens to commit on this denoising step
            remaining = is_masked.sum(dim=1)  # (B,)
            steps_left = denoise_steps - step
            k_commit = max(1, (blk_len + denoise_steps - 1) // denoise_steps)
            if steps_left == 1:
                commit_mask = is_masked.clone()
            else:
                # Pick highest-confidence currently masked tokens
                score = conf.masked_fill(~is_masked, -1.0)
                k_take = min(k_commit, int(remaining.max().item()))
                _, top_pos = torch.topk(score, k=k_take, dim=-1)
                commit_mask = torch.zeros_like(is_masked)
                commit_mask.scatter_(1, top_pos, True)
                commit_mask &= is_masked

            if commit_mask.any():
                nll = F.cross_entropy(logits[commit_mask], target_blk[commit_mask], reduction="sum")
                total_nll += float(nll.item())
                total_unmasked += int(commit_mask.sum().item())
                cur_blk = torch.where(commit_mask, pred, cur_blk)
                is_masked = is_masked & (~commit_mask)

        exact_acc = float((cur_blk == target_blk).float().mean().item())
        mean_nll = total_nll / max(1, total_unmasked)
        return {
            "denoise_steps": float(denoise_steps),
            "block_acc": exact_acc,
            "block_nll": mean_nll,
            "block_ppl": math.exp(min(mean_nll, 20.0)),
        }
