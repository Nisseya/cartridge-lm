"""Sidecar Motor Cerebellum (`Organ 2`) for Frozen Off-the-Shelf Brains (`Qwen3.5-4B` PyTorch & `Qwen4-35B-NVFP4` Basalt).

Fixes the multi-subword Copy-Pointer alignment issue discovered in Stage-1 v1:
  - Uses the pretrained Causal RoPE `BrainV2.encode_hidden` from `tier_m_base.pt` (frozen in BF16, ~390 MB VRAM)
    so token-level Copy-Pointer keys `copy_k(ctx_proj(H_tok_ctx))` retain 100% sharp RoPE positional resolution
    (eliminating BPE subword stuttering on unseen multi-token entities like `CRISPR-Cas9` or `conformite_rgpd.md`).
  - Fuses frozen External Brain hidden states `H_ext [B, T_ext, d_ext]` (`Qwen3.5-4B`, `d_ext=2560`) into the
    routing trigger `h_trig` and `Z_intent` when available, and operates seamlessly in standalone semantic-plan
    mode (`h_ext=None`) alongside C++/CUDA engines (`Basalt v0.12.0` `Qwen4-35B-A3B-NVFP4.basalt`).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from rsilab.config import ModelConfig
from rsilab.models.brain_cerebellum import BrainCerebellumSystem, CerebellumCartridge
from rsilab.models.layers import RMSNorm


def _make_tier_m_backbone_cfg() -> ModelConfig:
    return ModelConfig(
        arch="brain_cerebellum_v2",
        vocab_size=49152,
        n_layer=12,
        n_head=14,
        n_kv_head=2,
        d_model=896,
        d_ff=2432,
        max_seq_len=1024,
        dropout=0.0,
        rope_theta=100000.0,
        tie_embeddings=True,
        qk_norm=True,
        extra={
            "trunk_layers": 12,
            "attn_every": 4,
            "cpu_blocks": 2,
            "num_loops": 3,
            "capacity_schedule": [1.0, 0.5, 0.25],
            "lora_rank": 12,
            "use_pkm": True,
            "pkm_tables": 1,
            "pkm_n_keys": 256,
            "pkm_k_dim": 128,
            "d_mem": 384,
            "pkm_heads": 4,
            "pkm_top_k": 16,
            "mtp_weight": 0.15,
            "budget_loss_weight": 0.05,
            "use_chunked_ce": True,
            "gradient_checkpointing": False,
            "d_cer": 512,
            "cer_layers": 5,
            "cer_heads": 8,
            "cer_kv_heads": 2,
            "cer_ff": 1408,
            "m_spec_slots": 96,
            "n_intent_slots": 16,
            "use_h_ctx_in_cer": True,
            "use_copy_pointer": True,
        },
    )


class ExternalBrainSidecar(nn.Module):
    """RoPE-aligned Universal Organ-2 Sidecar for frozen PyTorch LLMs (`Qwen3.5-4B`) and `Basalt` (`Qwen4-35B-NVFP4`)."""

    def __init__(self, d_ext: int = 2560) -> None:
        super().__init__()
        self.d_ext = d_ext
        cfg = _make_tier_m_backbone_cfg()
        self.core = BrainCerebellumSystem(cfg)
        self.core.cerebellum.use_induction_shift = True
        self.d_action_emb = cfg.d_model
        self.d_cer = int(cfg.extra["d_cer"])
        self.cer_layers = int(cfg.extra["cer_layers"])
        self.cer_heads = int(cfg.extra["cer_heads"])
        self.cer_kv_heads = int(cfg.extra["cer_kv_heads"])
        self.cer_ff = int(cfg.extra["cer_ff"])
        self.m_spec_slots = int(cfg.extra["m_spec_slots"])

        # Freeze the RoPE causal token-aligner (`core.brain`) in BF16 (~390 MB) + enable Dynamic NTK RoPE beyond 1024 (`4k-8k+`)!
        self.core.brain.rope.ntk_base_seq_len = 1024
        self.core.brain.to(torch.bfloat16)
        for p in self.core.brain.parameters():
            p.requires_grad_(False)

        # v2.4 Length-invariant Head+Tail Trigger Fusion (preserves opening command signal across 4k-8k attached payloads!)
        self.head_trig_proj = nn.Linear(self.d_action_emb, self.d_action_emb, bias=False)
        nn.init.zeros_(self.head_trig_proj.weight)
        self.register_buffer("no_tool_margin", torch.tensor(0.0, dtype=torch.float32))

        # Lightweight external hidden-state bridge (`d_ext=2560` -> `896` & `512`)
        self.ext_norm = RMSNorm(d_ext)
        self.ext_to_brain = nn.Sequential(
            nn.Linear(d_ext, self.d_action_emb, bias=False),
            nn.SiLU(),
            nn.Linear(self.d_action_emb, self.d_action_emb, bias=False),
            RMSNorm(self.d_action_emb),
        )
        self.ext_to_cer = nn.Sequential(
            RMSNorm(d_ext),
            nn.Linear(d_ext, self.d_cer, bias=False),
            RMSNorm(self.d_cer),
        )
        self.ext_gate = nn.Parameter(torch.tensor(0.25))

    @property
    def action_tok_emb(self) -> nn.Embedding:
        return self.core.brain.tok_emb

    @property
    def spec_encoder(self) -> nn.Module:
        return self.core.spec_encoder

    @property
    def bridge(self) -> nn.Module:
        return self.core.bridge

    @property
    def cerebellum(self) -> nn.Module:
        return self.core.cerebellum

    def warm_start_from_tier_m(self, ckpt_path: Path) -> None:
        if not ckpt_path.exists():
            return
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.core.load_state_dict(ck["state_dict"], strict=True)
        self.core.brain.to(torch.bfloat16)
        for p in self.core.brain.parameters():
            p.requires_grad_(False)

    def route_and_emit_intent(
        self,
        ctx_ids: torch.Tensor,
        ctx_valid_mask: torch.Tensor,
        spec_ids: torch.Tensor,      # [B, K, T_spec]
        spec_pad_mask: torch.Tensor, # [B, K, T_spec] (True = pad)
        h_ext: torch.Tensor | None = None,
        ext_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, k, ts = spec_ids.shape
        aff_flat, m_flat, x_sp_flat = self.core.spec_encoder.encode_tokens(
            spec_ids.reshape(b * k, ts),
            self.action_tok_emb,
            spec_pad_mask=spec_pad_mask.reshape(b * k, ts),
        )
        affs = aff_flat.view(b, k, self.d_action_emb)
        m_all = m_flat.view(b, k, self.m_spec_slots, self.d_cer)
        x_sp_all = x_sp_flat.view(b, k, ts, self.d_cer)

        # Frozen RoPE Causal token-level alignment (`100%` sharp multi-subword Copy-Pointer keys!)
        with torch.no_grad():
            self.core.brain.eval()
            h_tok_ctx, _, _ = self.core.brain.encode_hidden(ctx_ids, prefix_embeds=affs)

        ar = torch.arange(b, device=ctx_ids.device)
        trig_pos = (ctx_valid_mask.long().sum(dim=-1) - 1).clamp_min(0)
        h_trig = h_tok_ctx[ar, trig_pos]

        # Fuse undecayed opening command window (`0..64`) into `h_trig` so 4k-8k attached blocks never wash out routing!
        head_len = min(64, h_tok_ctx.size(1))
        head_w = ctx_valid_mask[:, :head_len].float().unsqueeze(-1)
        h_head = (h_tok_ctx[:, :head_len].float() * head_w).sum(dim=1) / head_w.sum(dim=1).clamp_min(1.0)
        h_trig = h_trig + self.head_trig_proj(h_head.to(h_trig.dtype))

        if h_ext is not None:
            h_ext_proj = self.ext_to_brain(self.ext_norm(h_ext.to(h_tok_ctx.dtype)))
            if ext_valid_mask is not None:
                last_e = (ext_valid_mask.long().sum(dim=-1) - 1).clamp_min(0)
                h_trig_e = h_ext_proj[ar, last_e]
            else:
                h_trig_e = h_ext_proj[:, -1, :]
            g = torch.tanh(self.ext_gate).to(h_trig.dtype)
            h_trig = h_trig + g * h_trig_e

        # Fixed-length `Z_intent` (`[B, 16, d_cer]`) across both `h_ext` and standalone modes!
        z_intent = self.core.bridge.emit_intent(h_trig, h_tok_ctx, ctx_pad_mask=(~ctx_valid_mask.bool()))
        if h_ext is not None:
            h_ext_cer = self.ext_to_cer(h_ext.to(h_tok_ctx.dtype))
            if ext_valid_mask is not None:
                w = ext_valid_mask.float().unsqueeze(-1)
                h_ext_mean = (h_ext_cer.float() * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp_min(1.0)
            else:
                h_ext_mean = h_ext_cer.float().mean(dim=1, keepdim=True)
            z_intent = z_intent + (torch.tanh(self.ext_gate).to(z_intent.dtype) * h_ext_mean.to(z_intent.dtype))

        ptr_logits = self.core.bridge.pointer_logits(h_trig.unsqueeze(1), affs).squeeze(1)
        margin_v = float(self.no_tool_margin.item())
        if margin_v != 0.0:
            ptr_logits = ptr_logits.clone()
            ptr_logits[:, 0] = ptr_logits[:, 0] + margin_v
        return {
            "ptr_logits": ptr_logits,
            "z_intent": z_intent,
            "h_tok_ctx": h_tok_ctx,
            "affs": affs,
            "m_all": m_all,
            "x_sp_all": x_sp_all,
        }

    def compile_spec_zeroshot(self, spec_ids: torch.Tensor, rank: int = 16) -> CerebellumCartridge:
        return self.core.compile_spec_zeroshot(spec_ids, rank=rank)

    def freeze_base_sidecar(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
