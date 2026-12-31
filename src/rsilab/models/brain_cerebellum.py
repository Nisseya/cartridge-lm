"""Cartridge-LM v2 (`Brain–Cerebellum`): Clean Separation of World/Reasoning Brain & Motor Cerebellum.

Fixes all 4 empirical flaws found in `micro_qwen4_ram_cpu` v1:
  1. Interleaved 3:1 Hybrid Trunk (Exact-WY Householder DeltaNet + GQA Attention every 4th layer)
     instead of 15 blind consecutive DeltaNet layers -> preserves exact entity/number recall.
  2. Tandem 2-block Causal Cross-MoD Reasoning CPU with strictly causal per-token STE gating +
     budget loss -> exact 0.000000 train-vs-decode `T=1` parity (zero future leakage!).
  3. Dedicated Cold `NullSinkWorldPKM` with learned Null-Sink key + negative gate bias ->
     permanently belongs to the Brain and silences itself cleanly out-of-domain (never overwritten by tools!).
  4. Organ 2 — `UniversalCerebellum` + Pluggable Per-MCP Cartridges `phi_p` (`0.95 - 3.79 MB`)
     + `SpecEncoder` E_w + Pointer-Generator Copy Head reading `[M_p ; H_ctx ; Z_intent]`.
     Zero tool weights ever exist inside the Brain -> exact `0.000000` Brain perturbation!
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from rsilab.config import ModelConfig
from rsilab.kernels import chunked_linear_cross_entropy
from rsilab.models.layers import RMSNorm, RotaryEmbedding, SwiGLU, apply_rotary_emb
from rsilab.models.micro_qwen4 import FastDeltaNetMixer, IndexedGQAAttention, Qwen4HybridBlock, _LoRALinearDelta
from rsilab.models.registry import BaseLM, ModelOutput, register_model


# ---------------------------------------------------------------------------
# 1. Cold World-PKM with Learned Null-Sink Key (Brain-Only Permanent Memory)
# ---------------------------------------------------------------------------
class NullSinkWorldPKM(nn.Module):
    """Factorized O(sqrt(K)) Product-Key World Memory with a learned Null-Sink slot.

    Unlike standard softmax PKM (whose weights sum to 1 even when no key matches, keeping
    the gate open ~61% everywhere), appending a learned `null_sink_logit` with zero value
    lets every head smoothly drop active memory mass toward 0 when no cold fact is needed.
    """

    def __init__(
        self,
        d_model: int,
        num_tables: int = 1,
        n_keys: int = 128,
        k_dim: int = 64,
        d_mem: int = 256,
        n_heads: int = 4,
        top_k: int = 16,
        gate_bias_init: float = -1.2,
        scale_keys: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_tables = num_tables
        self.n_keys = n_keys
        self.num_slots = n_keys * n_keys
        self.k_dim = k_dim
        self.half_k = k_dim // 2
        self.d_mem = d_mem
        self.n_heads = n_heads
        self.top_k = min(top_k, self.num_slots)
        self.scale_keys = scale_keys

        self.q_proj = nn.Linear(d_model, num_tables * n_heads * k_dim, bias=False)
        self.q_norm = RMSNorm(k_dim)
        self.sub_keys = nn.Parameter(
            torch.randn(num_tables, n_heads, 2, n_keys, self.half_k) / math.sqrt(self.half_k)
        )
        sink_init = 3.2 if scale_keys else 0.5
        self.null_sink_logit = nn.Parameter(torch.full((num_tables, n_heads, 1), sink_init))
        self.tables = nn.ModuleList([nn.Embedding(self.num_slots, d_mem) for _ in range(num_tables)])
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)

        self.k_proj = nn.Linear(d_mem, d_model, bias=False)
        self.v_proj = nn.Linear(d_mem, d_model, bias=False)
        self.h_norm = RMSNorm(d_model)
        self.k_norm = RMSNorm(d_model)
        self.gate_bias = nn.Parameter(torch.tensor(gate_bias_init))
        nn.init.normal_(self.v_proj.weight, mean=0.0, std=0.01)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = h.shape
        bt = b * t
        q_all = self.q_norm(
            self.q_proj(h).view(bt, self.num_tables, self.n_heads, self.k_dim)
        )
        cand = min(self.top_k, self.n_keys)
        emb_acc = h.new_zeros((bt, self.d_mem))
        active_mass_sum = h.new_zeros((), dtype=torch.float32)

        for ti in range(self.num_tables):
            q = q_all[:, ti]  # (BT, H, k_dim)
            q1, q2 = q.chunk(2, dim=-1)
            sk = self.sub_keys[ti].to(q.dtype)
            if self.scale_keys:
                sk = F.normalize(sk, p=2, dim=-1)
                inv_scale = 1.0 / math.sqrt(self.half_k)
                s1 = torch.einsum("bhd,hkd->bhk", q1, sk[:, 0]) * inv_scale
                s2 = torch.einsum("bhd,hkd->bhk", q2, sk[:, 1]) * inv_scale
            else:
                s1 = torch.einsum("bhd,hkd->bhk", q1, sk[:, 0])
                s2 = torch.einsum("bhd,hkd->bhk", q2, sk[:, 1])

            top_s1, idx1 = torch.topk(s1, k=cand, dim=-1)
            top_s2, idx2 = torch.topk(s2, k=cand, dim=-1)
            comb_s = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).reshape(bt, self.n_heads, -1)
            comb_i = (idx1.unsqueeze(-1) * self.n_keys + idx2.unsqueeze(-2)).reshape(bt, self.n_heads, -1)

            best_s, best_p = torch.topk(comb_s, k=self.top_k, dim=-1)
            best_i = torch.gather(comb_i, dim=-1, index=best_p)

            # Append learned Null-Sink logit (value = 0 vector!)
            sink = self.null_sink_logit[ti].unsqueeze(0).expand(bt, -1, -1).float()
            logits_ext = torch.cat([best_s.float(), sink], dim=-1)
            w_ext = F.softmax(logits_ext, dim=-1)
            w_real = w_ext[..., :-1].to(h.dtype)
            active_mass_sum = active_mass_sum + w_real.sum(dim=-1).float().mean()

            vals = self.tables[ti](best_i)  # (BT, H, top_k, d_mem)
            emb_acc = emb_acc + torch.einsum("bhk,bhkd->bhd", w_real, vals).mean(dim=1)

        emb = (emb_acc / float(self.num_tables)).view(b, t, self.d_mem)
        k = self.k_norm(self.k_proj(emb))
        q_ctx = self.h_norm(h)
        gate = torch.sigmoid(
            (q_ctx * k).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model) + self.gate_bias.to(h.dtype)
        )
        out = gate * self.v_proj(emb)
        return out, gate.detach().mean(), (active_mass_sum / float(self.num_tables)).detach()


# ---------------------------------------------------------------------------
# 2. Strictly Causal Tandem Cross-MoD Reasoning CPU (0.0000 Train/Decode Gap)
# ---------------------------------------------------------------------------
class CausalCrossMoDBlock(nn.Module):
    """Single GQA+SwiGLU block inside the recurrent Tandem CPU with per-loop AdaLN & LoRA relay."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_kv_head: int,
        d_ff: int,
        dropout: float = 0.0,
        qk_norm: bool = True,
        num_loops: int = 3,
        lora_rank: int = 16,
    ) -> None:
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = d_model // n_head
        self.n_rep = n_head // n_kv_head
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_head * self.head_dim, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, dropout=dropout)

        self.lora_q = nn.ModuleList([_LoRALinearDelta(d_model, d_model, lora_rank) for _ in range(num_loops)])
        self.lora_o = nn.ModuleList([_LoRALinearDelta(d_model, d_model, lora_rank) for _ in range(num_loops)])
        self.lora_ff = nn.ModuleList([_LoRALinearDelta(d_model, d_model, lora_rank) for _ in range(num_loops)])

    def forward(
        self,
        h_q: torch.Tensor,
        h_kv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        adaln: torch.Tensor,
        loop_idx: int,
    ) -> torch.Tensor:
        b, t, c = h_q.shape
        s1, b1, g1, s2, b2, g2 = adaln.unbind(dim=0)
        q_in = self.norm1(h_q) * (1.0 + s1) + b1
        kv_in = self.norm_kv(h_kv)

        li = min(loop_idx, len(self.lora_q) - 1)
        q_lin = self.q_proj(q_in) + self.lora_q[li](q_in)
        q = self.q_norm(q_lin.view(b, t, self.n_head, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(kv_in).view(b, t, self.n_kv_head, self.head_dim)).transpose(1, 2)
        v = self.v_proj(kv_in).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_emb(q, k, cos, sin)

        # Strict causal FlashAttention (no dense boolean mask!)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
            enable_gqa=self.n_rep > 1,
        )
        out_flat = out.transpose(1, 2).contiguous().view(b, t, c)
        out_proj = self.resid_drop(self.o_proj(out_flat) + self.lora_o[li](out_flat))
        h = h_q + (1.0 + g1) * out_proj

        ff_in = self.norm2(h) * (1.0 + s2) + b2
        ff_out = self.ffn(ff_in) + self.lora_ff[li](ff_in)
        return h + (1.0 + g2) * ff_out


class CausalCrossMoDTandem(nn.Module):
    """2-block Tandem Reasoning CPU with strictly causal per-token STE routing.

    Crucial mathematical property:
      At loop `k >= 1`, token `t` computes its scalar gate `p_t = sigmoid(w_k^T norm(h_t) + b_k)`
      strictly from `h_t` alone (zero dependence on future tokens `t' > t`!).
      Its forward activation uses `m_t = (p_t > 0.5)` with STE gradient `g_t = m_t + (p_t - p_t.detach())`,
      and `h_kv` is fixed to the loop-input state `h_in`. Consequently:
        1) Parallel `T=2048` forward and token-by-token `T=1` causal rollout are mathematically IDENTICAL!
        2) At `T=1` inference, if `p_t <= 0.5`, both CPU blocks are physically skipped (real FLOP savings!).
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_kv_head: int,
        d_ff: int,
        num_blocks: int = 2,
        num_loops: int = 3,
        capacity_schedule: list[float] | None = None,
        lora_rank: int = 16,
        dropout: float = 0.0,
        qk_norm: bool = True,
        world_pkm: NullSinkWorldPKM | None = None,
        grad_ckpt: bool = False,
        pkm_every_loop: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_blocks = num_blocks
        self.num_loops = num_loops
        self.capacity_schedule = capacity_schedule or [1.0, 0.5, 0.25][:num_loops]
        self.grad_ckpt = grad_ckpt
        self.world_pkm = world_pkm
        self.pkm_every_loop = pkm_every_loop

        self.blocks = nn.ModuleList(
            [
                CausalCrossMoDBlock(
                    d_model=d_model,
                    n_head=n_head,
                    n_kv_head=n_kv_head,
                    d_ff=d_ff,
                    dropout=dropout,
                    qk_norm=qk_norm,
                    num_loops=num_loops,
                    lora_rank=lora_rank,
                )
                for _ in range(num_blocks)
            ]
        )
        self.router_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(max(0, num_loops - 1))])
        self.routers = nn.ModuleList([nn.Linear(d_model, 1, bias=True) for _ in range(max(0, num_loops - 1))])
        for k_idx, rtr in enumerate(self.routers):
            target_p = max(0.05, min(0.95, self.capacity_schedule[k_idx + 1]))
            # Initialize bias at logit(target_p) so initial routing rate matches target capacity!
            nn.init.zeros_(rtr.weight)
            nn.init.constant_(rtr.bias, math.log(target_p / (1.0 - target_p)))

        self.step_emb = nn.Embedding(num_loops, d_model)
        nn.init.zeros_(self.step_emb.weight)
        self.loop_mod = nn.Parameter(torch.zeros(num_loops, num_blocks, 6, d_model))
        self.trunk_gates = nn.Parameter(torch.full((num_loops,), 0.15))

    def forward(
        self,
        h: torch.Tensor,
        h_trunk: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        budget_loss = h.new_zeros((), dtype=torch.float32)
        pkm_gates: list[torch.Tensor] = []
        pkm_masses: list[torch.Tensor] = []
        loop_rates: list[torch.Tensor] = []

        for k, cap in enumerate(self.capacity_schedule):
            h_in = h
            if k == 0 or cap >= 0.999:
                h_work = h_in
                for bi, blk in enumerate(self.blocks):
                    adaln = self.loop_mod[k, bi].to(h.dtype)
                    if self.grad_ckpt and self.training:
                        h_work = grad_checkpoint(blk, h_work, h_in, cos, sin, adaln, k, use_reentrant=False)
                    else:
                        h_work = blk(h_work, h_in, cos, sin, adaln, k)
                if self.world_pkm is not None and self.pkm_every_loop:
                    if self.grad_ckpt and self.training:
                        mem_out, g_p, m_p = grad_checkpoint(self.world_pkm, h_work, use_reentrant=False)
                    else:
                        mem_out, g_p, m_p = self.world_pkm(h_work)
                    h_work = h_work + mem_out
                    pkm_gates.append(g_p)
                    pkm_masses.append(m_p)
                h = h_work
                loop_rates.append(h.new_ones((), dtype=torch.float32))
            else:
                r_logits = self.routers[k - 1](self.router_norms[k - 1](h_in)).squeeze(-1)  # (B, T)
                probs = torch.sigmoid(r_logits)  # strictly causal per-token probability!
                hard = (probs > 0.5).to(probs.dtype)
                # Straight-through binary mask: exact 0.0 when probs <= 0.5, exact 1.0 when > 0.5!
                ste_mask = hard + (probs - probs.detach())
                scale = (ste_mask * probs).unsqueeze(-1).to(h.dtype)
                budget_loss = budget_loss + (probs.float().mean() - cap) ** 2
                loop_rates.append(hard.float().mean().detach())

                # At eval when NO token triggers this loop, skip compute completely!
                if (not self.training) and (hard.sum() == 0):
                    continue

                h_work = h_in + self.trunk_gates[k].to(h.dtype) * h_trunk + self.step_emb.weight[k].to(h.dtype)
                for bi, blk in enumerate(self.blocks):
                    adaln = self.loop_mod[k, bi].to(h.dtype)
                    if self.grad_ckpt and self.training:
                        h_work = grad_checkpoint(blk, h_work, h_in, cos, sin, adaln, k, use_reentrant=False)
                    else:
                        h_work = blk(h_work, h_in, cos, sin, adaln, k)
                if self.world_pkm is not None and self.pkm_every_loop:
                    if self.grad_ckpt and self.training:
                        mem_out, g_p, m_p = grad_checkpoint(self.world_pkm, h_work, use_reentrant=False)
                    else:
                        mem_out, g_p, m_p = self.world_pkm(h_work)
                    h_work = h_work + mem_out
                    pkm_gates.append(g_p)
                    pkm_masses.append(m_p)

                h = h_in + scale * (h_work - h_in)

        metrics: dict[str, torch.Tensor] = {
            "avg_loops": torch.stack(loop_rates).sum(),
            "loop2_rate": loop_rates[1] if len(loop_rates) > 1 else h.new_zeros(()),
            "loop3_rate": loop_rates[2] if len(loop_rates) > 2 else h.new_zeros(()),
        }
        if pkm_gates:
            metrics["world_pkm_gate"] = torch.stack(pkm_gates).mean()
            metrics["world_pkm_mass"] = torch.stack(pkm_masses).mean()
        return h, budget_loss, metrics


# ---------------------------------------------------------------------------
# 3. Organ 1: BrainV2 (`cartridge_brain_v2`)
# ---------------------------------------------------------------------------
@register_model("cartridge_brain_v2")
class BrainV2(BaseLM):
    """Corrected Cartridge-LM v2 Brain (3:1 Hybrid Trunk + Causal Cross-MoD CPU + Null-Sink World-PKM)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        ex = cfg.extra
        self.trunk_layers: int = int(ex.get("trunk_layers", cfg.n_layer))
        self.attn_every: int = int(ex.get("attn_every", 4))
        self.cpu_blocks: int = int(ex.get("cpu_blocks", 2))
        self.num_loops: int = int(ex.get("num_loops", 3))
        self.capacity_schedule: list[float] = [float(c) for c in ex.get("capacity_schedule", [1.0, 0.5, 0.25])]
        self.lora_rank: int = int(ex.get("lora_rank", 16))
        self.use_pkm: bool = bool(ex.get("use_pkm", True))
        self.grad_ckpt: bool = bool(ex.get("gradient_checkpointing", False))
        self.mtp_weight: float = float(ex.get("mtp_weight", 0.15))
        self.budget_loss_weight: float = float(ex.get("budget_loss_weight", 0.05))
        self.use_chunked_ce: bool = bool(ex.get("use_chunked_ce", False))

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len + 64, cfg.rope_theta)

        # Interleaved 3:1 Hybrid Trunk (Householder DeltaNet + GQA Attention every `attn_every` layers)
        self.trunk = nn.ModuleList(
            [
                Qwen4HybridBlock(
                    d_model=cfg.d_model,
                    n_head=cfg.n_head,
                    n_kv_head=cfg.effective_kv_heads,
                    d_ff=cfg.effective_d_ff,
                    use_attention=((i + 1) % self.attn_every == 0),
                    dropout=cfg.dropout,
                    qk_norm=cfg.qk_norm,
                )
                for i in range(self.trunk_layers)
            ]
        )

        world_pkm = (
            NullSinkWorldPKM(
                d_model=cfg.d_model,
                num_tables=int(ex.get("pkm_tables", 1)),
                n_keys=int(ex.get("pkm_n_keys", 128)),
                k_dim=int(ex.get("pkm_k_dim", 64)),
                d_mem=int(ex.get("d_mem", 256)),
                n_heads=int(ex.get("pkm_heads", 4)),
                top_k=int(ex.get("pkm_top_k", 16)),
                scale_keys=bool(ex.get("pkm_scale_keys", False)),
            )
            if self.use_pkm
            else None
        )
        self.reasoning_cpu = CausalCrossMoDTandem(
            d_model=cfg.d_model,
            n_head=cfg.n_head,
            n_kv_head=cfg.effective_kv_heads,
            d_ff=cfg.effective_d_ff,
            num_blocks=self.cpu_blocks,
            num_loops=self.num_loops,
            capacity_schedule=self.capacity_schedule,
            lora_rank=self.lora_rank,
            dropout=cfg.dropout,
            qk_norm=cfg.qk_norm,
            world_pkm=world_pkm,
            grad_ckpt=self.grad_ckpt,
            pkm_every_loop=bool(ex.get("pkm_every_loop", True)),
        )

        self.coda = Qwen4HybridBlock(
            d_model=cfg.d_model,
            n_head=cfg.n_head,
            n_kv_head=cfg.effective_kv_heads,
            d_ff=cfg.effective_d_ff,
            use_attention=True,
            dropout=cfg.dropout,
            qk_norm=cfg.qk_norm,
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if self.mtp_weight > 0.0:
            self.mtp_norm: RMSNorm | None = RMSNorm(cfg.d_model)
            self.mtp_proj: nn.Linear | None = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        else:
            self.mtp_norm = None
            self.mtp_proj = None

        self._init_all(cfg)

    def _init_all(self, cfg: ModelConfig) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        # Re-apply specialized router/gate/PKM/LoRA inits
        for blk in self.trunk:
            if not blk.use_attention:
                nn.init.constant_(blk.mixer.alpha_proj.bias, 2.5)
                nn.init.constant_(blk.mixer.beta_proj.bias, -1.0)
        for k_idx, rtr in enumerate(self.reasoning_cpu.routers):
            target_p = max(0.05, min(0.95, self.capacity_schedule[k_idx + 1]))
            nn.init.zeros_(rtr.weight)
            nn.init.constant_(rtr.bias, math.log(target_p / (1.0 - target_p)))
        nn.init.zeros_(self.reasoning_cpu.step_emb.weight)
        for cblk in self.reasoning_cpu.blocks:
            for llist in (cblk.lora_q, cblk.lora_o, cblk.lora_ff):
                for lmod in llist:
                    nn.init.zeros_(lmod.up.weight)
        if self.reasoning_cpu.world_pkm is not None:
            nn.init.normal_(self.reasoning_cpu.world_pkm.v_proj.weight, mean=0.0, std=0.01)

        eff_depth = self.trunk_layers + self.cpu_blocks * self.num_loops + 1
        resid_std = 0.02 / math.sqrt(2.0 * eff_depth)
        for blk in list(self.trunk) + [self.coda]:
            nn.init.normal_(blk.mixer.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=resid_std)
        for cblk in self.reasoning_cpu.blocks:
            nn.init.normal_(cblk.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(cblk.ffn.w_down.weight, mean=0.0, std=resid_std)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        prefix_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Run full Brain forward pass returning normalized final hidden states H_ctx.

        If `prefix_embeds` (shape `[B, K_aff, d_model]`) is given (mounted tool affordances),
        they are prepended as virtual environment tokens and stripped from the returned `H_ctx`.
        """
        h = self.tok_emb(input_ids)
        n_pref = 0
        if prefix_embeds is not None and prefix_embeds.size(1) > 0:
            n_pref = prefix_embeds.size(1)
            h = torch.cat([prefix_embeds.to(h.dtype), h], dim=1)

        t_tot = h.size(1)
        cos, sin = self.rope(t_tot, h.dtype)

        for blk in self.trunk:
            if self.grad_ckpt and self.training:
                h = grad_checkpoint(blk, h, cos, sin, use_reentrant=False)
            else:
                h = blk(h, cos, sin)
        h_trunk = h

        h, bud_loss, metrics = self.reasoning_cpu(h, h_trunk, cos, sin)

        if self.grad_ckpt and self.training:
            h = grad_checkpoint(self.coda, h, cos, sin, use_reentrant=False)
        else:
            h = self.coda(h, cos, sin)

        h = self.final_norm(h)
        if n_pref > 0:
            h = h[:, n_pref:, :]
        return h, bud_loss, metrics

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        prefix_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        h, bud_loss, metrics = self.encode_hidden(input_ids, prefix_embeds=prefix_embeds)
        aux = self.budget_loss_weight * bud_loss
        metrics["mod_budget_loss"] = bud_loss.detach()

        if targets is not None and self.use_chunked_ce and self.training:
            loss = chunked_linear_cross_entropy(h, self.lm_head.weight, targets)
            logits = None
        else:
            logits = self.lm_head(h)
            loss = (
                F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
                if targets is not None
                else None
            )

        if (
            self.mtp_weight > 0.0
            and self.mtp_proj is not None
            and self.mtp_norm is not None
            and targets is not None
            and h.size(1) >= 2
        ):
            h_mtp = self.mtp_norm(h[:, :-1] + self.mtp_proj(h[:, :-1]))
            y_mtp = targets[:, 1:]
            if self.use_chunked_ce and self.training:
                mtp_loss = chunked_linear_cross_entropy(h_mtp, self.lm_head.weight, y_mtp, ignore_index=-100)
            else:
                mtp_loss = F.cross_entropy(
                    self.lm_head(h_mtp).reshape(-1, self.cfg.vocab_size),
                    y_mtp.reshape(-1),
                    ignore_index=-100,
                )
            aux = aux + self.mtp_weight * mtp_loss
            metrics["mtp_loss"] = mtp_loss.detach()

        return ModelOutput(logits=logits, loss=loss, aux_loss=aux, metrics=metrics)

    def weights_sha256(self) -> str:
        """Exact cryptographic fingerprint of all Brain weights (proves 0% mutation during plugin compile)."""
        h = hashlib.sha256()
        for name, p in sorted(self.named_parameters(), key=lambda x: x[0]):
            h.update(name.encode("utf-8"))
            h.update(p.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()


# ---------------------------------------------------------------------------
# 4. Organ 2: SpecEncoder + Latent Action Bridge + Universal Motor Cerebellum
# ---------------------------------------------------------------------------
class SpecEncoder(nn.Module):
    """Bidirectional encoder E_w(Spec_p) -> (Affordance e_p ∈ R^{d_brain}, Spec Memory M_p ∈ R^{M x d_cer})."""

    def __init__(
        self,
        d_brain: int,
        d_cer: int,
        n_layers: int = 2,
        m_spec_slots: int = 64,
        use_pos_enc: bool = False,
    ) -> None:
        super().__init__()
        self.d_brain = d_brain
        self.d_cer = d_cer
        self.m_spec_slots = m_spec_slots
        self.use_pos_enc = use_pos_enc
        n_head = max(4, d_cer // 64)
        n_kv = max(2, n_head // 2)
        d_ff = int(round(d_cer * 2.75 / 64) * 64)

        self.emb_proj = nn.Linear(d_brain, d_cer, bias=False)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_cer,
                    nhead=n_head,
                    dim_feedforward=d_ff,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(n_layers)
            ]
        )
        # Learned pooling queries: slot 0 -> Affordance e_p, slots 1..M -> Cerebellum Spec Memory M_p
        self.pool_q = nn.Parameter(torch.randn(1, m_spec_slots + 1, d_cer) * 0.02)
        self.pool_attn = nn.MultiheadAttention(d_cer, n_head, dropout=0.0, batch_first=True)
        self.pool_norm = RMSNorm(d_cer)
        self.aff_proj = nn.Linear(d_cer, d_brain, bias=False)
        self.aff_norm = RMSNorm(d_brain)

    def encode_tokens(
        self,
        spec_ids: torch.Tensor,
        brain_tok_emb: nn.Embedding,
        spec_pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode tokenized MCP specs returning `(affordances, M_p, token_states [N_spec, T_spec, d_cer])`."""
        with torch.no_grad() if not brain_tok_emb.weight.requires_grad else torch.enable_grad():
            x_raw = brain_tok_emb(spec_ids)
        x = self.emb_proj(x_raw.to(self.emb_proj.weight.dtype))
        if self.use_pos_enc:
            t_sp = x.size(1)
            pos = torch.arange(t_sp, device=x.device, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, self.d_cer, 2, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / self.d_cer))
            pe = torch.zeros((t_sp, self.d_cer), device=x.device, dtype=torch.float32)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            x = x + (0.25 * pe.to(x.dtype)).unsqueeze(0)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=spec_pad_mask)
        q = self.pool_q.expand(x.size(0), -1, -1).to(x.dtype)
        pooled, _ = self.pool_attn(q, x, x, key_padding_mask=spec_pad_mask, need_weights=False)
        pooled = self.pool_norm(pooled)
        aff = self.aff_norm(self.aff_proj(pooled[:, 0, :]))  # [N_spec, d_brain]
        m_slots = pooled[:, 1:, :]                           # [N_spec, M, d_cer]
        return aff, m_slots, x

    def forward(
        self,
        spec_ids: torch.Tensor,
        brain_tok_emb: nn.Embedding,
        spec_pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode tokenized MCP specs `[N_spec, T_spec]` -> `(affordances [N_spec, d_brain], M_p [N_spec, M, d_cer])`."""
        aff, m_slots, _ = self.encode_tokens(spec_ids, brain_tok_emb, spec_pad_mask=spec_pad_mask)
        return aff, m_slots


class LatentIntentBridge(nn.Module):
    """Maps triggered Brain hidden state + context H_ctx -> L continuous intent vectors Z_intent."""

    def __init__(self, d_brain: int, d_cer: int, n_intent_slots: int = 12) -> None:
        super().__init__()
        self.n_intent_slots = n_intent_slots
        # Pointer head: compares Brain state against mounted affordances + learned null threshold
        self.ptr_q = nn.Linear(d_brain, d_brain, bias=False)
        self.null_aff = nn.Parameter(torch.randn(d_brain) * 0.02)

        # Continuous Intent Rollout: L learned latent query slots cross-attending to Brain H_ctx
        self.intent_queries = nn.Parameter(torch.randn(1, n_intent_slots, d_brain) * 0.02)
        n_head = max(4, d_brain // 64)
        self.intent_attn = nn.MultiheadAttention(d_brain, n_head, dropout=0.0, batch_first=True)
        self.intent_norm = RMSNorm(d_brain)
        self.to_cer = nn.Linear(d_brain, d_cer, bias=False)

    def pointer_logits(self, h_brain: torch.Tensor, affordances: torch.Tensor) -> torch.Tensor:
        """Compute pointer logits `[B, T, 1 + K]` (index 0 = NO_TOOL null slot, 1..K = plugins)."""
        b = h_brain.size(0)
        q = self.ptr_q(h_brain)  # [B, T, d_brain]
        null_k = self.null_aff.view(1, 1, -1).expand(b, 1, -1).to(q.dtype)
        keys = torch.cat([null_k, affordances.to(q.dtype)], dim=1)  # [B, 1+K, d_brain]
        return torch.einsum("btd,bkd->btk", q, keys) / math.sqrt(q.size(-1))

    def emit_intent(
        self,
        h_trigger: torch.Tensor,
        h_ctx: torch.Tensor,
        ctx_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Roll out L continuous latent intent vectors `[B, L_intent, d_cer]` conditioned on trigger + context."""
        b = h_ctx.size(0)
        q = self.intent_queries.expand(b, -1, -1).to(h_ctx.dtype) + h_trigger.unsqueeze(1)
        z, _ = self.intent_attn(q, h_ctx, h_ctx, key_padding_mask=ctx_pad_mask, need_weights=False)
        return self.to_cer(self.intent_norm(q + z))


SPAN_OPEN_ID = 13  # `<jupyter_code>` in SmolLM2 49k vocab: triggers atomic O(1) Span-Pointer `(start, end)`
SPAN_DONE_ID = 14  # `<jupyter_output>` in SmolLM2 49k vocab: fed after span injection with boundary state `h_{e*}`


class CerebellumCartridge(nn.Module):
    """Portable ~2.5 MB per-MCP Cartridge mounted ONLY inside the Universal Cerebellum (`Cartridge-LM v2.3`).

    Contains:
      - `affordance`: 1 vector `e_p ∈ R^{d_brain}` (for Brain perception & pointer targeting)
      - `spec_mem`: `M_p ∈ R^{M_kv × d_cer}` (initialized zero-shot by `SpecEncoder`, refinable!)
      - Full rank-`r` LoRA deltas on `emb_in`, Self-Attn (`q,k,v,o`), Cross-Attn (`q,k,v,o`),
        internal SwiGLU (`w_gate, w_up, w_down`), `emb_out`, `copy_q/k`, `copy_read_gate`, `copy_tok_filter`,
        and v2.3 Hybrid Atomic Span-Pointer heads (`span_trigger_head`, `span_sq/sk/eq/ek_lora`, `span_done_proj`).
    """

    def __init__(
        self,
        d_brain: int,
        d_cer: int,
        n_layers: int,
        d_ff: int,
        rank: int = 16,
        m_spec_slots: int = 64,
        init_aff: torch.Tensor | None = None,
        init_spec_mem: torch.Tensor | None = None,
        d_kv: int | None = None,
    ) -> None:
        super().__init__()
        self.d_brain = d_brain
        self.d_cer = d_cer
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.rank = rank
        self.m_spec_slots = m_spec_slots
        kv_dim = d_kv if d_kv is not None else d_cer

        aff_t = init_aff.detach().clone() if init_aff is not None else torch.zeros(d_brain)
        mem_t = init_spec_mem.detach().clone() if init_spec_mem is not None else torch.zeros(m_spec_slots, d_cer)
        self.affordance = nn.Parameter(aff_t)
        self.spec_mem = nn.Parameter(mem_t)

        self.emb_in_lora = _LoRALinearDelta(d_brain, d_cer, rank)
        self.sa_q = nn.ModuleList([_LoRALinearDelta(d_cer, d_cer, rank) for _ in range(n_layers)])
        self.sa_k = nn.ModuleList([_LoRALinearDelta(d_cer, kv_dim, rank) for _ in range(n_layers)])
        self.sa_v = nn.ModuleList([_LoRALinearDelta(d_cer, kv_dim, rank) for _ in range(n_layers)])
        self.sa_o = nn.ModuleList([_LoRALinearDelta(d_cer, d_cer, rank) for _ in range(n_layers)])
        self.ca_q = nn.ModuleList([_LoRALinearDelta(d_cer, d_cer, rank) for _ in range(n_layers)])
        self.ca_k = nn.ModuleList([_LoRALinearDelta(d_cer, kv_dim, rank) for _ in range(n_layers)])
        self.ca_v = nn.ModuleList([_LoRALinearDelta(d_cer, kv_dim, rank) for _ in range(n_layers)])
        self.ca_o = nn.ModuleList([_LoRALinearDelta(d_cer, d_cer, rank) for _ in range(n_layers)])
        self.ff_gate = nn.ModuleList([_LoRALinearDelta(d_cer, d_ff, rank) for _ in range(n_layers)])
        self.ff_up = nn.ModuleList([_LoRALinearDelta(d_cer, d_ff, rank) for _ in range(n_layers)])
        self.ff_down = nn.ModuleList([_LoRALinearDelta(d_ff, d_cer, rank) for _ in range(n_layers)])
        self.ff_d = nn.ModuleList([_LoRALinearDelta(d_cer, d_cer, rank) for _ in range(n_layers)])
        self.emb_out_lora = _LoRALinearDelta(d_cer, d_brain, max(32, rank * 2))
        self.copy_q_lora = _LoRALinearDelta(d_cer, d_cer, rank)
        self.copy_k_lora = _LoRALinearDelta(d_cer, d_cer, rank)
        self.copy_gate_delta = nn.Linear(d_cer, 1)
        nn.init.zeros_(self.copy_gate_delta.weight)
        nn.init.zeros_(self.copy_gate_delta.bias)
        # Pointer-cursor lookahead gate (`read_copy -> stop/continue copy`) + pre-softmax token copyability filter (`copy_tok_filter`)
        self.copy_read_gate = nn.Linear(d_cer, 1, bias=False)
        nn.init.zeros_(self.copy_read_gate.weight)
        self.copy_tok_filter = nn.Linear(d_cer, 1, bias=False)
        nn.init.zeros_(self.copy_tok_filter.weight)
        self.shift_deltas = nn.Parameter(torch.zeros(4))

        # v2.3 Atomic Span-Pointer `(start, end)` deltas (zero-init -> 100% backward-compatible on non-span tools!)
        r_sp = max(8, rank // 2)
        self.span_trigger_head = nn.Linear(d_cer, 1, bias=True)
        nn.init.zeros_(self.span_trigger_head.weight)
        nn.init.zeros_(self.span_trigger_head.bias)
        self.span_sq_lora = _LoRALinearDelta(d_cer, d_cer, r_sp)
        self.span_sk_lora = _LoRALinearDelta(d_cer * 3, d_cer, r_sp)
        self.span_eq_lora = _LoRALinearDelta(d_cer * 2, d_cer, r_sp)
        self.span_ek_lora = _LoRALinearDelta(d_cer * 3, d_cer, r_sp)
        self.span_done_proj = _LoRALinearDelta(d_cer, d_cer, r_sp)
        # v2.4 Multi-Span multi-scale position & span-width projections (zero-init -> 100% v2.3 compatible!)
        self.span_pos_proj = nn.Linear(d_cer, 4, bias=False)
        nn.init.zeros_(self.span_pos_proj.weight)
        self.span_len_proj = nn.Linear(d_cer, 4, bias=False)
        nn.init.zeros_(self.span_len_proj.weight)
        self.span_ord_emb = nn.Embedding(16, d_cer)
        nn.init.zeros_(self.span_ord_emb.weight)
        self.span_ord_end_emb = nn.Embedding(16, d_cer)
        nn.init.zeros_(self.span_ord_end_emb.weight)
        self.span_ord_len_bias = nn.Embedding(16, 4)
        nn.init.zeros_(self.span_ord_len_bias.weight)
        # v2.5 Gated Induction-Shift & Relative Span Cursor (bias=+20.0 => sigmoid==1.0 bit-exact in FP32 on legacy v2.4 checkpoints!)
        self.copy_shift_gate = nn.Linear(d_cer, 1, bias=True)
        nn.init.zeros_(self.copy_shift_gate.weight)
        nn.init.constant_(self.copy_shift_gate.bias, 20.0)
        self.tok_shift_filter = nn.Linear(d_cer, 1, bias=True)
        nn.init.zeros_(self.tok_shift_filter.weight)
        nn.init.constant_(self.tok_shift_filter.bias, 20.0)
        self.span_cursor_proj = nn.Linear(d_cer, 4, bias=False)
        nn.init.zeros_(self.span_cursor_proj.weight)
        self.span_lookahead_proj = _LoRALinearDelta(d_cer, d_cer, r_sp)

    def reset_v25_gates_for_training(self) -> None:
        """Open v2.5 multiplicative shift gates & relative cursor for active gradient learning on new cartridges."""
        nn.init.zeros_(self.copy_shift_gate.weight)
        nn.init.zeros_(self.copy_shift_gate.bias)
        nn.init.zeros_(self.tok_shift_filter.weight)
        nn.init.zeros_(self.tok_shift_filter.bias)
        nn.init.zeros_(self.span_cursor_proj.weight)

    def optimizer_param_groups(
        self,
        lr_lora: float = 1.5e-3,
        lr_mem: float = 2.5e-4,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Stabilized param groups preventing Step-1 Adam shock on `copy_gate_delta` and `spec_mem`."""
        mem_ids = {
            id(self.affordance),
            id(self.spec_mem),
            id(self.copy_gate_delta.weight),
            id(self.copy_gate_delta.bias),
        }
        mem_params = [p for p in self.parameters() if id(p) in mem_ids]
        lora_params = [p for p in self.parameters() if id(p) not in mem_ids]
        return [
            {"params": lora_params, "lr": lr_lora, "weight_decay": weight_decay},
            {"params": mem_params, "lr": lr_mem, "weight_decay": 0.0},
        ]

    def size_bytes_bf16(self) -> int:
        return sum(p.numel() for p in self.parameters()) * 2


class CerebellumDecoderLayer(nn.Module):
    """Single Motor Cerebellum decoder layer: Causal Self-Attn + Cross-Attn to `[M_p; H_ctx; Z_intent]` + SwiGLU."""

    def __init__(self, d_cer: int, n_head: int, n_kv_head: int, d_ff: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = d_cer // n_head
        self.n_rep = n_head // n_kv_head

        self.norm1 = RMSNorm(d_cer)
        self.sa_q = nn.Linear(d_cer, d_cer, bias=False)
        self.sa_k = nn.Linear(d_cer, n_kv_head * self.head_dim, bias=False)
        self.sa_v = nn.Linear(d_cer, n_kv_head * self.head_dim, bias=False)
        self.sa_o = nn.Linear(d_cer, d_cer, bias=False)
        self.sa_qn = RMSNorm(self.head_dim)
        self.sa_kn = RMSNorm(self.head_dim)

        self.norm2 = RMSNorm(d_cer)
        self.norm_mem = RMSNorm(d_cer)
        self.ca_q = nn.Linear(d_cer, d_cer, bias=False)
        self.ca_k = nn.Linear(d_cer, n_kv_head * self.head_dim, bias=False)
        self.ca_v = nn.Linear(d_cer, n_kv_head * self.head_dim, bias=False)
        self.ca_o = nn.Linear(d_cer, d_cer, bias=False)
        self.ca_qn = RMSNorm(self.head_dim)
        self.ca_kn = RMSNorm(self.head_dim)

        self.norm3 = RMSNorm(d_cer)
        self.ffn = SwiGLU(d_cer, d_ff, dropout=0.0)

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mem_valid_mask: torch.Tensor | None = None,
        cartridge: CerebellumCartridge | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        b, t, d = x.shape
        # 1. Causal Self-Attention
        h1 = self.norm1(x)
        q_s = self.sa_q(h1) + (cartridge.sa_q[layer_idx](h1) if cartridge is not None else 0)
        k_s = self.sa_k(h1) + (cartridge.sa_k[layer_idx](h1) if cartridge is not None and hasattr(cartridge, "sa_k") else 0)
        v_s = self.sa_v(h1) + (cartridge.sa_v[layer_idx](h1) if cartridge is not None and hasattr(cartridge, "sa_v") else 0)
        q = self.sa_qn(q_s.view(b, t, self.n_head, self.head_dim)).transpose(1, 2)
        k = self.sa_kn(k_s.view(b, t, self.n_kv_head, self.head_dim)).transpose(1, 2)
        v = v_s.view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_emb(q, k, cos, sin)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.n_rep > 1)
        sa = sa.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.sa_o(sa) + (cartridge.sa_o[layer_idx](sa) if cartridge is not None else 0)

        # 2. Cross-Attention over `[M_p ; H_ctx_proj ; Z_intent]`
        h2 = self.norm2(x)
        mn = self.norm_mem(mem)
        tm = mem.size(1)
        qc_lin = self.ca_q(h2) + (cartridge.ca_q[layer_idx](h2) if cartridge is not None else 0)
        kc_lin = self.ca_k(mn) + (cartridge.ca_k[layer_idx](mn) if cartridge is not None and hasattr(cartridge, "ca_k") else 0)
        vc_lin = self.ca_v(mn) + (cartridge.ca_v[layer_idx](mn) if cartridge is not None and hasattr(cartridge, "ca_v") else 0)
        qc = self.ca_qn(qc_lin.view(b, t, self.n_head, self.head_dim)).transpose(1, 2)
        kc = self.ca_kn(kc_lin.view(b, tm, self.n_kv_head, self.head_dim)).transpose(1, 2)
        vc = vc_lin.view(b, tm, self.n_kv_head, self.head_dim).transpose(1, 2)
        attn_mask = mem_valid_mask.view(b, 1, 1, tm) if mem_valid_mask is not None else None
        ca = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=attn_mask, enable_gqa=self.n_rep > 1)
        ca = ca.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.ca_o(ca) + (cartridge.ca_o[layer_idx](ca) if cartridge is not None else 0)

        # 3. SwiGLU FFN (internal gate/up/down LoRA prevents frozen SwiGLU gates from blocking new patterns!)
        h3 = self.norm3(x)
        if cartridge is not None and hasattr(cartridge, "ff_gate"):
            base_gate, base_up = self.ffn.w_gate_up(h3).chunk(2, dim=-1)
            g_ff = F.silu(base_gate + cartridge.ff_gate[layer_idx](h3))
            u_ff = base_up + cartridge.ff_up[layer_idx](h3)
            act_ff = g_ff * u_ff
            ff = self.ffn.w_down(act_ff) + cartridge.ff_down[layer_idx](act_ff) + cartridge.ff_d[layer_idx](h3)
        else:
            ff = self.ffn(h3) + (cartridge.ff_d[layer_idx](h3) if cartridge is not None else 0)
        return x + ff


class UniversalCerebellum(nn.Module):
    """Shared Motor Cerebellum D_{psi_0} with Pointer-Generator Copy Head and shared Brain vocab."""

    def __init__(
        self,
        d_brain: int,
        d_cer: int,
        n_layers: int,
        n_head: int,
        n_kv_head: int,
        d_ff: int,
        max_action_len: int = 1024,
        use_copy_pointer: bool = True,
    ) -> None:
        super().__init__()
        self.d_brain = d_brain
        self.d_cer = d_cer
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.use_copy_pointer = use_copy_pointer

        self.emb_in = nn.Linear(d_brain, d_cer, bias=False)
        self.emb_out = nn.Linear(d_cer, d_brain, bias=False)
        self.ctx_proj = nn.Linear(d_brain, d_cer, bias=False)
        self.rope = RotaryEmbedding(d_cer // n_head, max_action_len + 16, 100000.0)
        self.layers = nn.ModuleList(
            [CerebellumDecoderLayer(d_cer, n_head, n_kv_head, d_ff) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_cer)

        # Pointer-Generator Copy Head: directly copies exact numbers/names/IDs from Brain context (+ optional Spec)!
        self.copy_q = nn.Linear(d_cer, d_cer, bias=False)
        self.copy_k = nn.Linear(d_cer, d_cer, bias=False)
        self.copy_gate = nn.Linear(d_cer, 1, bias=True)
        nn.init.constant_(self.copy_gate.bias, 1.0)  # start favoring vocab, smoothly opens copy!
        # Symbolic Induction-Shift biases (`[A] -> [B]` monotonic span continuation, prevents BPE subword stutter!):
        self.use_induction_shift = False
        self.shift_uni_bias = 2.8
        self.shift_bi_bias = 3.8
        self.shift_tri_bias = 3.5
        self.shift_quad_bias = 3.2
        self.repeat_self_pen = -2.5

    def forward(
        self,
        action_in_ids: torch.Tensor,
        brain_tok_emb: nn.Embedding,
        z_intent: torch.Tensor,
        h_ctx: torch.Tensor | None = None,
        ctx_input_ids: torch.Tensor | None = None,
        spec_mem: torch.Tensor | None = None,
        cartridge: CerebellumCartridge | None = None,
        ctx_valid_mask: torch.Tensor | None = None,
        last_only: bool = False,
        spec_token_states: torch.Tensor | None = None,
        spec_input_ids: torch.Tensor | None = None,
        spec_valid_mask: torch.Tensor | None = None,
        span_done_end_idx: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute log-probabilities `[B, T_act or 1, V]` over vocabulary (with Context + Copy-Pointer + v2.3 Span trigger)."""
        b, ta = action_in_ids.shape
        # Read Brain embeddings (stop-grad whenever Brain is frozen -> 0 gradient into Brain!)
        raw_e = brain_tok_emb(action_in_ids)
        if not brain_tok_emb.weight.requires_grad:
            raw_e = raw_e.detach()
        raw_e = raw_e.to(self.emb_in.weight.dtype)
        x = self.emb_in(raw_e) + (
            cartridge.emb_in_lora(raw_e) if cartridge is not None and hasattr(cartridge, "emb_in_lora") else 0
        )

        # Build unified Cross-Attention memory `[M_p ; W_ctx(H_ctx) ; Z_intent]`
        mem_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []

        if cartridge is not None:
            cm = cartridge.spec_mem.unsqueeze(0).expand(b, -1, -1).to(x.dtype)
            mem_parts.append(cm)
            mask_parts.append(torch.ones((b, cm.size(1)), device=x.device, dtype=torch.bool))
        elif spec_mem is not None:
            mem_parts.append(spec_mem.to(x.dtype))
            mask_parts.append(torch.ones((b, spec_mem.size(1)), device=x.device, dtype=torch.bool))

        h_ctx_cer: torch.Tensor | None = None
        if h_ctx is not None:
            h_ctx_cer = self.ctx_proj(h_ctx.to(x.dtype))
            mem_parts.append(h_ctx_cer)
            if ctx_valid_mask is not None:
                mask_parts.append(ctx_valid_mask.bool())
            else:
                mask_parts.append(torch.ones((b, h_ctx_cer.size(1)), device=x.device, dtype=torch.bool))

            # v2.3 Span-Done boundary injection: feed `h_ctx_cer[e*]` at any step right after `<SPAN>` completes!
            if (
                span_done_end_idx is not None
                and cartridge is not None
                and hasattr(cartridge, "span_done_proj")
            ):
                active_done = span_done_end_idx >= 0
                if active_done.any():
                    max_t = h_ctx_cer.size(1) - 1
                    clamped_e = span_done_end_idx.clamp(0, max_t)
                    b_idx = torch.arange(b, device=x.device).unsqueeze(1).expand_as(clamped_e)
                    h_end_gathered = h_ctx_cer[b_idx, clamped_e]
                    done_delta = cartridge.span_done_proj(h_end_gathered).to(x.dtype)
                    if hasattr(cartridge, "span_lookahead_proj"):
                        # Post-span causal lookahead (`e* + 4..7`): lets variable-arity lists/tables see whether
                        # another `<R_{k+1}>` item or the next section `<A>` follows the closing delimiter `</R_k>`!
                        h_la4 = h_ctx_cer[b_idx, (clamped_e + 4).clamp(0, max_t)]
                        h_la6 = h_ctx_cer[b_idx, (clamped_e + 6).clamp(0, max_t)]
                        done_delta = done_delta + cartridge.span_lookahead_proj(0.5 * (h_la4 + h_la6)).to(x.dtype)
                    if hasattr(cartridge, "span_ord_end_emb"):
                        done_ord = (active_done.long().cumsum(dim=-1).clamp_min(1) - 1).clamp_max(15)
                        done_delta = done_delta + cartridge.span_ord_end_emb(done_ord).to(x.dtype)
                    x = x + torch.where(active_done.unsqueeze(-1), done_delta, torch.zeros_like(done_delta))

        mem_parts.append(z_intent.to(x.dtype))
        mask_parts.append(torch.ones((b, z_intent.size(1)), device=x.device, dtype=torch.bool))

        mem = torch.cat(mem_parts, dim=1)
        mem_mask = torch.cat(mask_parts, dim=1)

        cos, sin = self.rope(ta, x.dtype)
        for li, layer in enumerate(self.layers):
            x = layer(x, mem, cos, sin, mem_valid_mask=mem_mask, cartridge=cartridge, layer_idx=li)
        x = self.final_norm(x)
        if last_only:
            x = x[:, -1:, :]
        t_out = x.size(1)

        # Vocabulary distribution via shared Brain embedding matrix (projected from d_cer -> d_brain)
        h_out = self.emb_out(x) + (cartridge.emb_out_lora(x) if cartridge is not None else 0)
        w_vocab = brain_tok_emb.weight if brain_tok_emb.weight.requires_grad else brain_tok_emb.weight.detach()
        vocab_logits = F.linear(h_out, w_vocab.to(h_out.dtype)).float()
        if (
            cartridge is not None
            and hasattr(cartridge, "span_trigger_head")
            and vocab_logits.size(-1) > SPAN_OPEN_ID
        ):
            vocab_logits[:, :, SPAN_OPEN_ID] = (
                vocab_logits[:, :, SPAN_OPEN_ID] + cartridge.span_trigger_head(x).float().squeeze(-1)
            )

        if (not self.use_copy_pointer) or (h_ctx_cer is None) or (ctx_input_ids is None):
            out_lp = F.log_softmax(vocab_logits, dim=-1)
            return (out_lp, x) if return_hidden else out_lp

        # Exact Log-Space Pointer-Generator Mixture (prevents `clamp_min(1e-9)` zero-gradient trap on unseen tokens!):
        log_p_vocab = F.log_softmax(vocab_logits, dim=-1)  # [B, t_out, V]
        cq_base = self.copy_q(x) + (cartridge.copy_q_lora(x) if cartridge is not None and hasattr(cartridge, "copy_q_lora") else 0)
        cq = cq_base.float()

        copy_states_list = [h_ctx_cer]
        copy_ids_list = [ctx_input_ids]
        copy_mask_list = [
            ctx_valid_mask.bool()
            if ctx_valid_mask is not None
            else torch.ones((b, h_ctx_cer.size(1)), device=x.device, dtype=torch.bool)
        ]
        if spec_token_states is not None and spec_input_ids is not None:
            copy_states_list.append(spec_token_states.to(h_ctx_cer.dtype))
            copy_ids_list.append(spec_input_ids)
            copy_mask_list.append(
                spec_valid_mask.bool()
                if spec_valid_mask is not None
                else torch.ones((b, spec_token_states.size(1)), device=x.device, dtype=torch.bool)
            )

        all_copy_states = torch.cat(copy_states_list, dim=1)
        all_copy_ids = torch.cat(copy_ids_list, dim=1)
        all_copy_mask = torch.cat(copy_mask_list, dim=1)

        ck_base = self.copy_k(all_copy_states) + (
            cartridge.copy_k_lora(all_copy_states) if cartridge is not None and hasattr(cartridge, "copy_k_lora") else 0
        )
        copy_scores = torch.bmm(cq_base, ck_base.transpose(1, 2)).float() / math.sqrt(self.d_cer)

        copy_tok_e: torch.Tensor | None = None
        if cartridge is not None and (
            hasattr(cartridge, "copy_tok_filter")
            or hasattr(cartridge, "copy_read_gate")
            or hasattr(cartridge, "tok_shift_filter")
        ):
            copy_tok_e = self.emb_in(brain_tok_emb(all_copy_ids).detach().to(self.emb_in.weight.dtype))

        if self.use_induction_shift and all_copy_ids.size(1) >= 2:
            sd = (
                cartridge.shift_deltas.float()
                if cartridge is not None and hasattr(cartridge, "shift_deltas")
                else None
            )
            w_uni = self.shift_uni_bias + (sd[0] if sd is not None else 0.0)
            w_bi = self.shift_bi_bias + (sd[1] if sd is not None else 0.0)
            w_tri = self.shift_tri_bias + (sd[2] if sd is not None else 0.0)
            w_quad = self.shift_quad_bias
            w_rep = self.repeat_self_pen + (sd[3] if sd is not None else 0.0)

            # Vectorized Causal Induction-Shift: if previous emitted token matched source[s-1], boost source[s]!
            act_tail = action_in_ids[:, -1:] if last_only else action_in_ids  # [B, t_out]
            prev_src = F.pad(all_copy_ids[:, :-1], (1, 0), value=-99)        # source[s-1] at index s
            prev_mask = F.pad(all_copy_mask[:, :-1], (1, 0), value=False)
            uni_match = (act_tail.unsqueeze(-1) == prev_src.unsqueeze(1)) & prev_mask.unsqueeze(1)
            shift_bonus = w_uni * uni_match.float()

            if all_copy_ids.size(1) >= 3 and action_in_ids.size(1) >= 2:
                if last_only:
                    prev_act = action_in_ids[:, -2:-1]
                else:
                    prev_act = F.pad(action_in_ids[:, :-1], (1, 0), value=-88)
                prev2_src = F.pad(all_copy_ids[:, :-2], (2, 0), value=-77)
                prev2_mask = F.pad(all_copy_mask[:, :-2], (2, 0), value=False)
                bi_match = uni_match & (prev_act.unsqueeze(-1) == prev2_src.unsqueeze(1)) & prev2_mask.unsqueeze(1)
                shift_bonus = shift_bonus + w_bi * bi_match.float()

                if all_copy_ids.size(1) >= 4 and action_in_ids.size(1) >= 3:
                    if last_only:
                        prev2_act = action_in_ids[:, -3:-2]
                    else:
                        prev2_act = F.pad(action_in_ids[:, :-2], (2, 0), value=-66)
                    prev3_src = F.pad(all_copy_ids[:, :-3], (3, 0), value=-55)
                    prev3_mask = F.pad(all_copy_mask[:, :-3], (3, 0), value=False)
                    tri_match = bi_match & (prev2_act.unsqueeze(-1) == prev3_src.unsqueeze(1)) & prev3_mask.unsqueeze(1)
                    shift_bonus = shift_bonus + w_tri * tri_match.float()

                    if all_copy_ids.size(1) >= 5 and action_in_ids.size(1) >= 4:
                        if last_only:
                            prev3_act = action_in_ids[:, -4:-3]
                        else:
                            prev3_act = F.pad(action_in_ids[:, :-3], (3, 0), value=-44)
                        prev4_src = F.pad(all_copy_ids[:, :-4], (4, 0), value=-33)
                        prev4_mask = F.pad(all_copy_mask[:, :-4], (4, 0), value=False)
                        quad_match = tri_match & (prev3_act.unsqueeze(-1) == prev4_src.unsqueeze(1)) & prev4_mask.unsqueeze(1)
                        shift_bonus = shift_bonus + w_quad * quad_match.float()

            # Penalize immediate BPE self-stutter (`src[s] == act_tail` when `src[s] != src[s-1]`)
            same_tok = (act_tail.unsqueeze(-1) == all_copy_ids.unsqueeze(1)) & (~uni_match)
            shift_bonus = shift_bonus + w_rep * same_tok.float()

            # v2.5 Multiplicative Shift Gating: suppresses Induction-Shift at field transitions (`#`) & closing tags (`</`)!
            if cartridge is not None and hasattr(cartridge, "copy_shift_gate"):
                step_sg = torch.sigmoid(cartridge.copy_shift_gate(x).float())  # [B, t_out, 1]
                shift_bonus = shift_bonus * step_sg
            if cartridge is not None and hasattr(cartridge, "tok_shift_filter") and copy_tok_e is not None:
                src_sg = torch.sigmoid(
                    cartridge.tok_shift_filter(all_copy_states + copy_tok_e.to(all_copy_states.dtype)).float()
                ).transpose(1, 2)  # [B, 1, T_copy]
                shift_bonus = shift_bonus * src_sg
            copy_scores = copy_scores + shift_bonus

        if cartridge is not None and hasattr(cartridge, "copy_tok_filter") and copy_tok_e is not None:
            # Pre-softmax source-token copyability filter (`[B, 1, T_copy]`): suppresses structural closing tags (`</`)
            # so repeated phrases at the end of `<T>` never steal `copy_attn` away from content slots `<K>`!
            tok_bias = cartridge.copy_tok_filter(all_copy_states + copy_tok_e.to(all_copy_states.dtype)).float().transpose(1, 2)
            copy_scores = copy_scores + tok_bias

        copy_scores = copy_scores.masked_fill(~all_copy_mask.unsqueeze(1), -1e9)
        copy_attn = F.softmax(copy_scores, dim=-1)  # [B, t_out, T_copy]

        # Pointer-cursor lookahead gate: sees BOTH decoder state `x` AND pointed token identity + state `read_copy`,
        # allowing instant copy termination when cursor advances onto a closing delimiter (`</...>`, backtick, etc.)!
        cg_logit = self.copy_gate(x).float() + (cartridge.copy_gate_delta(x).float() if cartridge is not None else 0.0)
        if cartridge is not None and hasattr(cartridge, "copy_read_gate") and copy_tok_e is not None:
            read_copy = torch.bmm(copy_attn.to(all_copy_states.dtype), all_copy_states + copy_tok_e.to(all_copy_states.dtype))
            cg_logit = cg_logit + cartridge.copy_read_gate(read_copy).float()
        log_lam = F.logsigmoid(cg_logit)          # log(lambda)
        one_minus_lam = torch.sigmoid(-cg_logit)  # 1 - lambda

        log_vocab_term = log_lam + log_p_vocab
        copy_mass = torch.zeros_like(log_vocab_term)
        idx_exp = all_copy_ids.unsqueeze(1).expand(-1, t_out, -1)  # [B, t_out, T_copy]
        copy_mass = copy_mass.scatter_add(-1, idx_exp, one_minus_lam * copy_attn)
        log_copy_term = copy_mass.clamp_min(1e-37).log()
        out_lp = torch.where(copy_mass > 0.0, torch.logaddexp(log_vocab_term, log_copy_term), log_vocab_term)
        return (out_lp, x) if return_hidden else out_lp

    def predict_span_logits(
        self,
        x_span: torch.Tensor,                      # [N_sp, d_cer]
        h_ctx: torch.Tensor,                       # [N_sp, T_ctx, d_brain]
        ctx_input_ids: torch.Tensor,               # [N_sp, T_ctx]
        brain_tok_emb: nn.Embedding,
        ctx_valid_mask: torch.Tensor,              # [N_sp, T_ctx]
        cartridge: CerebellumCartridge,
        start_idx_override: torch.Tensor | None = None,  # [N_sp] ground-truth s* at train time
        span_ord: torch.Tensor | None = None,      # [N_sp] causal count of prior SPAN_DONE_ID tokens
        prev_end_idx: torch.Tensor | None = None,  # [N_sp] token index e* of preceding span (-1 if first)
        start_valid_mask: torch.Tensor | None = None,  # [N_sp, T_ctx] formal structural start constraint
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """v2.3/v2.4 Bilinear Atomic Span-Pointer `(start_logits, end_logits, s_chosen)` with multi-span ordinal slot."""
        n_sp, t_ctx = ctx_input_ids.shape
        dt = self.emb_in.weight.dtype
        ord_clamped = span_ord.clamp(0, 15) if span_ord is not None else None
        xs = F.rms_norm(x_span.to(dt), (self.d_cer,))
        h_cer = F.rms_norm(self.ctx_proj(h_ctx.to(dt)), (self.d_cer,))
        tok_e = F.rms_norm(self.emb_in(brain_tok_emb(ctx_input_ids).detach().to(dt)), (self.d_cer,))

        # Orthogonal unit-RMS boundary channels: `start` sees `(h_s, tok_{s-1}, tok_{s-2})`, `end` sees `(h_e, tok_{e+1}, tok_{e+2})`!
        z_pad1 = torch.zeros_like(tok_e[:, :1, :])
        z_pad2 = torch.zeros_like(tok_e[:, :2, :])
        z_pad3 = torch.zeros_like(tok_e[:, :3, :])
        tok_prev1 = torch.cat([z_pad1, tok_e[:, :-1, :]], dim=1)
        tok_prev2 = torch.cat([z_pad2, tok_e[:, :-2, :]], dim=1)
        tok_prev3 = torch.cat([z_pad3, tok_e[:, :-3, :]], dim=1)
        tok_next1 = torch.cat([tok_e[:, 1:, :], z_pad1], dim=1)
        tok_next2 = torch.cat([tok_e[:, 2:, :], z_pad2], dim=1)

        feat_start = torch.cat([h_cer, tok_prev1, tok_prev2], dim=-1)
        feat_end = torch.cat([h_cer, tok_next1, tok_next2], dim=-1)

        q_st = 0.25 * F.rms_norm(self.copy_q(xs), (self.d_cer,)) + cartridge.span_sq_lora(xs)
        if ord_clamped is not None and hasattr(cartridge, "span_ord_emb"):
            q_st = q_st + cartridge.span_ord_emb(ord_clamped).to(dt)
        k_st = 0.25 * F.rms_norm(self.copy_k(h_cer), (self.d_cer,)) + cartridge.span_sk_lora(feat_start)
        start_logits = torch.bmm(q_st.unsqueeze(1), k_st.transpose(1, 2)).squeeze(1).float() / math.sqrt(self.d_cer)
        vmask = ctx_valid_mask.bool()
        pos_idx = torch.arange(t_ctx, device=xs.device).unsqueeze(0)
        if hasattr(cartridge, "span_pos_proj"):
            pf = pos_idx.float()
            vlen = vmask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            pos_basis = torch.stack(
                [
                    torch.log1p(pf).expand(n_sp, -1),
                    (pf / (32.0 + pf)).expand(n_sp, -1),
                    (pf / (256.0 + pf)).expand(n_sp, -1),
                    pf.expand(n_sp, -1) / vlen,
                ],
                dim=-1,
            )  # [N_sp, T_ctx, 4]
            w_pos = cartridge.span_pos_proj(xs).float()
            start_logits = start_logits + (w_pos.unsqueeze(1) * pos_basis).sum(dim=-1)
        if prev_end_idx is not None and hasattr(cartridge, "span_cursor_proj"):
            has_prev = (prev_end_idx >= 0).unsqueeze(1)  # [N_sp, 1]
            rel = (pos_idx - prev_end_idx.unsqueeze(1)).float()
            rel_pos = rel.clamp_min(0.0)
            cur_basis = torch.stack(
                [
                    (rel > 0.0).float(),
                    torch.log1p(rel_pos),
                    rel_pos / (16.0 + rel_pos),
                    (rel <= 0.0).float(),
                ],
                dim=-1,
            ) * has_prev.unsqueeze(-1).float()
            w_cur = cartridge.span_cursor_proj(xs).float()
            start_logits = start_logits + (w_cur.unsqueeze(1) * cur_basis).sum(dim=-1)
        eff_start_mask = vmask if start_valid_mask is None else (vmask & start_valid_mask.bool())
        has_any_valid = eff_start_mask.any(dim=-1, keepdim=True)
        eff_start_mask = torch.where(has_any_valid, eff_start_mask, vmask)
        start_logits = start_logits.masked_fill(~eff_start_mask, -1e9)

        s_chosen = start_idx_override.clamp(0, t_ctx - 1) if start_idx_override is not None else start_logits.argmax(dim=-1)
        ar = torch.arange(n_sp, device=xs.device)
        # Pure 3-token opening-delimiter signature `(tok_{s*-1}, tok_{s*-2}, tok_{s*-3})` (`"` vs ````python\n`)
        # undiluted by `h_cer`, so `q_en` strictly rejects internal docstring backticks when closing a code fence!
        h_open = F.rms_norm(
            tok_prev1[ar, s_chosen] + 0.7 * tok_prev2[ar, s_chosen] + 0.5 * tok_prev3[ar, s_chosen],
            (self.d_cer,),
        )

        q_en = 0.25 * F.rms_norm(self.copy_q(xs), (self.d_cer,)) + cartridge.span_eq_lora(torch.cat([xs, h_open], dim=-1))
        if ord_clamped is not None and hasattr(cartridge, "span_ord_end_emb"):
            q_en = q_en + cartridge.span_ord_end_emb(ord_clamped).to(dt)
        k_en = 0.25 * F.rms_norm(self.copy_k(h_cer), (self.d_cer,)) + cartridge.span_ek_lora(feat_end)
        end_logits = torch.bmm(q_en.unsqueeze(1), k_en.transpose(1, 2)).squeeze(1).float() / math.sqrt(self.d_cer)

        if hasattr(cartridge, "span_len_proj"):
            delta = (pos_idx - s_chosen.unsqueeze(1)).clamp_min(0).float()
            len_basis = torch.stack(
                [
                    torch.log1p(delta),
                    delta / (16.0 + delta),
                    delta / (128.0 + delta),
                    delta / (1024.0 + delta),
                ],
                dim=-1,
            )  # [N_sp, T_ctx, 4]
            w_len = cartridge.span_len_proj(xs).float()
            if ord_clamped is not None and hasattr(cartridge, "span_ord_len_bias"):
                w_len = w_len + cartridge.span_ord_len_bias(ord_clamped).float()
            end_logits = end_logits + (w_len.unsqueeze(1) * len_basis).sum(dim=-1)
        valid_end = vmask & (pos_idx >= s_chosen.unsqueeze(1))
        end_logits = end_logits.masked_fill(~valid_end, -1e9)
        return start_logits, end_logits, s_chosen


@register_model("brain_cerebellum_v2")
class BrainCerebellumSystem(BaseLM):
    """Complete Cartridge-LM v2 (`BrainV2` + `SpecEncoder` + `LatentIntentBridge` + `UniversalCerebellum`)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        ex = cfg.extra
        self.d_brain = cfg.d_model
        self.d_cer = int(ex.get("d_cer", 384))
        self.cer_layers = int(ex.get("cer_layers", 4))
        self.cer_heads = int(ex.get("cer_heads", 6))
        self.cer_kv_heads = int(ex.get("cer_kv_heads", 2))
        self.cer_ff = int(ex.get("cer_ff", 1024))
        self.m_spec_slots = int(ex.get("m_spec_slots", 64))
        self.n_intent_slots = int(ex.get("n_intent_slots", 12))
        self.use_copy_pointer = bool(ex.get("use_copy_pointer", True))
        self.use_spec_copy_pointer = bool(ex.get("use_spec_copy_pointer", False))
        self.use_spec_pos_enc = bool(ex.get("use_spec_pos_enc", False))
        self.use_h_ctx_in_cer = bool(ex.get("use_h_ctx_in_cer", True))

        self.brain = BrainV2(cfg)
        self.spec_encoder = SpecEncoder(
            self.d_brain,
            self.d_cer,
            n_layers=2,
            m_spec_slots=self.m_spec_slots,
            use_pos_enc=self.use_spec_pos_enc,
        )
        self.bridge = LatentIntentBridge(self.d_brain, self.d_cer, n_intent_slots=self.n_intent_slots)
        self.cerebellum = UniversalCerebellum(
            d_brain=self.d_brain,
            d_cer=self.d_cer,
            n_layers=self.cer_layers,
            n_head=self.cer_heads,
            n_kv_head=self.cer_kv_heads,
            d_ff=self.cer_ff,
            use_copy_pointer=self.use_copy_pointer,
        )

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None, **kwargs: Any) -> ModelOutput:
        """Standard LM forward delegates strictly to Organ 1 (BrainV2, 0% tool weights)."""
        return self.brain(input_ids, targets=targets, **kwargs)

    def compile_spec_zeroshot(
        self,
        spec_ids: torch.Tensor,
        rank: int = 12,
        spec_pad_mask: torch.Tensor | None = None,
    ) -> CerebellumCartridge:
        """Zero-shot compilation (< 0.5 s): `E_w(Spec_p) -> portable CerebellumCartridge`."""
        with torch.no_grad():
            aff, m_slots = self.spec_encoder(spec_ids, self.brain.tok_emb, spec_pad_mask=spec_pad_mask)
        d_kv = self.cer_kv_heads * (self.d_cer // self.cer_heads)
        return CerebellumCartridge(
            d_brain=self.d_brain,
            d_cer=self.d_cer,
            n_layers=self.cer_layers,
            d_ff=self.cer_ff,
            rank=rank,
            m_spec_slots=self.m_spec_slots,
            init_aff=aff[0],
            init_spec_mem=m_slots[0],
            d_kv=d_kv,
        )

    def freeze_brain_and_base_cerebellum(self) -> None:
        """Lock 100% of Brain + SpecEncoder + Bridge + Base Cerebellum before per-MCP Cartridge tuning."""
        for p in self.parameters():
            p.requires_grad_(False)

    def forward_spec_hiding_episode(
        self,
        ctx_ids: torch.Tensor,
        ctx_valid_mask: torch.Tensor,
        trigger_pos: torch.Tensor,
        spec_ids_list: torch.Tensor,       # [B, K, T_spec]
        spec_pad_mask: torch.Tensor,       # [B, K, T_spec] (True = pad)
        target_tool_idx: torch.Tensor,     # [B] in {0=NO_TOOL, 1..K}
        action_in_ids: torch.Tensor,       # [B, T_act]
        action_tgt_ids: torch.Tensor,      # [B, T_act] (-100 padded)
    ) -> dict[str, torch.Tensor]:
        """End-to-end differentiable Spec-Hiding episode (joint Brain + Encoder + Bridge + Cerebellum)."""
        b, k, ts = spec_ids_list.shape
        # 1. Encode all K mounted specs via E_w
        aff_flat, m_flat, x_spec_flat = self.spec_encoder.encode_tokens(
            spec_ids_list.reshape(b * k, ts),
            self.brain.tok_emb,
            spec_pad_mask=spec_pad_mask.reshape(b * k, ts),
        )
        affs = aff_flat.view(b, k, self.d_brain)                   # [B, K, d_brain]
        m_all = m_flat.view(b, k, self.m_spec_slots, self.d_cer)   # [B, K, M, d_cer]
        x_spec_all = x_spec_flat.view(b, k, ts, self.d_cer)        # [B, K, Ts, d_cer]

        # 2. Brain reads mounted affordances + user context (0 syntax in context!)
        h_ctx, bud_loss, _ = self.brain.encode_hidden(ctx_ids, prefix_embeds=affs)
        batch_ar = torch.arange(b, device=ctx_ids.device)
        h_trig = h_ctx[batch_ar, trigger_pos]  # [B, d_brain]

        # 3. Pointer loss (decide NO_TOOL=0 vs plugin 1..K)
        ptr_logits = self.bridge.pointer_logits(h_trig.unsqueeze(1), affs).squeeze(1)  # [B, 1+K]
        ptr_loss = F.cross_entropy(ptr_logits, target_tool_idx)
        ptr_acc = (ptr_logits.argmax(dim=-1) == target_tool_idx).float().mean().detach()

        # 4. For examples where a tool is triggered (`target_tool_idx > 0`), run Latent Intent -> Cerebellum
        has_tool = target_tool_idx > 0
        if has_tool.any():
            sel_b = torch.nonzero(has_tool, as_tuple=False).squeeze(-1)
            tool_0idx = (target_tool_idx[sel_b] - 1).clamp_min(0)
            sel_m = m_all[sel_b, tool_0idx]                        # [Bs, M, d_cer]
            sel_sp_states = x_spec_all[sel_b, tool_0idx] if self.use_spec_copy_pointer else None
            sel_sp_ids = spec_ids_list[sel_b, tool_0idx] if self.use_spec_copy_pointer else None
            sel_sp_valid = (~spec_pad_mask[sel_b, tool_0idx]) if self.use_spec_copy_pointer else None
            sel_h_trig = h_trig[sel_b]
            sel_h_ctx = h_ctx[sel_b]
            sel_ctx_mask = ctx_valid_mask[sel_b]
            sel_ctx_ids = ctx_ids[sel_b]

            z_intent = self.bridge.emit_intent(sel_h_trig, sel_h_ctx, ctx_pad_mask=(~sel_ctx_mask))
            log_probs = self.cerebellum(
                action_in_ids=action_in_ids[sel_b],
                brain_tok_emb=self.brain.tok_emb,
                z_intent=z_intent,
                h_ctx=sel_h_ctx if self.use_h_ctx_in_cer else None,
                ctx_input_ids=sel_ctx_ids if self.use_h_ctx_in_cer else None,
                spec_mem=sel_m,
                ctx_valid_mask=sel_ctx_mask,
                spec_token_states=sel_sp_states,
                spec_input_ids=sel_sp_ids,
                spec_valid_mask=sel_sp_valid,
            )
            act_tgt = action_tgt_ids[sel_b]
            cer_loss = F.nll_loss(log_probs.reshape(-1, log_probs.size(-1)), act_tgt.reshape(-1), ignore_index=-100)
            valid_act = act_tgt != -100
            cer_acc = (log_probs.argmax(dim=-1)[valid_act] == act_tgt[valid_act]).float().mean().detach()
        else:
            cer_loss = h_ctx.sum() * 0.0
            cer_acc = h_ctx.new_ones(())

        return {
            "ptr_loss": ptr_loss,
            "cer_loss": cer_loss,
            "bud_loss": bud_loss,
            "ptr_acc": ptr_acc,
            "cer_acc": cer_acc,
        }
