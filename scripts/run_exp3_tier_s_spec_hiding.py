#!/usr/bin/env python3
"""EXP 3 — Tier-S (`88.0M`) Brain–Cerebellum Spec-Hiding, Copy-Pointer Ablation & 20 Unseen APIs.

Tests Gate 3 completely on RTX 5080:
  1. Trains `Tier-S` (`88.01M`: 75.18M Brain + 4.00M SpecEncoder/Bridge + 8.83M Cerebellum) jointly
     on 80% real SmolLM2 language tokens + 20% Spec-Hiding multi-API episodes (120 APIs, 30% permutation).
  2. Ablation 3A (`Z_intent` only vs `[M_p ; H_ctx ; Z_intent] + Copy-Pointer`) measuring exact
     verbatim copy fidelity on out-of-distribution numbers/strings/legal clauses.
  3. Test 3B on 20 STRICTLY HELD-OUT UNSEEN APIs:
       - Freeze 100% of Brain + SpecEncoder + Bridge + Base Cerebellum (verify exact SHA-256 + 0.000000 Brain loss delta!)
       - Evaluate Zero-Shot (`E_w(Spec)` alone, < 0.5 s)
       - Optimize ONLY the `0.95 MB` `CerebellumCartridge` (cached SFT + Oracle GRPO in ~30-45 s/API)
       - Measure Exact Oracle Pass Rate, Verbatim Copy Fidelity, and 0.000000 Brain Drift!
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from rsilab.config import ModelConfig
from rsilab.data.memmap import MemmapTokenDataset, MultiShardMemmapDataset
from rsilab.data.spec_hiding import (
    SpecHidingEpisode,
    SyntheticAPI,
    build_api_universes,
    sample_synthetic_episode,
)
from rsilab.engine.muon import MuonWithAuxAdam, partition_muon_params
from rsilab.models.brain_cerebellum import BrainCerebellumSystem, CerebellumCartridge

OUT_DIR = Path("runs/brain_cerebellum_v2/exp3_tier_s")
DATA_DIR = Path("data/kernel-ds-15b-smollm2")
TOK_DIR = DATA_DIR / "tokenizer"
VOCAB_SIZE = 49152
BOS_ACT_ID = 1  # <|im_start|> or bos token in SmolLM2 tokenizer
EOS_ID = 0


def make_tier_s_cfg(use_h_ctx: bool = True, use_copy_pointer: bool = True) -> ModelConfig:
    return ModelConfig(
        arch="brain_cerebellum_v2",
        vocab_size=VOCAB_SIZE,
        n_layer=8,
        n_head=9,
        n_kv_head=3,
        d_model=576,
        d_ff=1536,
        max_seq_len=1024,
        dropout=0.0,
        rope_theta=100000.0,
        tie_embeddings=True,
        qk_norm=True,
        extra={
            "trunk_layers": 8,
            "attn_every": 4,
            "cpu_blocks": 2,
            "num_loops": 3,
            "capacity_schedule": [1.0, 0.5, 0.25],
            "lora_rank": 8,
            "use_pkm": True,
            "pkm_tables": 1,
            "pkm_n_keys": 128,
            "pkm_k_dim": 64,
            "d_mem": 256,
            "pkm_heads": 4,
            "pkm_top_k": 16,
            "mtp_weight": 0.15,
            "budget_loss_weight": 0.05,
            "use_chunked_ce": True,
            "gradient_checkpointing": False,
            "d_cer": 384,
            "cer_layers": 4,
            "cer_heads": 6,
            "cer_kv_heads": 2,
            "cer_ff": 1024,
            "m_spec_slots": 64,
            "n_intent_slots": 12,
            "use_h_ctx_in_cer": use_h_ctx,
            "use_copy_pointer": use_copy_pointer,
        },
    )


def collate_episodes(
    tok: Any,
    episodes: list[SpecHidingEpisode],
    device: str = "cuda",
    max_ctx: int = 96,
    max_spec: int = 96,
    max_act: int = 72,
) -> dict[str, torch.Tensor]:
    b = len(episodes)
    k = len(episodes[0].specs)

    ctx_list = [tok.encode(ep.user_text, add_special_tokens=False)[:max_ctx] for ep in episodes]
    tc = max(4, max(len(c) for c in ctx_list))
    ctx_ids = torch.full((b, tc), EOS_ID, dtype=torch.long)
    ctx_mask = torch.zeros((b, tc), dtype=torch.bool)
    trig_pos = torch.zeros((b,), dtype=torch.long)
    for i, c in enumerate(ctx_list):
        ctx_ids[i, : len(c)] = torch.tensor(c, dtype=torch.long)
        ctx_mask[i, : len(c)] = True
        trig_pos[i] = max(0, len(c) - 1)

    spec_toks = [[tok.encode(s, add_special_tokens=False)[:max_spec] for s in ep.specs] for ep in episodes]
    ts = max(4, max(len(s) for row in spec_toks for s in row))
    spec_ids = torch.full((b, k, ts), EOS_ID, dtype=torch.long)
    spec_pad = torch.ones((b, k, ts), dtype=torch.bool)
    for i in range(b):
        for j in range(k):
            s = spec_toks[i][j]
            spec_ids[i, j, : len(s)] = torch.tensor(s, dtype=torch.long)
            spec_pad[i, j, : len(s)] = False

    tgt_tool = torch.tensor([ep.target_tool_idx for ep in episodes], dtype=torch.long)

    act_toks = [tok.encode(ep.target_action, add_special_tokens=False)[: max_act - 2] for ep in episodes]
    ta = max(4, max((len(a) + 1) for a in act_toks))
    act_in = torch.full((b, ta), EOS_ID, dtype=torch.long)
    act_tgt = torch.full((b, ta), -100, dtype=torch.long)
    for i, a in enumerate(act_toks):
        if episodes[i].target_tool_idx == 0:
            act_in[i, 0] = BOS_ACT_ID
            continue
        seq = [BOS_ACT_ID] + a + [EOS_ID]
        n = min(ta, len(seq) - 1)
        act_in[i, :n] = torch.tensor(seq[:n], dtype=torch.long)
        act_tgt[i, :n] = torch.tensor(seq[1 : n + 1], dtype=torch.long)

    return {
        "ctx_ids": ctx_ids.to(device),
        "ctx_mask": ctx_mask.to(device),
        "trig_pos": trig_pos.to(device),
        "spec_ids": spec_ids.to(device),
        "spec_pad": spec_pad.to(device),
        "tgt_tool": tgt_tool.to(device),
        "act_in": act_in.to(device),
        "act_tgt": act_tgt.to(device),
    }


@torch.no_grad()
def greedy_decode_cerebellum(
    sys_m: BrainCerebellumSystem,
    tok: Any,
    h_ctx: torch.Tensor,
    ctx_ids: torch.Tensor,
    ctx_mask: torch.Tensor,
    z_intent: torch.Tensor,
    *,
    spec_mem: torch.Tensor | None = None,
    cartridge: CerebellumCartridge | None = None,
    max_new: int = 72,
) -> list[str]:
    """Greedy autoregressive decode from the Universal Cerebellum (batch-capable, <15 ms!)."""
    b = z_intent.size(0)
    cur = torch.full((b, 1), BOS_ACT_ID, dtype=torch.long, device=z_intent.device)
    finished = torch.zeros((b,), dtype=torch.bool, device=z_intent.device)
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp = sys_m.cerebellum(
                action_in_ids=cur,
                brain_tok_emb=sys_m.brain.tok_emb,
                z_intent=z_intent,
                h_ctx=h_ctx if sys_m.use_h_ctx_in_cer else None,
                ctx_input_ids=ctx_ids if sys_m.use_h_ctx_in_cer else None,
                spec_mem=spec_mem,
                cartridge=cartridge,
                ctx_valid_mask=ctx_mask,
                last_only=True,
            )
        nxt = lp[:, -1, :].argmax(dim=-1)
        nxt = torch.where(finished, torch.full_like(nxt, EOS_ID), nxt)
        cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
        finished = finished | (nxt == EOS_ID)
        if finished.all():
            break

    outs = []
    for i in range(b):
        ids = cur[i, 1:].tolist()
        if EOS_ID in ids:
            ids = ids[: ids.index(EOS_ID)]
        outs.append(tok.decode(ids, skip_special_tokens=True))
    return outs


def sample_rollouts_cerebellum(
    sys_m: BrainCerebellumSystem,
    h_ctx: torch.Tensor,
    ctx_ids: torch.Tensor,
    ctx_mask: torch.Tensor,
    z_intent: torch.Tensor,
    cartridge: CerebellumCartridge,
    max_new: int = 64,
    temperature: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample action token rollouts for fast Oracle GRPO on the frozen-Brain Cerebellum."""
    b = z_intent.size(0)
    cur = torch.full((b, 1), BOS_ACT_ID, dtype=torch.long, device=z_intent.device)
    finished = torch.zeros((b,), dtype=torch.bool, device=z_intent.device)
    with torch.no_grad():
        for _ in range(max_new):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp = sys_m.cerebellum(
                    action_in_ids=cur,
                    brain_tok_emb=sys_m.brain.tok_emb,
                    z_intent=z_intent,
                    h_ctx=h_ctx if sys_m.use_h_ctx_in_cer else None,
                    ctx_input_ids=ctx_ids if sys_m.use_h_ctx_in_cer else None,
                    cartridge=cartridge,
                    ctx_valid_mask=ctx_mask,
                    last_only=True,
                )
            probs = (lp[:, -1, :] / temperature).softmax(dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
            nxt = torch.where(finished, torch.full_like(nxt, EOS_ID), nxt)
            cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
            finished = finished | (nxt == EOS_ID)
            if finished.all():
                break
    return cur[:, :-1], cur[:, 1:]


def train_tier_s_variant(
    label: str,
    use_h_ctx: bool,
    use_copy_pointer: bool,
    tok: Any,
    train_apis: list[SyntheticAPI],
    unseen_apis: list[SyntheticAPI],
    total_steps: int = 1200,
) -> dict[str, Any]:
    """Jointly pretrain Brain + SpecEncoder + Bridge + Cerebellum, then run 3A & 3B tests."""
    torch.manual_seed(42)
    rng = random.Random(42)
    cfg = make_tier_s_cfg(use_h_ctx=use_h_ctx, use_copy_pointer=use_copy_pointer)
    sys_m = BrainCerebellumSystem(cfg).cuda()
    n_tot = sum(p.numel() for p in sys_m.parameters())
    print(f"\n=== EXP 3 [{label}] params={n_tot/1e6:.2f}M | use_h_ctx={use_h_ctx} copy={use_copy_pointer} | steps={total_steps} ===", flush=True)

    train_shards = sorted((DATA_DIR / "stage1_foundation").glob("train_*.bin"))[:6]
    val_bin = DATA_DIR / "eval_by_domain" / "val_balanced.bin"
    lm_ds = MultiShardMemmapDataset(train_shards, seq_len=512, dtype="uint16", seed=42)
    val_ds = MemmapTokenDataset(val_bin, seq_len=512, dtype="uint16", deterministic_strided=True)
    lm_loader = torch.utils.data.DataLoader(lm_ds, batch_size=8, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=8, shuffle=False)
    lm_it = iter(lm_loader)

    groups = partition_muon_params(sys_m, lr=8e-4, muon_lr=2.5e-3, weight_decay=0.05, muon_momentum=0.95, betas=(0.9, 0.95), stochastic_rounding=True)
    opt = MuonWithAuxAdam(groups)
    warmup = max(40, total_steps // 12)

    t0 = time.perf_counter()
    sys_m.train()
    for step in range(1, total_steps + 1):
        scale = step / warmup if step <= warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
        for pg in opt.param_groups:
            pg["lr"] = (2.5e-3 if pg.get("use_muon") else 8e-4) * scale

        opt.zero_grad(set_to_none=True)

        # 1) Pure Brain LM batch (preserves general language/reasoning competence!)
        try:
            x_lm, y_lm = next(lm_it)
        except StopIteration:
            lm_it = iter(lm_loader)
            x_lm, y_lm = next(lm_it)
        x_lm, y_lm = x_lm.cuda(non_blocking=True), y_lm.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lm_out = sys_m.brain(x_lm, targets=y_lm)
            l_lm = lm_out.loss + (lm_out.aux_loss if lm_out.aux_loss is not None else 0.0)
        (0.5 * l_lm).backward()

        # 2) Spec-Hiding episode batch (120 APIs, 30% permutation, 25% NO_TOOL)
        eps = [sample_synthetic_episode(train_apis, rng, k_mounted=4, no_tool_prob=0.25, permute_prob=0.30) for _ in range(16)]
        batch = collate_episodes(tok, eps)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ep_out = sys_m.forward_spec_hiding_episode(
                batch["ctx_ids"], batch["ctx_mask"], batch["trig_pos"],
                batch["spec_ids"], batch["spec_pad"], batch["tgt_tool"],
                batch["act_in"], batch["act_tgt"],
            )
            l_ep = 0.5 * ep_out["ptr_loss"] + 1.0 * ep_out["cer_loss"] + 0.05 * ep_out["bud_loss"]
        l_ep.backward()

        torch.nn.utils.clip_grad_norm_(sys_m.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 200 == 0 or step == total_steps:
            dt = time.perf_counter() - t0
            print(
                f"  [{label}] st {step:4d}/{total_steps} | lm={float(lm_out.loss):.3f} | "
                f"ptr={float(ep_out['ptr_loss']):.3f} (acc={float(ep_out['ptr_acc'])*100:.1f}%) | "
                f"cer={float(ep_out['cer_loss']):.3f} (acc={float(ep_out['cer_acc'])*100:.1f}%) | {dt:.1f}s",
                flush=True,
            )

    train_s = time.perf_counter() - t0

    @torch.no_grad()
    def eval_brain_lm() -> float:
        sys_m.eval()
        tl, n = 0.0, 0
        for i, (xb, yb) in enumerate(val_loader):
            if i >= 24:
                break
            xb, yb = xb.cuda(), yb.cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tl += float(sys_m.brain(xb, targets=yb).loss.item())
            n += 1
        return tl / max(1, n)

    sys_m.eval()
    brain_sha_before = sys_m.brain.weights_sha256()
    brain_val_before = eval_brain_lm()

    # -----------------------------------------------------------------------
    # EVAL 3A: Held-out instances of TRAIN APIs (with brand-new random numbers & entities)
    # -----------------------------------------------------------------------
    eval_rng = random.Random(999)
    eval_eps = [sample_synthetic_episode(train_apis, eval_rng, k_mounted=4, no_tool_prob=0.25, permute_prob=0.0) for _ in range(128)]
    eb = collate_episodes(tok, eval_eps)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        b_n, k_n, ts_n = eb["spec_ids"].shape
        aff_f, m_f = sys_m.spec_encoder(eb["spec_ids"].reshape(b_n * k_n, ts_n), sys_m.brain.tok_emb, eb["spec_pad"].reshape(b_n * k_n, ts_n))
        affs = aff_f.view(b_n, k_n, -1)
        m_all = m_f.view(b_n, k_n, sys_m.m_spec_slots, -1)
        h_ctx, _, _ = sys_m.brain.encode_hidden(eb["ctx_ids"], prefix_embeds=affs)
        h_trig = h_ctx[torch.arange(b_n, device="cuda"), eb["trig_pos"]]
        ptr_preds = sys_m.bridge.pointer_logits(h_trig.unsqueeze(1), affs).squeeze(1).argmax(-1)
        ptr_acc_3a = float((ptr_preds == eb["tgt_tool"]).float().mean().item())
        no_tool_m = eb["tgt_tool"] == 0
        no_tool_acc = float((ptr_preds[no_tool_m] == 0).float().mean().item()) if no_tool_m.any() else 1.0

        tool_idx_m = torch.nonzero(eb["tgt_tool"] > 0, as_tuple=False).squeeze(-1)
        sel_m = m_all[tool_idx_m, eb["tgt_tool"][tool_idx_m] - 1]
        z_int = sys_m.bridge.emit_intent(h_trig[tool_idx_m], h_ctx[tool_idx_m], (~eb["ctx_mask"][tool_idx_m]))
        preds_3a = greedy_decode_cerebellum(
            sys_m, tok, h_ctx[tool_idx_m], eb["ctx_ids"][tool_idx_m], eb["ctx_mask"][tool_idx_m], z_int, spec_mem=sel_m
        )
    exact_3a, copy_3a = 0, 0
    for pred_s, idx_t in zip(preds_3a, tool_idx_m.tolist()):
        ep = eval_eps[idx_t]
        exact_3a += int(pred_s.strip() == ep.target_action.strip())
        copy_3a += int(all(ent in pred_s for ent in ep.expected_entities))
    n_t3a = max(1, len(preds_3a))

    # -----------------------------------------------------------------------
    # EVAL 3B: 20 STRICTLY UNSEEN SYNTHETIC APIs — Zero-Shot vs 0.95 MB Cartridge SFT + Oracle GRPO!
    # -----------------------------------------------------------------------
    sys_m.freeze_brain_and_base_cerebellum()
    zs_exact, zs_copy, zs_ptr = 0, 0, 0
    ft_exact, ft_copy = 0, 0
    tot_eval_unseen = 0
    compile_times_s: list[float] = []
    cart_size_mb = 0.0

    for api in unseen_apis:
        api_rng = random.Random(int(hashlib.md5(api.api_id.encode()).hexdigest()[:8], 16))
        # 24 train + 12 holdout episodes per UNSEEN API
        tr_eps = [sample_synthetic_episode(unseen_apis, api_rng, k_mounted=4, no_tool_prob=0.0, permute_prob=0.0, force_api=api) for _ in range(24)]
        te_eps = [sample_synthetic_episode(unseen_apis, api_rng, k_mounted=4, no_tool_prob=0.0, permute_prob=0.0, force_api=api) for _ in range(12)]

        # Step 1: Zero-Shot compilation (< 0.5 s) via E_w(Spec)
        t_c0 = time.perf_counter()
        sp_ids = torch.tensor([tok.encode(api.render_spec(), add_special_tokens=False)[:96]], device="cuda", dtype=torch.long)
        cart = sys_m.compile_spec_zeroshot(sp_ids, rank=12).cuda()
        cart_size_mb = cart.size_bytes_bf16() / 1e6

        # Cache frozen Brain hidden states (NO backprop through Brain!)
        te_b = collate_episodes(tok, te_eps)
        tr_b = collate_episodes(tok, tr_eps)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Test batch
            bn, kn, tsn = te_b["spec_ids"].shape
            aff_te, _ = sys_m.spec_encoder(te_b["spec_ids"].reshape(bn * kn, tsn), sys_m.brain.tok_emb, te_b["spec_pad"].reshape(bn * kn, tsn))
            aff_te = aff_te.view(bn, kn, -1)
            h_te, _, _ = sys_m.brain.encode_hidden(te_b["ctx_ids"], prefix_embeds=aff_te)
            htrig_te = h_te[torch.arange(bn, device="cuda"), te_b["trig_pos"]]
            p_te = sys_m.bridge.pointer_logits(htrig_te.unsqueeze(1), aff_te).squeeze(1).argmax(-1)
            zs_ptr += int((p_te == te_b["tgt_tool"]).sum().item())
            z_te = sys_m.bridge.emit_intent(htrig_te, h_te, (~te_b["ctx_mask"]))

            # Zero-shot predictions on 12 unseen-API holdouts
            zs_preds = greedy_decode_cerebellum(sys_m, tok, h_te, te_b["ctx_ids"], te_b["ctx_mask"], z_te, cartridge=cart)

            # Train batch cached Brain latents (1 single no_grad forward!)
            bn_tr, kn_tr, tsn_tr = tr_b["spec_ids"].shape
            aff_tr, _ = sys_m.spec_encoder(tr_b["spec_ids"].reshape(bn_tr * kn_tr, tsn_tr), sys_m.brain.tok_emb, tr_b["spec_pad"].reshape(bn_tr * kn_tr, tsn_tr))
            aff_tr = aff_tr.view(bn_tr, kn_tr, -1)
            h_tr, _, _ = sys_m.brain.encode_hidden(tr_b["ctx_ids"], prefix_embeds=aff_tr)
            htrig_tr = h_tr[torch.arange(bn_tr, device="cuda"), tr_b["trig_pos"]]
            z_tr = sys_m.bridge.emit_intent(htrig_tr, h_tr, (~tr_b["ctx_mask"]))

        for ps, ep in zip(zs_preds, te_eps):
            ok_e, ok_c = api.verify(ps, ep.expected_entities[0], ep.expected_entities[1], ep.expected_entities[2])
            zs_exact += int(ok_e)
            zs_copy += int(ok_c)
            tot_eval_unseen += 1

        # Step 2: Fast Cartridge-Only SFT (45 steps) + Oracle GRPO (15 steps) — ONLY 0.95 MB cart trained!
        c_opt = torch.optim.AdamW(cart.parameters(), lr=3e-3, weight_decay=0.01)
        cart.train()
        for _st in range(45):
            c_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp = sys_m.cerebellum(
                    action_in_ids=tr_b["act_in"],
                    brain_tok_emb=sys_m.brain.tok_emb,
                    z_intent=z_tr,
                    h_ctx=h_tr if sys_m.use_h_ctx_in_cer else None,
                    ctx_input_ids=tr_b["ctx_ids"] if sys_m.use_h_ctx_in_cer else None,
                    cartridge=cart,
                    ctx_valid_mask=tr_b["ctx_mask"],
                )
                loss_c = F.nll_loss(lp.reshape(-1, lp.size(-1)), tr_b["act_tgt"].reshape(-1), ignore_index=-100)
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
            c_opt.step()

        # Fast Oracle GRPO (G=4 rollouts per prompt on subset of 8 train prompts, 12 steps!)
        for _gstep in range(12):
            sub_idx = torch.randperm(len(tr_eps), device="cuda")[:6]
            g_rep = 4
            h_rep = h_tr[sub_idx].repeat_interleave(g_rep, dim=0)
            cid_rep = tr_b["ctx_ids"][sub_idx].repeat_interleave(g_rep, dim=0)
            cm_rep = tr_b["ctx_mask"][sub_idx].repeat_interleave(g_rep, dim=0)
            z_rep = z_tr[sub_idx].repeat_interleave(g_rep, dim=0)
            r_in, r_tgt = sample_rollouts_cerebellum(sys_m, h_rep, cid_rep, cm_rep, z_rep, cart, max_new=56, temperature=0.6)

            rewards = []
            for ri, si in enumerate(sub_idx.tolist()):
                ep = tr_eps[si]
                for gi in range(g_rep):
                    ids = r_tgt[ri * g_rep + gi].tolist()
                    if EOS_ID in ids:
                        ids = ids[: ids.index(EOS_ID)]
                    txt = tok.decode(ids, skip_special_tokens=True)
                    ok_e, ok_c = api.verify(txt, ep.expected_entities[0], ep.expected_entities[1], ep.expected_entities[2])
                    rewards.append(1.0 * float(ok_e) + 0.5 * float(ok_c))
            r_t = torch.tensor(rewards, device="cuda", dtype=torch.float32).view(len(sub_idx), g_rep)
            adv = ((r_t - r_t.mean(dim=1, keepdim=True)) / (r_t.std(dim=1, keepdim=True) + 1e-4)).reshape(-1)
            if adv.abs().max().item() < 1e-3:
                continue

            c_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp_g = sys_m.cerebellum(
                    action_in_ids=r_in,
                    brain_tok_emb=sys_m.brain.tok_emb,
                    z_intent=z_rep,
                    h_ctx=h_rep if sys_m.use_h_ctx_in_cer else None,
                    ctx_input_ids=cid_rep if sys_m.use_h_ctx_in_cer else None,
                    cartridge=cart,
                    ctx_valid_mask=cm_rep,
                )
            tok_lp = lp_g.gather(-1, r_tgt.unsqueeze(-1)).squeeze(-1)
            # Keep tokens up to and including the first EOS_ID; mask padding after first EOS
            seen_eos = (r_in == EOS_ID).cumsum(dim=-1) > 0
            non_pad = (~seen_eos).float()
            seq_lp = (tok_lp * non_pad).sum(dim=-1) / non_pad.sum(dim=-1).clamp_min(1.0)
            grpo_loss = -(adv.detach() * seq_lp).mean()
            grpo_loss.backward()
            torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
            c_opt.step()

        compile_times_s.append(time.perf_counter() - t_c0)
        cart.eval()
        ft_preds = greedy_decode_cerebellum(sys_m, tok, h_te, te_b["ctx_ids"], te_b["ctx_mask"], z_te, cartridge=cart)
        for ps, ep in zip(ft_preds, te_eps):
            ok_e, ok_c = api.verify(ps, ep.expected_entities[0], ep.expected_entities[1], ep.expected_entities[2])
            ft_exact += int(ok_e)
            ft_copy += int(ok_c)

    brain_sha_after = sys_m.brain.weights_sha256()
    brain_val_after = eval_brain_lm()

    report = {
        "label": label,
        "use_h_ctx_in_cer": use_h_ctx,
        "use_copy_pointer": use_copy_pointer,
        "params_M": round(n_tot / 1e6, 2),
        "train_s": round(train_s, 1),
        "brain_val_loss_before": round(brain_val_before, 6),
        "brain_val_loss_after": round(brain_val_after, 6),
        "brain_val_loss_delta": round(abs(brain_val_after - brain_val_before), 6),
        "brain_sha256_bit_exact": (brain_sha_before == brain_sha_after),
        "eval_3a_seen_apis_new_entities": {
            "pointer_acc_pct": round(100.0 * ptr_acc_3a, 2),
            "no_tool_reject_pct": round(100.0 * no_tool_acc, 2),
            "exact_oracle_pct": round(100.0 * exact_3a / n_t3a, 2),
            "verbatim_copy_pct": round(100.0 * copy_3a / n_t3a, 2),
        },
        "eval_3b_20_unseen_apis": {
            "cartridge_size_mb": round(cart_size_mb, 2),
            "avg_compile_sft_grpo_s": round(sum(compile_times_s) / max(1, len(compile_times_s)), 2),
            "zeroshot_pointer_pct": round(100.0 * zs_ptr / max(1, tot_eval_unseen), 2),
            "zeroshot_exact_pct": round(100.0 * zs_exact / max(1, tot_eval_unseen), 2),
            "zeroshot_copy_pct": round(100.0 * zs_copy / max(1, tot_eval_unseen), 2),
            "cartridge_exact_pct": round(100.0 * ft_exact / max(1, tot_eval_unseen), 2),
            "cartridge_copy_pct": round(100.0 * ft_copy / max(1, tot_eval_unseen), 2),
        },
    }
    print(f"SUMMARY [{label}]: {json.dumps(report, indent=2)}", flush=True)
    if use_h_ctx and use_copy_pointer:
        torch.save({"cfg": cfg.__dict__, "state_dict": sys_m.state_dict()}, OUT_DIR / "tier_s_full_copy.pt")
    del sys_m, opt
    torch.cuda.empty_cache()
    return report


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR))
    train_apis, unseen_apis = build_api_universes()

    # Ablation 3A + 3B: Z_intent ONLY vs [M_p ; H_ctx ; Z_intent] + Copy-Pointer!
    r_z_only = train_tier_s_variant("3A_z_intent_only", use_h_ctx=False, use_copy_pointer=False, tok=tok, train_apis=train_apis, unseen_apis=unseen_apis, total_steps=900)
    r_full = train_tier_s_variant("3A_full_hctx_copy", use_h_ctx=True, use_copy_pointer=True, tok=tok, train_apis=train_apis, unseen_apis=unseen_apis, total_steps=1100)

    gate3_pass = (
        r_full["brain_sha256_bit_exact"]
        and r_full["brain_val_loss_delta"] < 1e-5
        and r_full["eval_3b_20_unseen_apis"]["cartridge_copy_pct"] >= 95.0
        and r_full["eval_3b_20_unseen_apis"]["cartridge_exact_pct"] >= 90.0
    )
    out = {"gate3_passed": gate3_pass, "ablation_z_only": r_z_only, "full_hctx_copy": r_full}
    (OUT_DIR / "exp3_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== EXP 3 COMPLETE | GATE 3 PASSED = {gate3_pass} ===", flush=True)


if __name__ == "__main__":
    main()
