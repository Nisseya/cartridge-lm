"""Unit tests for Cartridge-LM v2 (`BrainV2` + `BrainCerebellumSystem` + `CerebellumCartridge`).

Verifies:
  1. Strict causal parity (prefix truncation invariance: token t output NEVER depends on tokens > t,
     fixing v1's non-causal topk Cross-MoD bug!).
  2. Exact 0.000000 Brain SHA-256 & logit invariance when Cerebellum Cartridges are compiled/swapped.
  3. End-to-end differentiable forward + backward on Spec-Hiding episode (Brain + SpecEncoder + Copy-Pointer).
"""

from __future__ import annotations

import unittest

import torch

from rsilab.config import ModelConfig
from rsilab.models import build_model
from rsilab.models.brain_cerebellum import (
    SPAN_DONE_ID,
    SPAN_OPEN_ID,
    BrainCerebellumSystem,
    BrainV2,
)


def _tiny_cfg(arch: str = "brain_cerebellum_v2") -> ModelConfig:
    return ModelConfig(
        arch=arch,
        vocab_size=512,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        d_model=128,
        d_ff=320,
        max_seq_len=128,
        dropout=0.0,
        tie_embeddings=True,
        extra={
            "trunk_layers": 4,
            "attn_every": 2,
            "cpu_blocks": 2,
            "num_loops": 3,
            "capacity_schedule": [1.0, 0.5, 0.25],
            "lora_rank": 8,
            "use_pkm": True,
            "pkm_tables": 1,
            "pkm_n_keys": 16,
            "pkm_k_dim": 32,
            "d_mem": 64,
            "pkm_heads": 2,
            "pkm_top_k": 4,
            "d_cer": 96,
            "cer_layers": 2,
            "cer_heads": 4,
            "cer_kv_heads": 2,
            "cer_ff": 256,
            "m_spec_slots": 8,
            "n_intent_slots": 4,
        },
    )


class TestBrainCerebellumV2(unittest.TestCase):
    def test_strict_causality_prefix_invariance(self) -> None:
        """Proves BrainV2 has ZERO future leakage (unlike v1 topk Cross-MoD)."""
        torch.manual_seed(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model: BrainV2 = build_model(_tiny_cfg("cartridge_brain_v2")).to(device).eval()  # type: ignore[assignment]
        # Give routers non-zero weights so loop2/loop3 gates vary across tokens!
        with torch.no_grad():
            for r in model.reasoning_cpu.routers:
                r.weight.normal_(0.0, 0.5)

        x_full = torch.randint(1, 500, (1, 32), device=device)
        x_alt = x_full.clone()
        x_alt[:, 16:] = torch.randint(1, 500, (1, 16), device=device)

        with torch.no_grad():
            out_full = model(x_full).logits[:, :16]
            out_alt = model(x_alt).logits[:, :16]
            out_pref = model(x_full[:, :16]).logits

        diff_future = float((out_full - out_alt).abs().max().item())
        diff_trunc = float((out_full - out_pref).abs().max().item())
        self.assertLess(diff_future, 1e-4, f"Future leakage detected! max_diff={diff_future}")
        self.assertLess(diff_trunc, 1e-4, f"Prefix vs full mismatch! max_diff={diff_trunc}")

    def test_spec_hiding_grad_flow_and_zero_brain_forgetting(self) -> None:
        torch.manual_seed(1)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sys_m: BrainCerebellumSystem = build_model(_tiny_cfg("brain_cerebellum_v2")).to(device)  # type: ignore[assignment]
        sys_m.train()

        b, k, tc, ts, ta = 2, 3, 24, 16, 12
        ctx_ids = torch.randint(1, 500, (b, tc), device=device)
        ctx_mask = torch.ones((b, tc), dtype=torch.bool, device=device)
        trig = torch.tensor([20, 22], device=device)
        specs = torch.randint(1, 500, (b, k, ts), device=device)
        spec_pad = torch.zeros((b, k, ts), dtype=torch.bool, device=device)
        tgt_tool = torch.tensor([2, 0], device=device)  # sample 0 calls tool 2, sample 1 NO_TOOL
        act_in = torch.randint(1, 500, (b, ta), device=device)
        act_tgt = torch.randint(1, 500, (b, ta), device=device)

        out = sys_m.forward_spec_hiding_episode(ctx_ids, ctx_mask, trig, specs, spec_pad, tgt_tool, act_in, act_tgt)
        loss = out["ptr_loss"] + out["cer_loss"] + 0.05 * out["bud_loss"]
        loss.backward()
        self.assertIsNotNone(sys_m.spec_encoder.pool_q.grad)
        self.assertIsNotNone(sys_m.bridge.intent_queries.grad)
        self.assertIsNotNone(sys_m.cerebellum.copy_gate.weight.grad)

        # Now freeze Brain + Base Cerebellum, compile & train ONLY a 1-MCP Cartridge -> verify 0.000000 Brain drift!
        sys_m.eval()
        sha_before = sys_m.brain.weights_sha256()
        with torch.no_grad():
            probe_logits_before = sys_m.brain(ctx_ids).logits.clone()

        sys_m.freeze_brain_and_base_cerebellum()
        cart = sys_m.compile_spec_zeroshot(specs[0:1, 0], rank=8).to(device)
        opt = torch.optim.AdamW(cart.parameters(), lr=1e-2)
        with torch.no_grad():
            h_ctx, _, _ = sys_m.brain.encode_hidden(ctx_ids[:1])
            z_int = sys_m.bridge.emit_intent(h_ctx[:, -1], h_ctx)
        for _ in range(3):
            opt.zero_grad()
            lp = sys_m.cerebellum(
                action_in_ids=act_in[:1],
                brain_tok_emb=sys_m.brain.tok_emb,
                z_intent=z_int,
                h_ctx=h_ctx,
                ctx_input_ids=ctx_ids[:1],
                cartridge=cart,
            )
            l_c = torch.nn.functional.nll_loss(lp.reshape(-1, lp.size(-1)), act_tgt[:1].reshape(-1))
            l_c.backward()
            opt.step()

        sha_after = sys_m.brain.weights_sha256()
        with torch.no_grad():
            probe_logits_after = sys_m.brain(ctx_ids).logits
        self.assertEqual(sha_before, sha_after)
        self.assertLess(float((probe_logits_before - probe_logits_after).abs().max().item()), 1e-5)

    def test_v23_hybrid_span_pointer_exact_extraction(self) -> None:
        """Proves v2.3 Cartridge learns exact O(1) `(start, end)` extraction on unseen random spans with 0 Brain drift."""
        torch.manual_seed(42)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sys_m: BrainCerebellumSystem = build_model(_tiny_cfg("brain_cerebellum_v2")).to(device).eval()  # type: ignore[assignment]
        sys_m.freeze_brain_and_base_cerebellum()
        sha_before = sys_m.brain.weights_sha256()

        spec_ids = torch.randint(20, 480, (1, 16), device=device)
        cart = sys_m.compile_spec_zeroshot(spec_ids, rank=16).to(device)
        opt = torch.optim.AdamW(cart.parameters(), lr=8e-3)

        # Build 24 synthetic episodes where an arbitrary random-length unseen block sits between fence tokens `500` and `501`!
        OPEN_FENCE, CLOSE_FENCE = 500, 501
        BOS_T, PREFIX_A, SUFFIX_B, EOS_T = 1, 40, 41, 0
        b_sz, t_ctx = 40, 64
        ctx = torch.randint(50, 490, (b_sz, t_ctx), device=device)
        s_gt = torch.zeros((b_sz,), dtype=torch.long, device=device)
        e_gt = torch.zeros((b_sz,), dtype=torch.long, device=device)
        for i in range(b_sz):
            st = int(torch.randint(6, 20, (1,)).item())
            en = int(torch.randint(st + 12, 54, (1,)).item())
            ctx[i, st - 1] = OPEN_FENCE
            ctx[i, en + 1] = CLOSE_FENCE
            s_gt[i] = st
            e_gt[i] = en
        ctx_mask = torch.ones((b_sz, t_ctx), dtype=torch.bool, device=device)

        with torch.no_grad():
            h_ctx, _, _ = sys_m.brain.encode_hidden(ctx)
            z_int = sys_m.bridge.emit_intent(h_ctx[:, -1], h_ctx)

        # Target action sequence: `[BOS_T, PREFIX_A, SPAN_OPEN_ID, SPAN_DONE_ID] -> [PREFIX_A, SPAN_OPEN_ID, SUFFIX_B, EOS_T]`
        # Wait: when decoder emits `SPAN_OPEN_ID` at step 1, input at step 2 is `SPAN_DONE_ID` (with `e_gt`), emitting `SUFFIX_B`, then `EOS_T`!
        act_in = torch.tensor([[BOS_T, PREFIX_A, SPAN_DONE_ID, SUFFIX_B]] * b_sz, device=device, dtype=torch.long)
        act_tgt = torch.tensor([[PREFIX_A, SPAN_OPEN_ID, SUFFIX_B, EOS_T]] * b_sz, device=device, dtype=torch.long)
        done_e = torch.full_like(act_in, -1)
        done_e[:, 2] = e_gt

        cart.train()
        for _ in range(140):
            opt.zero_grad()
            lp, x_hid = sys_m.cerebellum(
                action_in_ids=act_in,
                brain_tok_emb=sys_m.brain.tok_emb,
                z_intent=z_int,
                h_ctx=h_ctx,
                ctx_input_ids=ctx,
                cartridge=cart,
                ctx_valid_mask=ctx_mask,
                span_done_end_idx=done_e,
                return_hidden=True,
            )
            tok_loss = torch.nn.functional.nll_loss(lp.reshape(-1, lp.size(-1)), act_tgt.reshape(-1))
            st_logits, en_logits, _ = sys_m.cerebellum.predict_span_logits(
                x_span=x_hid[:, 1, :],
                h_ctx=h_ctx,
                ctx_input_ids=ctx,
                brain_tok_emb=sys_m.brain.tok_emb,
                ctx_valid_mask=ctx_mask,
                cartridge=cart,
                start_idx_override=s_gt,
            )
            sp_loss = torch.nn.functional.cross_entropy(st_logits, s_gt) + torch.nn.functional.cross_entropy(en_logits, e_gt)
            (tok_loss + sp_loss).backward()
            opt.step()

        # Test on 8 BRAND-NEW UNSEEN long random spans (never seen during training!)
        cart.eval()
        te_ctx = torch.randint(50, 490, (8, t_ctx), device=device)
        te_s = torch.tensor([5, 11, 14, 8, 17, 9, 12, 6], device=device)
        te_e = torch.tensor([48, 55, 39, 58, 51, 44, 57, 60], device=device)
        for i in range(8):
            te_ctx[i, int(te_s[i]) - 1] = OPEN_FENCE
            te_ctx[i, int(te_e[i]) + 1] = CLOSE_FENCE
        te_mask = torch.ones((8, t_ctx), dtype=torch.bool, device=device)
        with torch.no_grad():
            th_ctx, _, _ = sys_m.brain.encode_hidden(te_ctx)
            tz_int = sys_m.bridge.emit_intent(th_ctx[:, -1], th_ctx)
            # Step 0: BOS -> PREFIX_A; Step 1: [BOS, PREFIX_A] -> SPAN_OPEN_ID + (s*, e*)!
            lp1, xh1 = sys_m.cerebellum(
                action_in_ids=torch.tensor([[BOS_T, PREFIX_A]] * 8, device=device),
                brain_tok_emb=sys_m.brain.tok_emb,
                z_intent=tz_int,
                h_ctx=th_ctx,
                ctx_input_ids=te_ctx,
                cartridge=cart,
                ctx_valid_mask=te_mask,
                last_only=True,
                return_hidden=True,
            )
            pred_tok1 = lp1[:, -1].argmax(-1)
            stl, enl, s_pred = sys_m.cerebellum.predict_span_logits(
                x_span=xh1[:, 0, :],
                h_ctx=th_ctx,
                ctx_input_ids=te_ctx,
                brain_tok_emb=sys_m.brain.tok_emb,
                ctx_valid_mask=te_mask,
                cartridge=cart,
                start_idx_override=None,
            )
            e_pred = enl.argmax(-1)

        self.assertTrue(bool((pred_tok1 == SPAN_OPEN_ID).all().item()), f"Expected SPAN_OPEN_ID={SPAN_OPEN_ID}, got {pred_tok1}")
        self.assertTrue(bool((s_pred == te_s).all().item()), f"Start mismatch: {s_pred} vs {te_s}")
        self.assertTrue(bool((e_pred == te_e).all().item()), f"End mismatch: {e_pred} vs {te_e}")
        self.assertEqual(sha_before, sys_m.brain.weights_sha256())

    def test_v24_multispan_all_argument_extraction(self) -> None:
        """Proves v2.4 extracts 3 consecutive `<SPAN>` arguments (2 short entities + 1 long code block) with distractors."""
        torch.manual_seed(123)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sys_m: BrainCerebellumSystem = build_model(_tiny_cfg("brain_cerebellum_v2")).to(device).eval()  # type: ignore[assignment]
        sys_m.freeze_brain_and_base_cerebellum()

        spec_ids = torch.randint(20, 480, (1, 16), device=device)
        cart = sys_m.compile_spec_zeroshot(spec_ids, rank=16).to(device)
        opt = torch.optim.AdamW(cart.optimizer_param_groups(lr_lora=8e-3, lr_mem=1.5e-3))

        # Distinct context markers: PATH=`[492..493]`, FN=`[494..493]`, CODE=`[500..501]`, plus distractor `493` inside code!
        P_PRE, F_PRE, TICK_CLOSE = 492, 494, 493
        C_OPEN, C_CLOSE = 500, 501
        BOS_T, SEG0, SEG1, SEG2, SEG3, EOS_T = 1, 40, 41, 42, 43, 0

        def _make_batch(n_b: int, seed_o: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            g = torch.Generator(device=device).manual_seed(seed_o)
            c = torch.randint(50, 485, (n_b, 84), generator=g, device=device)
            s_all = torch.zeros((n_b, 3), dtype=torch.long, device=device)
            e_all = torch.zeros((n_b, 3), dtype=torch.long, device=device)
            for bi in range(n_b):
                s1 = int(torch.randint(3, 10, (1,), generator=g, device=device).item())
                e1 = s1 + int(torch.randint(1, 5, (1,), generator=g, device=device).item())
                s2 = e1 + int(torch.randint(3, 9, (1,), generator=g, device=device).item())
                e2 = s2 + int(torch.randint(1, 5, (1,), generator=g, device=device).item())
                s3 = e2 + int(torch.randint(3, 9, (1,), generator=g, device=device).item())
                e3 = int(torch.randint(max(s3 + 20, 56), 80, (1,), generator=g, device=device).item())
                c[bi, s1 - 1] = P_PRE
                c[bi, e1 + 1] = TICK_CLOSE
                c[bi, s2 - 1] = F_PRE
                c[bi, e2 + 1] = TICK_CLOSE
                c[bi, s3 - 1] = C_OPEN
                c[bi, e3 + 1] = C_CLOSE
                # Inject distractor backtick delimiters deep inside the code block `[s3..e3]`!
                c[bi, s3 + 8] = TICK_CLOSE
                c[bi, s3 + 16] = TICK_CLOSE
                s_all[bi] = torch.tensor([s1, s2, s3], device=device)
                e_all[bi] = torch.tensor([e1, e2, e3], device=device)
            return c, s_all, e_all

        sp_pos = [1, 3, 5]
        cart.train()
        for step_i in range(1, 161):
            tr_ctx, tr_s, tr_e = _make_batch(24, 900 + step_i)
            tr_mask = torch.ones_like(tr_ctx, dtype=torch.bool)
            with torch.no_grad():
                h_ctx, _, _ = sys_m.brain.encode_hidden(tr_ctx)
                z_int = sys_m.bridge.emit_intent(h_ctx[:, -1], h_ctx)
            act_in = torch.tensor([[BOS_T, SEG0, SPAN_DONE_ID, SEG1, SPAN_DONE_ID, SEG2, SPAN_DONE_ID, SEG3]] * 24, device=device)
            act_tg = torch.tensor([[SEG0, SPAN_OPEN_ID, SEG1, SPAN_OPEN_ID, SEG2, SPAN_OPEN_ID, SEG3, EOS_T]] * 24, device=device)
            done_e = torch.full_like(act_in, -1)
            done_e[:, 2] = tr_e[:, 0]
            done_e[:, 4] = tr_e[:, 1]
            done_e[:, 6] = tr_e[:, 2]

            opt.zero_grad()
            lp, x_hid = sys_m.cerebellum(
                action_in_ids=act_in,
                brain_tok_emb=sys_m.brain.tok_emb,
                z_intent=z_int,
                h_ctx=h_ctx,
                ctx_input_ids=tr_ctx,
                cartridge=cart,
                ctx_valid_mask=tr_mask,
                span_done_end_idx=done_e,
                return_hidden=True,
            )
            loss = torch.nn.functional.nll_loss(lp.reshape(-1, lp.size(-1)), act_tg.reshape(-1))
            for k_s, pos_k in enumerate(sp_pos):
                ord_k = torch.full((24,), k_s, dtype=torch.long, device=device)
                stl, enl, _ = sys_m.cerebellum.predict_span_logits(
                    x_span=x_hid[:, pos_k, :],
                    h_ctx=h_ctx,
                    ctx_input_ids=tr_ctx,
                    brain_tok_emb=sys_m.brain.tok_emb,
                    ctx_valid_mask=tr_mask,
                    cartridge=cart,
                    start_idx_override=tr_s[:, k_s],
                    span_ord=ord_k,
                )
                loss = loss + torch.nn.functional.cross_entropy(stl, tr_s[:, k_s]) + torch.nn.functional.cross_entropy(enl, tr_e[:, k_s])
            loss.backward()
            opt.step()

        # Autoregressive greedy verification on 8 unseen episodes with distractor backticks inside code
        cart.eval()
        te_ctx, te_s, te_e = _make_batch(8, 2048)
        te_mask = torch.ones_like(te_ctx, dtype=torch.bool)
        with torch.no_grad():
            th, _, _ = sys_m.brain.encode_hidden(te_ctx)
            tz = sys_m.bridge.emit_intent(th[:, -1], th)
            cur = torch.full((8, 1), BOS_T, dtype=torch.long, device=device)
            de = torch.full((8, 1), -1, dtype=torch.long, device=device)
            pred_s = torch.full((8, 3), -1, dtype=torch.long, device=device)
            pred_e = torch.full((8, 3), -1, dtype=torch.long, device=device)
            for _ in range(8):
                lp1, xh1 = sys_m.cerebellum(
                    action_in_ids=cur,
                    brain_tok_emb=sys_m.brain.tok_emb,
                    z_intent=tz,
                    h_ctx=th,
                    ctx_input_ids=te_ctx,
                    cartridge=cart,
                    ctx_valid_mask=te_mask,
                    last_only=True,
                    span_done_end_idx=de,
                    return_hidden=True,
                )
                nxt = lp1[:, -1].argmax(-1)
                nde = torch.full((8, 1), -1, dtype=torch.long, device=device)
                is_sp = nxt == SPAN_OPEN_ID
                if bool(is_sp.any().item()):
                    sp_i = torch.nonzero(is_sp, as_tuple=False).squeeze(-1)
                    ord_c = (cur[sp_i] == SPAN_DONE_ID).long().sum(dim=-1)
                    _, enl1, sp1 = sys_m.cerebellum.predict_span_logits(
                        x_span=xh1[sp_i, 0, :],
                        h_ctx=th[sp_i],
                        ctx_input_ids=te_ctx[sp_i],
                        brain_tok_emb=sys_m.brain.tok_emb,
                        ctx_valid_mask=te_mask[sp_i],
                        cartridge=cart,
                        start_idx_override=None,
                        span_ord=ord_c,
                    )
                    ep1 = enl1.argmax(-1)
                    for ki, bi_v in enumerate(sp_i.tolist()):
                        oi = int(ord_c[ki].item())
                        if oi < 3:
                            pred_s[bi_v, oi] = sp1[ki]
                            pred_e[bi_v, oi] = ep1[ki]
                    nxt[sp_i] = SPAN_DONE_ID
                    nde[sp_i, 0] = ep1
                cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
                de = torch.cat([de, nde], dim=1)

        self.assertTrue(bool((pred_s == te_s).all().item()), f"Multi-span start mismatch: {pred_s} vs {te_s}")
        self.assertTrue(bool((pred_e == te_e).all().item()), f"Multi-span end mismatch: {pred_e} vs {te_e}")

    def test_v24_dynamic_ntk_rope_parity_and_4k_scaling(self) -> None:
        """Proves Dynamic NTK RoPE preserves exact <=base_len parity and scales cleanly to 4,096+ tokens."""
        from rsilab.models.layers import RotaryEmbedding

        r_base = RotaryEmbedding(head_dim=64, max_seq_len=1088, theta=100000.0, ntk_base_seq_len=None)
        r_ntk = RotaryEmbedding(head_dim=64, max_seq_len=1088, theta=100000.0, ntk_base_seq_len=1024)

        c0, s0 = r_base(512, torch.float32)
        c1, s1 = r_ntk(512, torch.float32)
        self.assertEqual(float((c0 - c1).abs().max().item()), 0.0)
        self.assertEqual(float((s0 - s1).abs().max().item()), 0.0)

        c4k, s4k = r_ntk(4096, torch.bfloat16)
        self.assertEqual(tuple(c4k.shape), (1, 1, 4096, 64))
        self.assertFalse(bool(torch.isnan(c4k).any().item() or torch.isnan(s4k).any().item()))


if __name__ == "__main__":
    unittest.main()
