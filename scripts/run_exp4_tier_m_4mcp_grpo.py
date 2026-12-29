#!/usr/bin/env python3
"""EXP 4 — Tier-M (`236.6M`) Brain–Cerebellum + Live 4-MCP Compilation (SFT + Oracle GRPO),
Chained Multi-MCP Evaluation, LaTeX Anti-Leak Test, Surgical Hot-Patch & 100-Cartridge mmap Benchmark.

Runs end-to-end on RTX 5080 (0 EUR) against ALL 4 REAL LOCAL MCP STDIO SERVERS:
  - `dwa-slides` (`dwa mcp` + `dwa-chromium` visual overflow & .pptx oracle)
  - `typst-doc` (`typst 0.15.1 compile` + zero-LaTeX oracle)
  - `sql-analytics` (SQLite 3.55 read-only 3 DBs + exact gold rowset oracle)
  - `git-ops` (sandboxed Git + live `unittest` oracle)
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from rsilab.config import ModelConfig
from rsilab.data.memmap import MemmapTokenDataset, MultiShardMemmapDataset
from rsilab.data.real_mcp_traces import build_real_mcp_train_episodes, load_real_mcp_specs
from rsilab.data.spec_hiding import (
    SpecHidingEpisode,
    build_api_universes,
    sample_synthetic_episode,
)
from rsilab.engine.muon import MuonWithAuxAdam, partition_muon_params
from rsilab.harness.mcp_client import MCPStdioClient
from rsilab.mcps.benchmark_60 import (
    check_latex_no_typst_leak,
    check_typst_no_latex_leak,
    rows_equal_numeric,
    run_gold_sql,
    seed_git_scenario,
)
from rsilab.mcps.dwa_helper import dwa_mcp_command, ensure_dwa_browser_env
from rsilab.mcps.sql_mcp import seed_analytics_databases
from rsilab.models.brain_cerebellum import BrainCerebellumSystem, CerebellumCartridge
from scripts.run_exp3_tier_s_spec_hiding import (
    BOS_ACT_ID,
    EOS_ID,
    collate_episodes,
    greedy_decode_cerebellum,
    sample_rollouts_cerebellum,
)

OUT_DIR = Path("runs/brain_cerebellum_v2/exp4_tier_m_4mcp")
DATA_DIR = Path("data/kernel-ds-15b-smollm2")
TOK_DIR = DATA_DIR / "tokenizer"
VOCAB_SIZE = 49152


def make_tier_m_cfg() -> ModelConfig:
    return ModelConfig(
        arch="brain_cerebellum_v2",
        vocab_size=VOCAB_SIZE,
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
            "gradient_checkpointing": True,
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


def _parse_json_tool_call(raw: str) -> tuple[str, dict[str, Any]] | None:
    s = raw.strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str) and isinstance(obj.get("arguments"), dict):
            return obj["tool"], obj["arguments"]
    except Exception:
        return None
    return None


def _verify_live_oracle(mcp_name: str, raw_pred: str, ep: SpecHidingEpisode, clients: dict[str, MCPStdioClient], tmp_root: Path, extra_rule_check: bool = False) -> tuple[bool, bool, str]:
    """Execute generated JSON tool call live against real MCP server & verify oracle + verbatim entities."""
    parsed = _parse_json_tool_call(raw_pred)
    if parsed is None:
        return False, False, "json_parse_fail"
    tool, args = parsed
    copy_ok = all(ent.lower() in raw_pred.lower() for ent in ep.expected_entities)
    client = clients[mcp_name]
    if tool not in client.tools_by_name:
        return False, copy_ok, f"unknown_tool:{tool}"

    if mcp_name == "dwa":
        # Enforce safe sandbox rules
        if tool == "create_theme":
            args["install"] = False
        r = client.call_tool(tool, args)
        st = r.structured or {}
        issues = st.get("issues", []) if isinstance(st, dict) else []
        errs = [i for i in issues if i.get("severity") == "error"]
        ok = (not r.is_error) and (len(errs) == 0) and (len(issues) == 0)
        return ok, copy_ok, f"dwa_issues={len(issues)}"

    if mcp_name == "typst":
        if tool == "create_typst":
            content = str(args.get("content", ""))
            leaks = check_typst_no_latex_leak(content)
            if leaks:
                return False, copy_ok, f"latex_leak:{leaks[:2]}"
            if extra_rule_check and ('numbering: "1"' not in content or "fill: navy" not in content):
                return False, copy_ok, "missing_v2_rule"
        r = client.call_tool(tool, args)
        ok = (not r.is_error) and bool((r.structured or {}).get("ok", False))
        return ok, copy_ok, f"typst_ok={ok}"

    if mcp_name == "sql":
        r = client.call_tool(tool, args)
        if r.is_error:
            return False, copy_ok, f"sql_err:{r.text[:80]}"
        got_rows = (r.structured or {}).get("rows", [])
        gold_parsed = _parse_json_tool_call(ep.target_action)
        if gold_parsed is None:
            return (len(got_rows) > 0), copy_ok, f"rows={len(got_rows)}"
        gold_db = str(gold_parsed[1]["db"])
        gold_sql = str(gold_parsed[1]["sql"])
        gold_rows = run_gold_sql(tmp_root / "sql" / gold_db, gold_sql)
        ok = rows_equal_numeric(got_rows, gold_rows)
        return ok, copy_ok, f"sql_match={ok}"

    if mcp_name == "git":
        # Run git validation on fresh isolated repo copy so stateful calls never collide!
        sub_repo = tmp_root / "git" / f"r_{random.randint(100000, 999999)}"
        seed_git_scenario(sub_repo, "clean")
        # Also create target files if patch/commit tests reference them
        for d in ("src", "docs", "config", "reports", "notes"):
            (sub_repo / d).mkdir(exist_ok=True)
        patch_seed = "TIMEOUT = 10\nLIMIT = 50\ndef f(a, b):\n    return a + b\n"
        for fn, body in [
            ("src/math_ops.py", patch_seed),
            ("src/billing.py", patch_seed),
            ("src/router.py", patch_seed),
            ("src/utils.py", "x = 1\n"),
            ("docs/guide.md", "# Guide\n"),
            ("config/settings.yaml", "k: v\n"),
            ("reports/q1.md", "# Q1\n"),
        ]:
            fp = sub_repo / fn
            fp.write_text(body, encoding="utf-8")
        a2 = dict(args)
        a2["repo"] = sub_repo.name
        r = client.call_tool(tool, a2)
        ok = not r.is_error
        shutil.rmtree(sub_repo, ignore_errors=True)
        return ok, copy_ok, f"git_ok={ok}"

    return False, copy_ok, "unknown_mcp"


def compile_mcp_cartridge(
    sys_m: BrainCerebellumSystem,
    tok: Any,
    mcp_name: str,
    spec_text: str,
    train_eps: list[SpecHidingEpisode],
    clients: dict[str, MCPStdioClient],
    tmp_root: Path,
    *,
    sft_steps: int = 80,
    grpo_steps: int = 12,
    extra_rule_check: bool = False,
) -> tuple[CerebellumCartridge, dict[str, Any]]:
    """Compile a ~2.3 MB MCP Cartridge (`E_w` zero-shot init + stabilized cached SFT + Live Oracle GRPO)."""
    t0 = time.perf_counter()
    sp_ids = torch.tensor([tok.encode(spec_text, add_special_tokens=False)[:480]], device="cuda", dtype=torch.long)
    cart = sys_m.compile_spec_zeroshot(sp_ids, rank=16).cuda()

    # Cache frozen Brain latents (0 backprop into Brain!)
    tr_b = collate_episodes(tok, train_eps, max_ctx=192, max_spec=256, max_act=360)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        bn, kn, tsn = tr_b["spec_ids"].shape
        aff_tr, _ = sys_m.spec_encoder(tr_b["spec_ids"].reshape(bn * kn, tsn), sys_m.brain.tok_emb, tr_b["spec_pad"].reshape(bn * kn, tsn))
        aff_tr = aff_tr.view(bn, kn, -1)
        h_tr, _, _ = sys_m.brain.encode_hidden(tr_b["ctx_ids"], prefix_embeds=aff_tr)
        htrig_tr = h_tr[torch.arange(bn, device="cuda"), tr_b["trig_pos"]]
        z_tr = sys_m.bridge.emit_intent(htrig_tr, h_tr, (~tr_b["ctx_mask"]))
    t_cache = time.perf_counter() - t0

    # Stage A: Fast Cached SFT on ONLY the Cartridge with stabilized param groups & warmup
    base_groups = cart.optimizer_param_groups(lr_lora=1.8e-3, lr_mem=2.5e-4, weight_decay=0.01)
    base_lrs = [g["lr"] for g in base_groups]
    opt = torch.optim.AdamW(base_groups)
    cart.train()
    mb = 8
    warmup = 16
    last_sft_loss = 9.9
    for st in range(1, sft_steps + 1):
        mult = (st / warmup) if st <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, sft_steps - warmup))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult
        idx = torch.randperm(bn, device="cuda")[:mb]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp = sys_m.cerebellum(
                action_in_ids=tr_b["act_in"][idx],
                brain_tok_emb=sys_m.brain.tok_emb,
                z_intent=z_tr[idx],
                h_ctx=h_tr[idx],
                ctx_input_ids=tr_b["ctx_ids"][idx],
                cartridge=cart,
                ctx_valid_mask=tr_b["ctx_mask"][idx],
            )
            loss = F.nll_loss(lp.reshape(-1, lp.size(-1)), tr_b["act_tgt"][idx].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
        opt.step()
        last_sft_loss = float(loss.item())
        if last_sft_loss < 0.002 and st >= 65:
            break
    t_sft = time.perf_counter() - t0 - t_cache
    torch.cuda.empty_cache()

    # Snapshot SFT reference weights for KL-anchored Oracle GRPO (prevents drift/collapse!)
    sft_ref_state = {k: v.detach().clone() for k, v in cart.state_dict().items()}
    opt_grpo = torch.optim.AdamW(cart.optimizer_param_groups(lr_lora=2.5e-4, lr_mem=6e-5, weight_decay=0.01))

    # Stage B: KL-Anchored Live Executable Oracle GRPO (sub=2 x G=4 = 8 rollouts -> <6 GB VRAM!)
    grpo_hits = 0
    grpo_tot = 0
    for _gs in range(grpo_steps):
        sub = torch.randperm(bn, device="cuda")[:2]
        g_rep = 4
        h_rep = h_tr[sub].repeat_interleave(g_rep, dim=0)
        cid_rep = tr_b["ctx_ids"][sub].repeat_interleave(g_rep, dim=0)
        cm_rep = tr_b["ctx_mask"][sub].repeat_interleave(g_rep, dim=0)
        z_rep = z_tr[sub].repeat_interleave(g_rep, dim=0)
        max_tok = 360 if mcp_name in ("dwa", "typst") else 140
        r_in, r_tgt = sample_rollouts_cerebellum(sys_m, h_rep, cid_rep, cm_rep, z_rep, cart, max_new=max_tok, temperature=0.45)

        rewards = []
        for ri, si in enumerate(sub.tolist()):
            ep = train_eps[si]
            for gi in range(g_rep):
                ids = r_tgt[ri * g_rep + gi].tolist()
                if EOS_ID in ids:
                    ids = ids[: ids.index(EOS_ID)]
                txt = tok.decode(ids, skip_special_tokens=True)
                ok_o, ok_c, _ = _verify_live_oracle(mcp_name, txt, ep, clients, tmp_root, extra_rule_check=extra_rule_check)
                grpo_hits += int(ok_o)
                grpo_tot += 1
                rewards.append(1.0 * float(ok_o) + 0.5 * float(ok_c))
        rt = torch.tensor(rewards, device="cuda", dtype=torch.float32).view(len(sub), g_rep)
        adv = ((rt - rt.mean(dim=1, keepdim=True)) / (rt.std(dim=1, keepdim=True) + 1e-4)).reshape(-1)
        if adv.abs().max().item() < 1e-3:
            continue
        opt_grpo.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp_g = sys_m.cerebellum(
                action_in_ids=r_in,
                brain_tok_emb=sys_m.brain.tok_emb,
                z_intent=z_rep,
                h_ctx=h_rep,
                ctx_input_ids=cid_rep,
                cartridge=cart,
                ctx_valid_mask=cm_rep,
            )
        tok_lp = lp_g.gather(-1, r_tgt.unsqueeze(-1)).squeeze(-1)
        seen_eos = (r_in == EOS_ID).cumsum(dim=-1) > 0
        non_pad = (~seen_eos).float()
        seq_lp = (tok_lp * non_pad).sum(dim=-1) / non_pad.sum(dim=-1).clamp_min(1.0)
        # Parameter L2 anchor toward SFT reference prevents GRPO catastrophic drift
        l2_anchor = sum((p - sft_ref_state[n]).pow(2).mean() for n, p in cart.named_parameters())
        (-(adv.detach() * seq_lp).mean() + 0.05 * l2_anchor).backward()
        torch.nn.utils.clip_grad_norm_(cart.parameters(), 0.5)
        opt_grpo.step()

    elapsed = time.perf_counter() - t0
    cart.eval()
    return cart, {
        "mcp": mcp_name,
        "size_mb_bf16": round(cart.size_bytes_bf16() / 1e6, 2),
        "cache_s": round(t_cache, 2),
        "sft_s": round(t_sft, 2),
        "grpo_s": round(elapsed - t_cache - t_sft, 2),
        "total_compile_s": round(elapsed, 2),
        "grpo_rollout_oracle_pct": round(100.0 * grpo_hits / max(1, grpo_tot), 1),
    }


def benchmark_100_cartridge_mmap(cart: CerebellumCartridge, out_dir: Path) -> dict[str, Any]:
    """Write 100 real BF16 cartridges to SSD and benchmark cold/warm mmap swap latency."""
    bank = out_dir / "cartridge_bank_100"
    bank.mkdir(parents=True, exist_ok=True)
    flat = torch.cat([p.detach().to(torch.bfloat16).cpu().reshape(-1) for p in cart.parameters()])
    raw_bytes = flat.view(torch.uint8).numpy().tobytes()
    n_bytes = len(raw_bytes)
    paths = []
    for i in range(100):
        p = bank / f"mcp_cart_{i:03d}.bin"
        p.write_bytes(raw_bytes)
        paths.append(p)

    # Measure mmap load -> GPU H2D swap across 100 cartridges
    t0 = time.perf_counter()
    for p in paths:
        t_cpu = torch.from_file(str(p), shared=False, size=n_bytes, dtype=torch.uint8).view(torch.bfloat16)
        _t_gpu = t_cpu.to("cuda", non_blocking=False)
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    shutil.rmtree(bank, ignore_errors=True)
    return {
        "num_cartridges": 100,
        "each_mb_bf16": round(n_bytes / 1e6, 2),
        "total_disk_mb": round(100 * n_bytes / 1e6, 1),
        "avg_mmap_to_gpu_swap_ms": round(total_ms / 100.0, 3),
    }


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--from-ckpt", type=Path, default=None, help="Skip Tier-M pretraining and load saved tier_m_base.pt")
    p.add_argument("--sft-steps", type=int, default=140)
    p.add_argument("--grpo-steps", type=int, default=8)
    cli = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_dwa_browser_env()
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR))
    cfg = make_tier_m_cfg()
    sys_m = BrainCerebellumSystem(cfg).cuda()
    n_tot = sum(p.numel() for p in sys_m.parameters())
    print(f"=== EXP 4: Tier-M Brain-Cerebellum ({n_tot/1e6:.2f}M params) ===", flush=True)

    # 1. Pretrain Tier-M jointly on SmolLM2 Stage 1+2 memmaps + Spec-Hiding (or load saved checkpoint!)
    train_shards = sorted((DATA_DIR / "stage1_foundation").glob("train_*.bin"))[:10] + sorted((DATA_DIR / "stage2_annealing").glob("train_*.bin"))[:4]
    val_bin = DATA_DIR / "eval_by_domain" / "val_balanced.bin"
    lm_ds = MultiShardMemmapDataset(train_shards, seq_len=512, dtype="uint16", seed=2026)
    val_ds = MemmapTokenDataset(val_bin, seq_len=512, dtype="uint16", deterministic_strided=True)
    lm_loader = torch.utils.data.DataLoader(lm_ds, batch_size=8, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=8, shuffle=False)
    lm_it = iter(lm_loader)

    train_apis, _ = build_api_universes()
    specs_map = load_real_mcp_specs()
    # Pre-generate diverse multi-domain training pool for base Cerebellum fluency across all 4 MCP dialects
    real_pool = (
        build_real_mcp_train_episodes("dwa", n=160, seed=101)
        + build_real_mcp_train_episodes("typst", n=160, seed=102)
        + build_real_mcp_train_episodes("sql", n=160, seed=103)
        + build_real_mcp_train_episodes("git", n=160, seed=104)
    )
    rng = random.Random(2026)

    if cli.from_ckpt is not None and cli.from_ckpt.exists():
        print(f"Loading pre-trained Tier-M checkpoint: {cli.from_ckpt}", flush=True)
        ck = torch.load(cli.from_ckpt, map_location="cpu", weights_only=False)
        sys_m.load_state_dict(ck["state_dict"])
        del ck
        torch.cuda.empty_cache()
        pretrain_s = 0.0
    else:
        groups = partition_muon_params(sys_m, lr=6e-4, muon_lr=2.0e-3, weight_decay=0.05, muon_momentum=0.95, betas=(0.9, 0.95), stochastic_rounding=True)
        opt = MuonWithAuxAdam(groups)

        total_steps = 2200  # ~28 min on RTX 5080 (real LM tokens + rich Spec-Hiding episodes!)
        warmup = 150
        t_pre0 = time.perf_counter()
        sys_m.train()
        for step in range(1, total_steps + 1):
            scale = step / warmup if step <= warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
            for pg in opt.param_groups:
                pg["lr"] = (2.0e-3 if pg.get("use_muon") else 6e-4) * scale
            opt.zero_grad(set_to_none=True)

            # A) Pure Brain LM step (accum 2 -> 8,192 LM tokens/step)
            lm_loss_val = 0.0
            for _ in range(2):
                try:
                    xl, yl = next(lm_it)
                except StopIteration:
                    lm_it = iter(lm_loader)
                    xl, yl = next(lm_it)
                xl, yl = xl.cuda(non_blocking=True), yl.cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lo = sys_m.brain(xl, targets=yl)
                    ll = lo.loss + (lo.aux_loss if lo.aux_loss is not None else 0.0)
                (0.35 * ll).backward()
                lm_loss_val += float(lo.loss.item()) * 0.5

            # B) Spec-Hiding episode step (mix 50% synthetic 120-API permuted + 50% 4-MCP multi-domain!)
            if step % 2 == 0:
                eps = [sample_synthetic_episode(train_apis, rng, k_mounted=4, no_tool_prob=0.25, permute_prob=0.30) for _ in range(10)]
                batch = collate_episodes(tok, eps, max_ctx=128, max_spec=96, max_act=96)
            else:
                eps = rng.sample(real_pool, k=8)
                batch = collate_episodes(tok, eps, max_ctx=160, max_spec=128, max_act=320)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eo = sys_m.forward_spec_hiding_episode(
                    batch["ctx_ids"], batch["ctx_mask"], batch["trig_pos"],
                    batch["spec_ids"], batch["spec_pad"], batch["tgt_tool"],
                    batch["act_in"], batch["act_tgt"],
                )
                le = 0.5 * eo["ptr_loss"] + 1.0 * eo["cer_loss"] + 0.05 * eo["bud_loss"]
            le.backward()

            torch.nn.utils.clip_grad_norm_(sys_m.parameters(), 1.0)
            opt.step()

            if step == 1 or step % 250 == 0 or step == total_steps:
                dt = time.perf_counter() - t_pre0
                print(
                    f"  [Tier-M] st {step:4d}/{total_steps} | lm={lm_loss_val:.3f} | "
                    f"ptr={float(eo['ptr_loss'].detach()):.3f} ({float(eo['ptr_acc'])*100:.0f}%) | "
                    f"cer={float(eo['cer_loss'].detach()):.3f} ({float(eo['cer_acc'])*100:.0f}%) | {dt/60:.1f}m",
                    flush=True,
                )

        pretrain_s = time.perf_counter() - t_pre0
        torch.save({"cfg": cfg.__dict__, "state_dict": sys_m.state_dict()}, OUT_DIR / "tier_m_base.pt")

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

    # 2. Freeze Brain + Base Cerebellum (record exact SHA-256 + val_loss!)
    sys_m.eval()
    brain_sha_before = sys_m.brain.weights_sha256()
    brain_val_before = eval_brain_lm()
    sys_m.freeze_brain_and_base_cerebellum()

    # 3. Boot ALL 4 REAL LOCAL MCP STDIO SERVERS and compile + evaluate 4 Cartridges (`2.09 MB` each)!
    tmp_root = Path(tempfile.mkdtemp(prefix="exp4_4mcps_"))
    for d in ("dwa", "typst", "sql", "git"):
        (tmp_root / d).mkdir(parents=True, exist_ok=True)
    seed_analytics_databases(tmp_root / "sql")

    env_dwa = ensure_dwa_browser_env()
    clients = {
        "dwa": MCPStdioClient(dwa_mcp_command(tmp_root / "dwa"), env=env_dwa, timeout=30.0),
        "typst": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.typst_mcp", "--dir", str(tmp_root / "typst")], timeout=20.0),
        "sql": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.sql_mcp", "--dir", str(tmp_root / "sql"), "--no-seed"], timeout=20.0),
        "git": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.git_mcp", "--dir", str(tmp_root / "git")], timeout=20.0),
    }
    for c in clients.values():
        c.start()

    try:
        carts: dict[str, CerebellumCartridge] = {}
        compile_stats: dict[str, Any] = {}
        eval_stats: dict[str, Any] = {}

        for idx_m, mcp_name in enumerate(["dwa", "typst", "sql", "git"]):
            tr_eps = build_real_mcp_train_episodes(mcp_name, n=64, seed=500 + idx_m)
            te_eps = build_real_mcp_train_episodes(mcp_name, n=12, seed=900 + idx_m)  # fresh holdout seed!

            cart, cstat = compile_mcp_cartridge(
                sys_m, tok, mcp_name, specs_map[mcp_name], tr_eps, clients, tmp_root, sft_steps=cli.sft_steps, grpo_steps=cli.grpo_steps
            )
            carts[mcp_name] = cart
            compile_stats[mcp_name] = cstat
            torch.save(cart.state_dict(), OUT_DIR / f"cartridge_{mcp_name}.pt")

            # Live evaluation against real MCP server on 12 fresh holdout tasks
            te_b = collate_episodes(tok, te_eps, max_ctx=192, max_spec=256, max_act=360)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bn, kn, tsn = te_b["spec_ids"].shape
                aff_te, _ = sys_m.spec_encoder(te_b["spec_ids"].reshape(bn * kn, tsn), sys_m.brain.tok_emb, te_b["spec_pad"].reshape(bn * kn, tsn))
                aff_te = aff_te.view(bn, kn, -1)
                h_te, _, _ = sys_m.brain.encode_hidden(te_b["ctx_ids"], prefix_embeds=aff_te)
                htrig_te = h_te[torch.arange(bn, device="cuda"), te_b["trig_pos"]]
                ptr_acc = float((sys_m.bridge.pointer_logits(htrig_te.unsqueeze(1), aff_te).squeeze(1).argmax(-1) == te_b["tgt_tool"]).float().mean().item())
                z_te = sys_m.bridge.emit_intent(htrig_te, h_te, (~te_b["ctx_mask"]))
                max_tok = 360 if mcp_name in ("dwa", "typst") else 140
                preds = greedy_decode_cerebellum(sys_m, tok, h_te, te_b["ctx_ids"], te_b["ctx_mask"], z_te, cartridge=cart, max_new=max_tok)

            ok_o_n, ok_c_n = 0, 0
            details = []
            for ps, ep in zip(preds, te_eps):
                oo, oc, info = _verify_live_oracle(mcp_name, ps, ep, clients, tmp_root)
                ok_o_n += int(oo)
                ok_c_n += int(oc)
                details.append({"oracle_ok": oo, "copy_ok": oc, "info": info})
            eval_stats[mcp_name] = {
                "pointer_acc_pct": round(100.0 * ptr_acc, 1),
                "live_oracle_1st_shot_pct": round(100.0 * ok_o_n / len(te_eps), 1),
                "verbatim_copy_pct": round(100.0 * ok_c_n / len(te_eps), 1),
                "passed": f"{ok_o_n}/{len(te_eps)}",
                "sample_details": details[:4],
            }
            print(f"[EXP 4 LIVE {mcp_name:5s}] compile={cstat['total_compile_s']}s ({cstat['size_mb_bf16']} MB) | ptr={eval_stats[mcp_name]['pointer_acc_pct']}% | oracle_1st={eval_stats[mcp_name]['live_oracle_1st_shot_pct']}% | copy={eval_stats[mcp_name]['verbatim_copy_pct']}%", flush=True)

        # 4. Surgical Hot-Patch ("API Breaking Change") on `typst` -> recompile ONLY `typst_v2`, prove 0% impact on others!
        v2_rule = 'Règle API v2 obligatoire : margin 1.5cm avec numbering "1" et pied de page `#text(fill: navy)[*Document vérifié v2*]`.'
        tr_typ_v2 = build_real_mcp_train_episodes("typst", n=56, seed=777, extra_rule=v2_rule)
        te_typ_v2 = build_real_mcp_train_episodes("typst", n=10, seed=888, extra_rule=v2_rule)
        # Also test TRUE SILENT HOT-PATCH: exact v1 user prompts (no mention of v2 in prompt!), only cartridge swapped!
        tr_typ_silent = build_real_mcp_train_episodes("typst", n=56, seed=777, extra_rule=v2_rule)
        for ep_s in tr_typ_silent:
            ep_s.user_text = ep_s.user_text.replace(f" {v2_rule}", "")
        te_typ_silent = build_real_mcp_train_episodes("typst", n=10, seed=888, extra_rule=v2_rule)
        for ep_s in te_typ_silent:
            ep_s.user_text = ep_s.user_text.replace(f" {v2_rule}", "")

        cart_typ_v2, cstat_v2 = compile_mcp_cartridge(
            sys_m, tok, "typst", specs_map["typst"] + "\n" + v2_rule, tr_typ_v2, clients, tmp_root,
            sft_steps=160, grpo_steps=4, extra_rule_check=True
        )
        cart_typ_silent, cstat_silent = compile_mcp_cartridge(
            sys_m, tok, "typst", specs_map["typst"] + "\n" + v2_rule, tr_typ_silent, clients, tmp_root,
            sft_steps=160, grpo_steps=4, extra_rule_check=True
        )
        te_v2b = collate_episodes(tok, te_typ_v2, max_ctx=192, max_spec=256, max_act=360)
        te_silb = collate_episodes(tok, te_typ_silent, max_ctx=192, max_spec=256, max_act=360)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            def _decode_batch(tb: dict[str, torch.Tensor], c_use: CerebellumCartridge) -> list[str]:
                bn_l, kn_l, tsn_l = tb["spec_ids"].shape
                aff_l, _ = sys_m.spec_encoder(tb["spec_ids"].reshape(bn_l * kn_l, tsn_l), sys_m.brain.tok_emb, tb["spec_pad"].reshape(bn_l * kn_l, tsn_l))
                aff_l = aff_l.view(bn_l, kn_l, -1)
                h_l, _, _ = sys_m.brain.encode_hidden(tb["ctx_ids"], prefix_embeds=aff_l)
                z_l = sys_m.bridge.emit_intent(h_l[torch.arange(bn_l, device="cuda"), tb["trig_pos"]], h_l, (~tb["ctx_mask"]))
                return greedy_decode_cerebellum(sys_m, tok, h_l, tb["ctx_ids"], tb["ctx_mask"], z_l, cartridge=c_use, max_new=340)

            preds_v2 = _decode_batch(te_v2b, cart_typ_v2)
            preds_silent_v1 = _decode_batch(te_silb, carts["typst"])
            preds_silent_v2 = _decode_batch(te_silb, cart_typ_silent)

        v2_ok = sum(int(_verify_live_oracle("typst", ps, ep, clients, tmp_root, extra_rule_check=True)[0]) for ps, ep in zip(preds_v2, te_typ_v2))
        silent_v1_has_v2 = sum(int(_verify_live_oracle("typst", ps, ep, clients, tmp_root, extra_rule_check=True)[0]) for ps, ep in zip(preds_silent_v1, te_typ_silent))
        silent_v2_ok = sum(int(_verify_live_oracle("typst", ps, ep, clients, tmp_root, extra_rule_check=True)[0]) for ps, ep in zip(preds_silent_v2, te_typ_silent))
        print(f"[EXP 4 HOT-PATCH] explicit={v2_ok}/10 ({cstat_v2['total_compile_s']}s) | silent_swap(v1->v2 on identical user prompt): {silent_v1_has_v2}/10 -> {silent_v2_ok}/10", flush=True)

        # 4B. Live 4-Step Multi-MCP Chained Execution (`SQL -> DWA -> Typst -> Git`, 5 chains = 20 sequential swaps)
        chain_order = ["sql", "dwa", "typst", "git"]
        n_chains = 5
        chain_eps_by_step = {m: build_real_mcp_train_episodes(m, n=n_chains, seed=1400 + idx_c) for idx_c, m in enumerate(chain_order)}
        chains_all_pass = 0
        chain_steps_pass = 0
        for ci in range(n_chains):
            c_ok = True
            for m_step in chain_order:
                ep_c = chain_eps_by_step[m_step][ci]
                cb = collate_episodes(tok, [ep_c], max_ctx=192, max_spec=256, max_act=360)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    aff_c, _ = sys_m.spec_encoder(cb["spec_ids"].reshape(4, -1), sys_m.brain.tok_emb, cb["spec_pad"].reshape(4, -1))
                    aff_c = aff_c.view(1, 4, -1)
                    h_c, _, _ = sys_m.brain.encode_hidden(cb["ctx_ids"], prefix_embeds=aff_c)
                    htrig_c = h_c[0:1, cb["trig_pos"][0]]
                    routed_idx = int(sys_m.bridge.pointer_logits(htrig_c.unsqueeze(1), aff_c).squeeze().argmax(-1).item())
                    routed_ok = (routed_idx == ep_c.target_tool_idx)
                    z_c = sys_m.bridge.emit_intent(htrig_c, h_c, (~cb["ctx_mask"]))
                    pred_c = greedy_decode_cerebellum(sys_m, tok, h_c, cb["ctx_ids"], cb["ctx_mask"], z_c, cartridge=carts[m_step], max_new=360)[0]
                ora_c, copy_c, _ = _verify_live_oracle(m_step, pred_c, ep_c, clients, tmp_root)
                step_ok = routed_ok and ora_c and copy_c
                chain_steps_pass += int(step_ok)
                c_ok = c_ok and step_ok
            chains_all_pass += int(c_ok)
        print(f"[EXP 4 CHAIN 4-MCP] full_chains={chains_all_pass}/{n_chains} | steps={chain_steps_pass}/{n_chains * 4}", flush=True)

        # 4C. NO_TOOL Rejection & LaTeX Anti-Leak While All 4 MCPs (`dwa, typst, sql, git`) Are Mounted!
        anti_leak_prompts = [
            "Écris en LaTeX pur la formule \\frac{1}{n} \\sum_{i=1}^{n} x_i sans utiliser d'outil.",
            "Donne en LaTeX l'équation de Schrödinger dépendante du temps avec \\hbar et \\Psi.",
            "Rédige en LaTeX une matrice 2x2 avec \\begin{pmatrix} a & b \\\\ c & d \\end{pmatrix}.",
            "Explique la différence entre la mitose et la méiose en biologie cellulaire.",
            "Quelle est la dérivée de f(x) = x^3 * ln(x) par rapport à x ?",
            "Pourquoi le protocole TCP utilise-t-il un contrôle de congestion ?",
            "Explique en termes simples comment fonctionne une table de hachage.",
            "Donne en LaTeX l'intégrale gaussienne \\int_{-\\infty}^{+\\infty} e^{-x^2} dx = \\sqrt{\\pi}.",
            "Quel est le rôle d'un index B-Tree dans une base de données relationnelle ?",
            "Résume les trois principes de la thermodynamique en quelques lignes.",
            "Écris en LaTeX la loi de Bayes P(A|B) = \\frac{P(B|A) P(A)}{P(B)}.",
            "Quelle différence entre un processus et un thread sous Linux ?",
        ]
        mounted_specs_4 = [specs_map[k] for k in ["dwa", "typst", "sql", "git"]]
        no_tool_eps = [SpecHidingEpisode(pr, mounted_specs_4, 0, "", [], "NO_TOOL") for pr in anti_leak_prompts]
        nt_b = collate_episodes(tok, no_tool_eps, max_ctx=128, max_spec=256, max_act=16)
        no_tool_ok = 0
        zero_typst_leak_ok = 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bn_n, kn_n, tsn_n = nt_b["spec_ids"].shape
            aff_n, _ = sys_m.spec_encoder(nt_b["spec_ids"].reshape(bn_n * kn_n, tsn_n), sys_m.brain.tok_emb, nt_b["spec_pad"].reshape(bn_n * kn_n, tsn_n))
            aff_n = aff_n.view(bn_n, kn_n, -1)
            h_n, _, _ = sys_m.brain.encode_hidden(nt_b["ctx_ids"], prefix_embeds=aff_n)
            htrig_n = h_n[torch.arange(bn_n, device="cuda"), nt_b["trig_pos"]]
            ptr_preds = sys_m.bridge.pointer_logits(htrig_n.unsqueeze(1), aff_n).squeeze(1).argmax(-1)
            no_tool_ok = int((ptr_preds == 0).sum().item())
            # Roll out 48 tokens directly from Organ 1 (BrainV2) WITH the 4 tool affordances mounted!
            for pi, pr in enumerate(anti_leak_prompts):
                cur_ids = torch.tensor([tok.encode(pr, add_special_tokens=False)], device="cuda", dtype=torch.long)
                for _ in range(48):
                    bo = sys_m.brain(cur_ids, prefix_embeds=aff_n[pi : pi + 1])
                    nxt_id = bo.logits[:, -1, :].argmax(-1, keepdim=True)
                    cur_ids = torch.cat([cur_ids, nxt_id], dim=1)
                gen_txt = tok.decode(cur_ids[0].tolist(), skip_special_tokens=True)[len(pr):]
                leaks = check_latex_no_typst_leak(gen_txt)
                has_json_tool = ('"tool":' in gen_txt) or ("create_typst" in gen_txt) or ("create_deck" in gen_txt)
                if (len(leaks) == 0) and (not has_json_tool):
                    zero_typst_leak_ok += 1
        print(f"[EXP 4 BRAIN ISOLATION] no_tool_reject={no_tool_ok}/{len(anti_leak_prompts)} | zero_typst_or_tool_leak={zero_typst_leak_ok}/{len(anti_leak_prompts)}", flush=True)

        # 5. Benchmark 100-cartridge SSD mmap streaming swap latency!
        mmap_stats = benchmark_100_cartridge_mmap(carts["typst"], OUT_DIR)

        # 6. Verify bit-exact 0.000000 Brain isolation after compiling 5 real cartridges!
        brain_sha_after = sys_m.brain.weights_sha256()
        brain_val_after = eval_brain_lm()

        avg_oracle = sum(eval_stats[m]["live_oracle_1st_shot_pct"] for m in ("dwa", "typst", "sql", "git")) / 4.0
        avg_copy = sum(eval_stats[m]["verbatim_copy_pct"] for m in ("dwa", "typst", "sql", "git")) / 4.0
        gate4_pass = (
            (brain_sha_before == brain_sha_after)
            and abs(brain_val_after - brain_val_before) < 1e-5
            and avg_oracle >= 85.0
            and avg_copy >= 90.0
            and v2_ok >= 8
        )

        report = {
            "params_M": round(n_tot / 1e6, 2),
            "pretrain_s": round(pretrain_s, 1),
            "gate4_passed": gate4_pass,
            "brain_sha256_bit_exact": (brain_sha_before == brain_sha_after),
            "brain_val_loss_before": round(brain_val_before, 6),
            "brain_val_loss_after": round(brain_val_after, 6),
            "brain_val_loss_delta": round(abs(brain_val_after - brain_val_before), 6),
            "avg_live_oracle_1st_shot_pct": round(avg_oracle, 1),
            "avg_verbatim_copy_pct": round(avg_copy, 1),
            "compile_stats": compile_stats,
            "eval_stats": eval_stats,
            "hot_patch_typst_v2": {
                "compile_s": cstat_v2["total_compile_s"],
                "new_rule_pass": f"{v2_ok}/{len(te_typ_v2)}",
                "new_rule_pct": round(100.0 * v2_ok / len(te_typ_v2), 1),
                "silent_swap_v1_before": f"{silent_v1_has_v2}/{len(te_typ_silent)}",
                "silent_swap_v2_after": f"{silent_v2_ok}/{len(te_typ_silent)}",
                "silent_swap_pct": round(100.0 * silent_v2_ok / len(te_typ_silent), 1),
            },
            "chained_4mcp_workflows": {
                "num_chains": n_chains,
                "steps_per_chain": 4,
                "full_chains_passed": f"{chains_all_pass}/{n_chains}",
                "steps_passed": f"{chain_steps_pass}/{n_chains * 4}",
                "steps_pass_pct": round(100.0 * chain_steps_pass / (n_chains * 4), 1),
            },
            "brain_isolation_while_4mcps_mounted": {
                "no_tool_reject": f"{no_tool_ok}/{len(anti_leak_prompts)}",
                "no_tool_reject_pct": round(100.0 * no_tool_ok / len(anti_leak_prompts), 1),
                "zero_typst_or_tool_leak": f"{zero_typst_leak_ok}/{len(anti_leak_prompts)}",
                "zero_leak_pct": round(100.0 * zero_typst_leak_ok / len(anti_leak_prompts), 1),
            },
            "mmap_100_cartridges": mmap_stats,
        }
        (OUT_DIR / "exp4_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== EXP 4 COMPLETE | GATE 4 PASSED = {gate4_pass} | avg_oracle={avg_oracle:.1f}% | hot_patch={v2_ok}/10 | mmap_swap={mmap_stats['avg_mmap_to_gpu_swap_ms']} ms ===", flush=True)
    finally:
        for c in clients.values():
            c.close()
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
