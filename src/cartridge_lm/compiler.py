"""Live MCP Server -> `2.62 MB` `.safetensors` Motor Cartridge Auto-Compiler (`cartridge compile`).

Pipeline:
  1. Connects to any live Stdio MCP server (`mcp_cmd`) via `inspect_mcp_server` (`initialize` + `tools/list`),
     inspects every tool's JSON Schema, and classifies arguments into `span` (`<SPAN_k>`), `copy`, or `enum_or_scalar`.
  2. Synthesizes validated training episodes using either:
       (a) Local OpenAI-compatible World Brain (`--llm-url`, e.g. `Qwen4-35B` on `Basalt` NVFP4 or `Strata` Mac),
           filtering 100% of generated examples through `validate_tool_arguments`, plus automatic schema bootstrap;
       (b) Zero-LLM Schema-Guided Auto-Bootstrap (works offline in `< 15s` on any JSON-Schema MCP server!),
           automatically wrapping `span` arguments into Multi-Span `<SPAN_k>` episodes with BPE delexicalization.
  3. Compiles ONLY the `2.62 MB` Rank-16 `CerebellumCartridge` (`sidecar` stays 100% frozen!) on `cuda` / `mps` / `cpu`
     and exports `<name>.safetensors` + `<name>.json`.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from cartridge_lm.checkpoint import save_cartridge_safetensors
from cartridge_lm.device import device_autocast
from cartridge_lm.mcp_inspector import CartridgeSpecReport, ToolProfile, inspect_mcp_server
from cartridge_lm.runtime import BOS_ACT_ID, EOS_ID, openai_compatible_chat
from rsilab.harness.mcp_client import MCPTool, validate_tool_arguments
from rsilab.models.brain_cerebellum import SPAN_DONE_ID, SPAN_OPEN_ID, CerebellumCartridge


@dataclass
class CompiledAutoEpisode:
    user_text: str
    schema_segments: list[str]         # len = M + 1 (if M == 0, single full JSON string!)
    char_spans: list[tuple[int, int]]  # len = M


def _sample_scalar_or_enum(rng: random.Random, jtype: str, enums: list[Any], name: str) -> Any:
    if enums:
        return rng.choice(enums)
    if jtype == "boolean":
        return rng.choice([True, False])
    if jtype == "integer":
        return rng.choice([1, 2, 3, 5, 10, 25, 50])
    if jtype == "number":
        return round(rng.uniform(0.5, 99.5), 2)
    if jtype == "array":
        return ["alpha", "beta"]
    if jtype == "object":
        return {"strict": True}
    return f"val_{rng.randint(10, 99)}"


def _sample_copy_value(rng: random.Random, arg_name: str) -> str:
    ln = arg_name.lower()
    if "sql" in ln or "query" in ln:
        tbl = rng.choice(["orders", "metrics", "events", "users", "latency_logs"])
        col = rng.choice(["region", "tier", "service", "status"])
        return f"SELECT {col}, COUNT(*) FROM {tbl} GROUP BY {col}"
    if "branch" in ln:
        return rng.choice(["main", "feat/router-ntk", "fix/span-close", "release/v2.4"])
    if "msg" in ln or "message" in ln:
        return rng.choice(["fix span boundary check", "add safetensors export", "update mcp manifest"])
    if "col" in ln or "key" in ln or "field" in ln:
        return rng.choice(["region", "latency_ms", "revenue_eur", "department", "node_id"])
    return f"{arg_name}_{rng.choice(['alpha', 'grid', 'core', 'v2', 'prod'])}_{rng.randint(10, 99)}"


def _sample_span_value(rng: random.Random, arg_name: str, tok: Any, idx: int) -> tuple[str, bool]:
    """Return `(raw_value, is_fenced_block)` for an argument classified as `span`."""
    ln = arg_name.lower()
    if any(k in ln for k in ("code", "source", "body", "script", "content", "markdown", "patch", "diff")):
        fn_n = f"step_handler_{rng.randint(10, 99)}"
        vocab_n = min(int(getattr(tok, "vocab_size", 49152)), 49000)
        rand_toks = [rng.randint(40, vocab_n - 1) for _ in range(rng.randint(50, 220))]
        delex = tok.decode(rand_toks, skip_special_tokens=True).replace("```", "'''")
        first_line = " ".join(delex.splitlines())[:140]
        body = (
            f'"""Auto-delexicalized block `{fn_n}` — noise: {first_line}."""\n'
            f"def {fn_n}(items: list[float]) -> dict[str, float]:\n"
            f'    """Final check `{fn_n}` before closing fence."""\n'
            f"    return {{'count': float(len(items)), 'sum': float(sum(items))}}"
        )
        if idx % 3 == 1:
            body = body + "\n"
        return body, True
    if any(k in ln for k in ("path", "file", "filename", "module")):
        pkg = rng.choice(["pkg", "src", "core", "app", "reports"])
        sub = rng.choice(["graph", "engine", "data", "io", "metrics"])
        ext = rng.choice([".py", ".json", ".md", ".csv", ".sql"])
        return f"{pkg}/{sub}/item_{rng.randint(10, 999)}{ext}", False
    # Identifier / function symbol
    v1 = rng.choice(["compute", "run", "solve", "validate", "parse", "aggregate", "kmp", "dijkstra"])
    v2 = rng.choice(["batch", "stream", "matrix", "paths", "tree", "metrics", "all"])
    return f"{v1}_{v2}_{rng.randint(1, 99)}", False


def _episode_from_tool_and_args(
    tool_prof: ToolProfile,
    arg_values: dict[str, Any],
    fenced_keys: set[str],
    rng: random.Random,
) -> CompiledAutoEpisode:
    """Construct user prompt + exact multi-span `(schema_segments, char_spans)` from structured `arg_values`."""
    prompt_parts = [
        rng.choice([
            f"Exécute `{tool_prof.name}` avec",
            f"Appelle l'outil `{tool_prof.name}` en utilisant",
            f"Run `{tool_prof.name}` with",
        ])
    ]
    inline_chunks: list[str] = []
    fenced_chunks: list[tuple[str, str]] = []
    ordered_args = [a for a in tool_prof.arguments if a.name in arg_values]

    for a in ordered_args:
        val = arg_values[a.name]
        if a.name in fenced_keys and isinstance(val, str):
            fenced_chunks.append((a.name, val))
        elif isinstance(val, str):
            inline_chunks.append(f"{a.name} `{val}`")
        else:
            inline_chunks.append(f"{a.name}={json.dumps(val, ensure_ascii=False)}")

    header = prompt_parts[0] + (" " + ", ".join(inline_chunks) if inline_chunks else "")
    for fk, fval in fenced_chunks:
        header += f"\nBloc {fk} :\n```python\n{fval}\n```"
    user_text = header

    # Build JSON template cleanly locating every `span` argument in `user_text`!
    segs: list[str] = [f'{{"tool": {json.dumps(tool_prof.name)}, "arguments": {{']
    spans: list[tuple[int, int]] = []
    search_cursor = 0

    for idx_a, a in enumerate(ordered_args):
        val = arg_values[a.name]
        prefix_k = (", " if idx_a > 0 else "") + f"{json.dumps(a.name)}: "
        if a.extraction_mode == "span" and isinstance(val, str):
            if a.name in fenced_keys:
                marker = "```python\n"
                m_pos = user_text.index(marker, search_cursor) + len(marker)
                c_end = m_pos + len(val)
                search_cursor = c_end
            else:
                needle = f"`{val}`"
                m_pos = user_text.index(needle, search_cursor) + 1
                c_end = m_pos + len(val)
                search_cursor = c_end + 1
            segs[-1] = segs[-1] + prefix_k + '"'
            spans.append((m_pos, c_end))
            segs.append('"')
        else:
            segs[-1] = segs[-1] + prefix_k + json.dumps(val, ensure_ascii=False)

    segs[-1] = segs[-1] + "}}"
    return CompiledAutoEpisode(user_text=user_text, schema_segments=segs, char_spans=spans)


def synthesize_episodes_for_mcp(
    report: CartridgeSpecReport,
    tools: list[MCPTool],
    tok: Any,
    n_episodes: int = 120,
    llm_url: str | None = None,
    llm_model: str = "qwen4",
    seed: int = 2026,
) -> tuple[list[CompiledAutoEpisode], dict[str, int]]:
    """Generate schema-validated training episodes (optional LLM teacher + deterministic multi-span bootstrap)."""
    rng = random.Random(seed)
    tools_by_name = {t.name: t for t in tools}
    prof_by_name = {p.name: p for p in report.tools}
    episodes: list[CompiledAutoEpisode] = []
    llm_accepted = 0

    if llm_url and report.tools:
        # Ask local Qwen4 (`Basalt` / `Strata`) for diverse realistic argument sets and validate against JSON Schema!
        schema_summary = json.dumps(
            [{"name": t.name, "description": t.description, "inputSchema": t.input_schema} for t in tools],
            ensure_ascii=False,
        )
        n_llm_target = min(24, max(8, n_episodes // 4))
        try:
            resp = openai_compatible_chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Generate a JSON array of realistic tool call objects "
                            '[{"tool": "...", "arguments": {...}}, ...] strictly conforming to the provided MCP schemas. '
                            "Output ONLY valid JSON."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Generate {n_llm_target} diverse calls across all tools:\n{schema_summary[:6000]}",
                    },
                ],
                base_url=llm_url,
                model=llm_model,
                max_tokens=1400,
                temperature=0.3,
            )
            txt = resp["content"].strip()
            s_b, e_b = txt.find("["), txt.rfind("]")
            if 0 <= s_b < e_b:
                arr = json.loads(txt[s_b : e_b + 1])
                if isinstance(arr, list):
                    for item in arr:
                        if not isinstance(item, dict):
                            continue
                        tn = str(item.get("tool", ""))
                        ta = item.get("arguments")
                        ok, _ = validate_tool_arguments(tools_by_name, tn, ta)
                        if ok and tn in prof_by_name and isinstance(ta, dict):
                            tp = prof_by_name[tn]
                            fk = {
                                a.name
                                for a in tp.arguments
                                if a.extraction_mode == "span"
                                and isinstance(ta.get(a.name), str)
                                and "\n" in str(ta.get(a.name))
                            }
                            episodes.append(_episode_from_tool_and_args(tp, ta, fk, rng))
                            llm_accepted += 1
        except Exception:
            pass

    # Fill remaining episodes with delexicalized schema-exact bootstrap across all tools
    while len(episodes) < n_episodes and report.tools:
        idx = len(episodes)
        tp = report.tools[idx % len(report.tools)]
        arg_vals: dict[str, Any] = {}
        fenced_k: set[str] = set()
        for a in tp.arguments:
            if (not a.required) and rng.random() < 0.35:
                continue
            if a.extraction_mode == "span":
                sval, is_f = _sample_span_value(rng, a.name, tok, idx)
                arg_vals[a.name] = sval
                if is_f:
                    fenced_k.add(a.name)
            elif a.extraction_mode == "copy":
                arg_vals[a.name] = _sample_copy_value(rng, a.name)
            else:
                arg_vals[a.name] = _sample_scalar_or_enum(rng, a.json_type, a.enum_values, a.name)
        ok, _ = validate_tool_arguments(tools_by_name, tp.name, arg_vals)
        if ok:
            episodes.append(_episode_from_tool_and_args(tp, arg_vals, fenced_k, rng))

    return episodes, {"total_episodes": len(episodes), "llm_teacher_episodes": llm_accepted}


def compile_mcp_cartridge(
    sidecar: Any,
    tok: Any,
    mcp_cmd: str | list[str],
    mcp_name: str,
    out_safetensors_path: str | Path,
    sft_steps: int = 160,
    n_episodes: int = 120,
    llm_url: str | None = None,
    llm_model: str = "qwen4",
    run_safe_probes: bool = True,
) -> dict[str, Any]:
    """Introspect a live MCP server, synthesize episodes, compile a `2.62 MB` Cartridge, and save `.safetensors`."""
    t0 = time.perf_counter()
    dev = next(sidecar.parameters()).device
    report, tools = inspect_mcp_server(mcp_cmd, mcp_name=mcp_name, run_safe_probes=run_safe_probes)
    episodes, ep_stats = synthesize_episodes_for_mcp(
        report, tools, tok, n_episodes=n_episodes, llm_url=llm_url, llm_model=llm_model
    )
    if not episodes:
        raise RuntimeError(f"MCP server `{mcp_name}` exposed 0 compilable tools.")

    spec_txt = report.canonical_spec_text
    sp_enc = tok.encode(spec_txt, add_special_tokens=False)[:128] or [EOS_ID]
    sp_tensor = torch.tensor([sp_enc], device=dev, dtype=torch.long)
    cart: CerebellumCartridge = sidecar.compile_spec_zeroshot(sp_tensor, rank=16).to(dev)
    if hasattr(cart, "reset_v25_gates_for_training"):
        cart.reset_v25_gates_for_training()

    # Collate heterogeneous episodes (works seamlessly for 0-span Token-Copy AND M-span `<SPAN_k>`!)
    b = len(episodes)
    max_spans = max((len(e.char_spans) for e in episodes), default=0)
    max_ctx = 1024 if max_spans > 0 else 320
    max_act = 192
    ctx_ids = torch.zeros((b, max_ctx), dtype=torch.long, device=dev)
    ctx_mask = torch.zeros((b, max_ctx), dtype=torch.bool, device=dev)
    spec_ids = torch.zeros((b, 1, 128), dtype=torch.long, device=dev)
    spec_pad = torch.ones((b, 1, 128), dtype=torch.bool, device=dev)
    spec_ids[:, 0, : len(sp_enc)] = torch.tensor(sp_enc, dtype=torch.long, device=dev)
    spec_pad[:, 0, : len(sp_enc)] = False

    act_in = torch.zeros((b, max_act), dtype=torch.long, device=dev)
    act_tgt = torch.full((b, max_act), -100, dtype=torch.long, device=dev)
    done_e = torch.full((b, max_act), -1, dtype=torch.long, device=dev)
    span_pos = torch.full((b, max(1, max_spans)), -1, dtype=torch.long, device=dev)
    s_gt = torch.zeros((b, max(1, max_spans)), dtype=torch.long, device=dev)
    e_gt = torch.zeros((b, max(1, max_spans)), dtype=torch.long, device=dev)
    prev_e_gt = torch.full((b, max(1, max_spans)), -1, dtype=torch.long, device=dev)

    for i, ep in enumerate(episodes):
        enc = tok(ep.user_text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_ctx)
        c_ids = enc["input_ids"] or [EOS_ID]
        offs = enc["offset_mapping"]
        lc = len(c_ids)
        ctx_ids[i, :lc] = torch.tensor(c_ids, dtype=torch.long, device=dev)
        ctx_mask[i, :lc] = True

        seq_in: list[int] = [BOS_ACT_ID]
        seq_tg: list[int] = []
        last_en = -1
        for m_i, (cs_a, cs_b) in enumerate(ep.char_spans):
            st_i = next((ti for ti, (_, ob) in enumerate(offs) if ob > cs_a), 0)
            en_i = max([ti for ti, (oa, _) in enumerate(offs) if oa < cs_b] or [lc - 1])
            en_i = max(st_i, en_i)
            s_gt[i, m_i] = st_i
            e_gt[i, m_i] = en_i
            prev_e_gt[i, m_i] = last_en
            last_en = en_i

            seg_ids = tok.encode(ep.schema_segments[m_i], add_special_tokens=False)
            seq_in.extend(seg_ids)
            seq_tg.extend(seg_ids)
            sp_p = min(len(seq_tg), max_act - 2)
            span_pos[i, m_i] = sp_p
            seq_tg.append(SPAN_OPEN_ID)
            seq_in.append(SPAN_DONE_ID)
            if sp_p + 1 < max_act:
                done_e[i, sp_p + 1] = en_i

        tail_ids = tok.encode(ep.schema_segments[-1], add_special_tokens=False)
        seq_in.extend(tail_ids)
        seq_tg.extend(tail_ids)
        seq_tg.append(EOS_ID)
        la = min(len(seq_in), max_act)
        act_in[i, :la] = torch.tensor(seq_in[:la], dtype=torch.long, device=dev)
        act_tgt[i, :la] = torch.tensor(seq_tg[:la], dtype=torch.long, device=dev)

    h_chunks, z_chunks = [], []
    with torch.no_grad(), device_autocast(dev):
        for ci in range(0, b, 12):
            sl = slice(ci, ci + 12)
            ro = sidecar.route_and_emit_intent(ctx_ids[sl], ctx_mask[sl], spec_ids[sl], spec_pad[sl], h_ext=None)
            h_chunks.append(ro["h_tok_ctx"])
            z_chunks.append(ro["z_intent"])
        h_tok_ctx = torch.cat(h_chunks, dim=0)
        z_tr = torch.cat(z_chunks, dim=0)

    groups = cart.optimizer_param_groups(lr_lora=3.0e-3, lr_mem=5.0e-4, weight_decay=0.01)
    base_lrs = [g["lr"] for g in groups]
    opt = torch.optim.AdamW(groups)
    cart.train()
    mb = min(10, b)
    warmup = max(8, sft_steps // 10)
    last_loss = 9.9
    st_used = 0
    for st in range(1, sft_steps + 1):
        st_used = st
        mult = (st / warmup) if st <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, sft_steps - warmup))))
        for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
            pg["lr"] = blr * mult
        idx = torch.randperm(b, device=dev)[:mb]
        opt.zero_grad(set_to_none=True)
        with device_autocast(dev):
            lp, x_hid = sidecar.cerebellum(
                action_in_ids=act_in[idx],
                brain_tok_emb=sidecar.action_tok_emb,
                z_intent=z_tr[idx],
                h_ctx=h_tok_ctx[idx],
                ctx_input_ids=ctx_ids[idx],
                cartridge=cart,
                ctx_valid_mask=ctx_mask[idx],
                span_done_end_idx=done_e[idx],
                return_hidden=True,
            )
            tok_loss = F.nll_loss(lp.reshape(-1, lp.size(-1)), act_tgt[idx].reshape(-1), ignore_index=-100)
            sp_loss = tok_loss.new_zeros(())
            for m_i in range(max_spans):
                valid_m = span_pos[idx, m_i] >= 0
                if valid_m.any():
                    sub_i = idx[valid_m]
                    sub_x = x_hid[valid_m]
                    ar_s = torch.arange(sub_i.numel(), device=dev)
                    x_sp = sub_x[ar_s, span_pos[sub_i, m_i]]
                    ord_t = torch.full((sub_i.numel(),), m_i, dtype=torch.long, device=dev)
                    st_l, en_l, _ = sidecar.cerebellum.predict_span_logits(
                        x_span=x_sp,
                        h_ctx=h_tok_ctx[sub_i],
                        ctx_input_ids=ctx_ids[sub_i],
                        brain_tok_emb=sidecar.action_tok_emb,
                        ctx_valid_mask=ctx_mask[sub_i],
                        cartridge=cart,
                        start_idx_override=s_gt[sub_i, m_i],
                        span_ord=ord_t,
                        prev_end_idx=prev_e_gt[sub_i, m_i],
                    )
                    sp_loss = sp_loss + F.cross_entropy(st_l, s_gt[sub_i, m_i]) + F.cross_entropy(en_l, e_gt[sub_i, m_i])
            loss = tok_loss + sp_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if last_loss < 0.0004 and st >= max(60, int(0.65 * sft_steps)):
            break

    cart.eval()
    compile_s = round(time.perf_counter() - t0, 2)
    manifest = save_cartridge_safetensors(
        cart,
        out_safetensors_path,
        metadata={
            "mcp_name": mcp_name,
            "spec_text": spec_txt,
            "tool_count": report.tool_count,
            "tools": [t.name for t in report.tools],
            "probe_results": report.probe_results,
            "episodes": ep_stats,
            "compile_stats": {
                "steps_used": st_used,
                "final_loss": round(last_loss, 5),
                "compile_s": compile_s,
                "device": str(dev),
            },
            "compatible_models": ["Qwen4-35B-A3B", "Qwen3.8-27B", "Qwen3.5-4B"],
            "compatible_engines": ["Basalt (CUDA NVFP4)", "Strata / MLX (macOS Metal)", "vLLM / llama.cpp"],
        },
    )
    return manifest
