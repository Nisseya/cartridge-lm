#!/usr/bin/env python3
"""High-concurrency DeepSeek (OpenRouter / DeepSeek API) synthesis with strict USD cap & sliding window.

High-ROI modes:
  1. `git_perf`   : Reverse-engineer `<|analysis|> + <|plan|>` from real OSS Python/Triton/DS perf diffs.
  2. `concepts`   : Distill arXiv elite papers & tech blogs/books/docs into Cold Memory `<|concept_start|>` cards.
  3. `kernelbook` : Enrich real `GPUMODE/KernelBook` PyTorch->Triton pairs with roofline analysis & tiling plans.

Features:
  - Continuous sliding-window `ThreadPoolExecutor` (`FIRST_COMPLETED`, default `--workers 48`) — zero batch stragglers!
  - Automatic retry with exponential backoff on HTTP 429 / 5xx / transient network errors.
  - Graceful `SIGTERM` / `SIGINT` handling so `.jsonl.zst` shards ALWAYS flush & close cleanly.
  - Hard `--max-usd` cost ceiling + resumable per-tag JSONL cache (`--cache-tag`, `--skip-first`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from schema import (
    DEFAULT_DATA_ROOT,
    DatasetRecord,
    ZstdShardWriter,
    content_hash,
    format_concept_block,
    format_reasoning_block,
    iter_shard_dir,
    load_dotenv,
)

# Exact USD pricing per 1M tokens (OpenRouter live catalog)
MODEL_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "deepseek/deepseek-v4.1-flash-1214": (0.034, 0.600),
    "deepseek/deepseek-v4.1-flash": (0.050, 0.480),
    "deepseek/deepseek-v4-flash": (0.090, 0.180),
    "deepseek/deepseek-v4-pro": (0.881, 1.508),
    "deepseek/deepseek-v4-pro-0813": (0.550, 2.000),
    "deepseek/deepseek-v3.2": (0.260, 0.380),
    "deepseek/deepseek-r1-0528": (0.500, 2.150),
    "deepseek/deepseek-r1": (0.550, 2.190),
    "deepseek/deepseek-chat": (0.260, 1.030),
    "deepseek/deepseek-chat-v3-0324": (0.250, 1.000),
    "deepseek-reasoner": (0.550, 2.190),
    "deepseek-chat": (0.270, 1.100),
}

GIT_PERF_SYSTEM_PROMPT = """You are a principal GPU kernel & Python/Data Science performance engineer.
Given a real open-source commit (commit message + unified diff + code), first judge whether it is a genuine
performance, memory, GPU/Triton kernel, numerical precision, or algorithmic optimization (NOT a CI/API-compat/refactor-only patch).
Return strictly valid JSON with keys:
- "is_relevant_opt": boolean (true ONLY for genuine perf/kernel/memory/numerical/algo optimizations)
- "pattern": short snake_case optimization pattern (e.g., "fused_swiglu_fp32_round_once", "polars_lazy_pushdown", "numpy_zero_copy")
- "problem": string — clear, self-contained statement of the original bottleneck / task (3-6 lines)
- "analysis": string — detailed roofline / memory-bandwidth / numerical / algorithmic complexity diagnosis (numbered points separated by newlines)
- "plan": string — step-by-step optimization transformation plan (numbered points separated by newlines)
- "expected_gain": string — concise summary of memory/FLOPs/latency/accuracy impact
Do NOT invent nonexistent APIs. Stay 100% faithful to the actual diff provided."""

CONCEPT_SYSTEM_PROMPT = """You are a systems ML & GPU optimization professor building a high-density
Cold Memory Knowledge Bank for a specialized reasoning model.
Given an excerpt from a technical paper, blog, or course, distill ONE crystal-clear atomic concept card.
Return strictly valid JSON with keys:
- "is_relevant": boolean (true if the excerpt contains substantial ML/GPU/kernel/math/data-science technical content)
- "topic": string — concise snake_case identifier (e.g., "online_softmax_flashattention", "roofline_arithmetic_intensity")
- "domain": one of ["ml_paper", "triton_kernel", "pytorch_opt", "ds_opt", "tech_blog"]
- "intuition": string — clear first-principles explanation of the mechanism and problem solved
- "math_and_cost": string — exact equations (LaTeX), memory complexity, HBM traffic / FLOPs, arithmetic intensity
- "pattern_code": string — minimal, idiomatic, runnable Python/PyTorch/Triton/NumPy snippet illustrating the core idea
- "takeaways": string — 3-5 crisp engineering rules-of-thumb / failure modes to avoid (bullet points separated by newlines)."""

KERNELBOOK_SYSTEM_PROMPT = """You are a principal Triton/GPU kernel compiler engineer.
Given a real PyTorch module and its equivalent fused Triton GPU implementation, reconstruct the deep
roofline, memory-hierarchy, fusion, and tiling reasoning that justifies the Triton kernel.
Return strictly valid JSON with keys:
- "is_relevant": boolean (true if this contains a meaningful non-trivial Triton kernel optimization)
- "pattern": short snake_case kernel pattern (e.g., "fused_pointwise_reduction", "tiled_matmul_epilogue", "coalesced_row_norm")
- "analysis": string — roofline FLOPs/Bytes, HBM read/write reduction from operator fusion, coalescing/masking, numerical precision (numbered points separated by newlines)
- "plan": string — grid decomposition, program_id mapping, BLOCK_SIZE/tiling strategy, boundary masking, memory layout (numbered points separated by newlines)
- "expected_gain": string — concise summary of eliminated intermediate HBM passes and kernel launch savings.
Stay 100% faithful to the actual PyTorch and Triton code provided."""


def _as_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        return "\n".join(str(x).strip() for x in val if str(x).strip())
    return str(val).strip()


def call_chat_api(
    *,
    api_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    timeout_s: int = 120,
    max_retries: int = 4,
) -> tuple[str, str, int, int]:
    """Call OpenAI-compatible chat completions endpoint with exponential backoff on 429/5xx."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    raw_body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/local-rsilab",
        "X-Title": "rsilab-dataset-builder",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(api_url, data=raw_body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]["message"]
            content = choice.get("content") or ""
            reasoning = choice.get("reasoning") or choice.get("reasoning_content") or ""
            usage = data.get("usage") or {}
            return content, reasoning, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep((2.0**attempt) + random.uniform(0.2, 1.0))
                continue
            raise
        except Exception as e:
            last_err = e
            if attempt + 1 < max_retries:
                time.sleep((1.5**attempt) + random.uniform(0.1, 0.6))
                continue
            raise
    assert last_err is not None
    raise last_err


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_p, out_p = MODEL_PRICING_USD_PER_M.get(model, (0.034, 0.600))
    return (prompt_tokens * in_p + completion_tokens * out_p) / 1_000_000.0


def load_done_ids(cache_dir: Path, mode: str) -> set[str]:
    done: set[str] = set()
    for cf in sorted(cache_dir.glob(f"cache_{mode}*.jsonl")):
        with cf.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["src_id"])
                except Exception:
                    continue
    return done


def build_prompt_for_record(mode: str, rec: dict[str, Any]) -> tuple[str, str] | None:
    if mode == "git_perf":
        meta = rec.get("meta") or {}
        diff = meta.get("diff") or rec.get("text", "")[:7000]
        msg = meta.get("commit_msg", "")
        repo = meta.get("repo", "")
        path = meta.get("path", "")
        user_p = (
            f"Repository: {repo}\nFile: {path}\nCommit message:\n{msg}\n\n"
            f"Unified diff:\n```diff\n{diff[:6500]}\n```"
        )
        return GIT_PERF_SYSTEM_PROMPT, user_p

    if mode == "concepts":
        text = rec.get("text", "")
        if len(text) < 600:
            return None
        user_p = f"Source: {rec.get('source', '')}\n\nExcerpt:\n{text[:9000]}"
        return CONCEPT_SYSTEM_PROMPT, user_p

    if mode == "kernelbook":
        text = rec.get("text", "")
        if "@triton.jit" not in text and "tl.load" not in text:
            return None
        user_p = f"KernelBook PyTorch -> Triton pair:\n\n{text[:10_000]}"
        return KERNELBOOK_SYSTEM_PROMPT, user_p

    return None


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="High-concurrency DeepSeek dataset enrichment with strict USD cap.")
    parser.add_argument("--mode", choices=["git_perf", "concepts", "kernelbook"], required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_ROOT / "raw" / "deepseek_enriched")
    parser.add_argument("--provider", choices=["openrouter", "deepseek"], default="openrouter")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-items", type=int, default=50)
    parser.add_argument("--skip-first", type=int, default=0, help="Skip first N matching records (useful for parallel non-overlapping runs)")
    parser.add_argument("--max-usd", type=float, default=1.0, help="Hard USD budget ceiling")
    parser.add_argument("--workers", type=int, default=48, help="Concurrent API requests in sliding window")
    parser.add_argument("--cache-tag", type=str, default="", help="Optional suffix for dedicated cache file")
    parser.add_argument("--only-cold-eligible", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.provider == "openrouter":
        api_url = "https://openrouter.ai/api/v1/chat/completions"
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        model = args.model or "deepseek/deepseek-v4.1-flash-1214"
    else:
        api_url = "https://api.deepseek.com/v1/chat/completions"
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        model = args.model or "deepseek-chat"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag_s = f"_{args.cache_tag}" if args.cache_tag else ""
    cache_file = args.out_dir / f"cache_{args.mode}{tag_s}.jsonl"
    done_ids = load_done_ids(args.out_dir, args.mode)

    candidates: list[tuple[dict[str, Any], str, str]] = []
    skipped_offset = 0
    for rec in iter_shard_dir(args.input_dir):
        if rec.get("id") in done_ids:
            continue
        if args.only_cold_eligible and not rec.get("cold_memory_eligible"):
            continue
        built = build_prompt_for_record(args.mode, rec)
        if built is None:
            continue
        if skipped_offset < args.skip_first:
            skipped_offset += 1
            continue
        candidates.append((rec, built[0], built[1]))
        if len(candidates) >= args.max_items:
            break

    est_in_tok = sum(len(s) + len(u) for _, s, u in candidates) // 4
    est_out_tok = len(candidates) * 900
    est_usd = estimate_cost_usd(model, est_in_tok, est_out_tok)
    print(
        f"[deepseek:{args.mode}{tag_s}] {len(candidates)} items queued (cached={len(done_ids)}, skip={args.skip_first}) | "
        f"model={model} | workers={args.workers} | est_in={est_in_tok/1e6:.2f}M tok | "
        f"est_cost=${est_usd:.3f} (cap=${args.max_usd:.2f})",
        flush=True,
    )
    if args.dry_run or not candidates:
        return
    if not api_key:
        raise SystemExit(
            f"Missing API key env var ({'OPENROUTER_API_KEY' if args.provider == 'openrouter' else 'DEEPSEEK_API_KEY'})."
        )

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    spent_usd = 0.0
    n_ok = 0
    n_done = 0
    n_err = 0
    t0 = time.perf_counter()

    def _work(item: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
        rec, sys_p, usr_p = item
        content, reasoning, pt, ct = call_chat_api(
            api_url=api_url,
            api_key=api_key,
            model=model,
            system_prompt=sys_p,
            user_prompt=usr_p,
        )
        return {"rec": rec, "content": content, "reasoning": reasoning, "pt": pt, "ct": ct}

    run_prefix = f"deepseek_{args.mode}{tag_s}_{time.strftime('%Y%m%d_%H%M%S')}"
    mode_out_dir = args.out_dir / args.mode
    cand_iter = iter(candidates)
    in_flight: set[Future[dict[str, Any]]] = set()

    def _submit_more(ex: ThreadPoolExecutor) -> None:
        while not stop_requested and spent_usd < args.max_usd and len(in_flight) < args.workers:
            nxt = next(cand_iter, None)
            if nxt is None:
                break
            in_flight.add(ex.submit(_work, nxt))

    with (
        ZstdShardWriter(mode_out_dir, prefix=run_prefix) as writer,
        cache_file.open("a", encoding="utf-8") as f_cache,
        ThreadPoolExecutor(max_workers=args.workers) as ex,
    ):
        _submit_more(ex)
        last_log = time.perf_counter()

        while in_flight:
            done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done_futs:
                n_done += 1
                try:
                    res = fut.result()
                except urllib.error.HTTPError as e:
                    n_err += 1
                    if e.code == 402:
                        print("  [STOP] HTTP 402 Payment Required (OpenRouter credits exhausted). Stopping cleanly.", flush=True)
                        stop_requested = True
                        continue
                    if n_err <= 10 or n_err % 25 == 0:
                        print(f"  [WARN] API error #{n_err}: {e}", flush=True)
                    continue
                except Exception as e:
                    n_err += 1
                    if n_err <= 10 or n_err % 25 == 0:
                        print(f"  [WARN] API error #{n_err}: {e}", flush=True)
                    continue

                cost = estimate_cost_usd(model, res["pt"], res["ct"])
                spent_usd += cost
                parsed = extract_json_object(res["content"])
                src_rec = res["rec"]
                if not parsed:
                    continue

                if args.mode == "git_perf":
                    if parsed.get("is_relevant_opt") is False:
                        f_cache.write(json.dumps({"src_id": src_rec["id"], "skipped": True, "cost_usd": cost}) + "\n")
                        continue
                    meta = src_rec.get("meta") or {}
                    diff_block = f"```diff\n{meta.get('diff', '')}\n```"
                    if meta.get("after_code"):
                        diff_block += f"\n\nOptimized code:\n```python\n{meta['after_code']}\n```"
                    analysis = _as_text(parsed.get("analysis", ""))
                    if res["reasoning"]:
                        analysis = f"{analysis}\n\nDetailed reasoning notes:\n{res['reasoning'][:2500]}"
                    text = format_reasoning_block(
                        domain="git_perf_diff",
                        pattern=_as_text(parsed.get("pattern", "python_perf")),
                        problem=_as_text(parsed.get("problem", "")),
                        analysis=analysis,
                        plan=_as_text(parsed.get("plan", "")),
                        solution=diff_block,
                        verify=f"oss_commit={meta.get('repo', '')}@{str(meta.get('commit', ''))[:10]} | {_as_text(parsed.get('expected_gain', ''))}",
                        hw="oss_production",
                        verified=False,
                    )
                    out_rec = DatasetRecord(
                        id=f"ds_git_{content_hash(src_rec['id'] + text[:128])}",
                        text=text,
                        source=f"deepseek:{args.mode}:{model}",
                        stage="stage3_verified",
                        domain="git_perf_diff",
                        kind="reasoning_block",
                        license=src_rec.get("license", "open-weights"),
                        verified=False,
                        overlaps_kernelbench=False,
                        cold_memory_eligible=True,
                        meta={"src_id": src_rec["id"], "model": model, "cost_usd": round(cost, 6)},
                    )
                elif args.mode == "kernelbook":
                    if parsed.get("is_relevant") is False:
                        f_cache.write(json.dumps({"src_id": src_rec["id"], "skipped": True, "cost_usd": cost}) + "\n")
                        continue
                    orig = src_rec.get("text", "")
                    m_prob = re.search(r"<\|problem\|>\s*(.*?)\s*<\|/problem\|>", orig, re.DOTALL)
                    m_sol = re.search(r"<\|solution\|>\s*(.*?)\s*<\|/solution\|>", orig, re.DOTALL)
                    prob_s = m_prob.group(1) if m_prob else orig[:3000]
                    sol_s = m_sol.group(1) if m_sol else orig[3000:10000]
                    text = format_reasoning_block(
                        domain="triton_kernel",
                        pattern=_as_text(parsed.get("pattern", "triton_fused_kernel")),
                        problem=prob_s,
                        analysis=_as_text(parsed.get("analysis", "")),
                        plan=_as_text(parsed.get("plan", "")),
                        solution=sol_s,
                        verify=f"source=GPUMODE/KernelBook | {_as_text(parsed.get('expected_gain', ''))}",
                        hw="gpu",
                        verified=True,
                    )
                    out_rec = DatasetRecord(
                        id=f"ds_kb_{content_hash(src_rec['id'] + text[:128])}",
                        text=text,
                        source=f"deepseek:{args.mode}:{model}",
                        stage="stage3_verified",
                        domain="triton_kernel",
                        kind="reasoning_block",
                        license="MIT",
                        verified=True,
                        overlaps_kernelbench=False,
                        cold_memory_eligible=True,
                        meta={"src_id": src_rec["id"], "model": model, "cost_usd": round(cost, 6)},
                    )
                else:
                    if parsed.get("is_relevant") is False:
                        f_cache.write(json.dumps({"src_id": src_rec["id"], "skipped": True, "cost_usd": cost}) + "\n")
                        continue
                    text = format_concept_block(
                        topic=_as_text(parsed.get("topic", "ml_systems_concept")),
                        source_ref=str(src_rec.get("source", "")),
                        domain=_as_text(parsed.get("domain", "cold_concept")),
                        intuition=_as_text(parsed.get("intuition", "")),
                        math_and_cost=_as_text(parsed.get("math_and_cost", "")),
                        pattern_code=_as_text(parsed.get("pattern_code", "")),
                        takeaways=_as_text(parsed.get("takeaways", "")),
                    )
                    out_rec = DatasetRecord(
                        id=f"ds_con_{content_hash(src_rec['id'] + text[:128])}",
                        text=text,
                        source=f"deepseek:{args.mode}:{model}",
                        stage="stage3_verified",
                        domain="cold_concept",
                        kind="concept_block",
                        license="open-weights",
                        verified=False,
                        overlaps_kernelbench=False,
                        cold_memory_eligible=True,
                        meta={"src_id": src_rec["id"], "model": model, "cost_usd": round(cost, 6)},
                    )
                out_rec.finalize()
                writer.write(out_rec)
                f_cache.write(json.dumps({"src_id": src_rec["id"], "out_id": out_rec.id, "cost_usd": cost}) + "\n")
                n_ok += 1

            f_cache.flush()
            now = time.perf_counter()
            if now - last_log >= 10.0:
                rate = n_done / max(1e-3, now - t0)
                writer.write_progress(
                    status="running",
                    extra={
                        "spent_usd": round(spent_usd, 4),
                        "max_usd": args.max_usd,
                        "model": model,
                        "mode": args.mode,
                        "done": n_done,
                        "queued": len(candidates),
                        "rate_per_s": round(rate, 2),
                    },
                )
                print(
                    f"  [deepseek:{args.mode}{tag_s}] {n_done}/{len(candidates)} done ({n_ok} kept, {n_err} err) | "
                    f"{rate:.1f} req/s | spent=${spent_usd:.3f} / ${args.max_usd:.2f}",
                    flush=True,
                )
                last_log = now

            _submit_more(ex)

        stats_p = writer.write_stats(
            {"spent_usd": round(spent_usd, 4), "n_ok": n_ok, "n_done": n_done, "n_err": n_err, "model": model}
        )
        print(
            f"[deepseek:{args.mode}{tag_s}] DONE in {time.perf_counter()-t0:.1f}s -> "
            f"{n_ok} blocks ({n_done} reqs, {n_err} err) | spent=${spent_usd:.4f} | stats={stats_p}",
            flush=True,
        )


if __name__ == "__main__":
    main()
