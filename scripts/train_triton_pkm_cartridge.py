#!/usr/bin/env python3
"""Option 2: Train a swappable 51 MB Frozen-Brain PKM Cartridge on `kernel-ds-5b/stage3_verified`.

Freezes 100% of the 176.5M Palier L 203M backbone (`best.pt`) and trains ONLY the 26.6M
`model.pkm` cold memory module on `data/kernel-ds-5b/curated/stage3_verified/*.jsonl.zst`
(Triton kernels, KernelBook, drkernel-coldstart, DeepSeek roofline/GPU blocks).

Evaluates 3 swappable cartridges on the EXACT SAME frozen 176.5M brain:
  1. Base 203M (pretraining PKM)
  2. Python/Chat PKM Cartridge (`pkm_cartridge.pt`)
  3. Triton/GPU Kernels PKM Cartridge (`pkm_cartridge_triton.pt`)
on:
  - `data/kernel-ds-5b/eval/val_stage3_00000.jsonl.zst` (strict held-out Triton/GPU/roofline)
  - `data/kernel-ds-5b/eval/kernelbench_holdout_00000.jsonl.zst` (250 strict KernelBench problems)
  - `data/mix-2.5b-edu-code/val_web.bin` (FineWeb-Edu forgetting check)
"""

from __future__ import annotations

import glob
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import zstandard as zstd

from rsilab.config import ExperimentConfig
from rsilab.models import build_model
from rsilab.utils import configure_torch_backends, console, resolve_device

BASE_CKPT = Path("runs/palier_L/20261219_225502_palier_L_ram_cpu_202m_muon_wsd_mtp/best.pt")
PY_CARTRIDGE = Path("runs/palier_L/post_train/pkm_cartridge_python_chat/pkm_cartridge.pt")
VAL_WEB_BIN = Path("data/mix-2.5b-edu-code/val_web.bin")
STAGE3_GLOB = "data/kernel-ds-5b/curated/stage3_verified/*.jsonl.zst"
VAL_STAGE3_PATH = Path("data/kernel-ds-5b/eval/val_stage3_00000.jsonl.zst")
VAL_KB_PATH = Path("data/kernel-ds-5b/eval/kernelbench_holdout_00000.jsonl.zst")
OUT_DIR = Path("runs/palier_L/post_train/pkm_cartridge_triton")
OUT_CARTRIDGE = OUT_DIR / "pkm_cartridge.pt"
OUT_JSON = OUT_DIR / "triton_cartridge_eval.json"

EOT = 50256
SEQ_LEN = 1024
BATCH_SIZE = 8
GRAD_ACCUM = 8  # 65,536 tokens/step
MAX_STEPS = 500  # ~32.8M tokens (~5-6 min on RTX 5080 with Triton Exact-WY!)
WARMUP_STEPS = 40
MAX_LR = 1.5e-3
MIN_LR = 1.5e-4


def load_zst_texts(paths: list[str]) -> list[str]:
    texts: list[str] = []
    dctx = zstd.ZstdDecompressor()
    for p in paths:
        with open(p, "rb") as f, dctx.stream_reader(f) as reader:
            stream = io.TextIOWrapper(reader, encoding="utf-8")
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = str(obj.get("text", "")).strip()
                if txt:
                    texts.append(txt)
    return texts


def encode_packed_tokens(texts: list[str], enc: tiktoken.Encoding) -> np.ndarray:
    t0 = time.perf_counter()
    # Batch multithreaded tokenization via tiktoken Rust backend
    batch_size = 2048
    chunks: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = enc.encode_ordinary_batch(batch, num_threads=16)
        flat: list[int] = []
        for ids in encoded:
            flat.extend(ids)
            flat.append(EOT)
        chunks.append(np.asarray(flat, dtype=np.uint16))
    arr = np.concatenate(chunks) if chunks else np.empty((0,), dtype=np.uint16)
    console.print(
        f"[dim]Tokenized {len(texts):,} docs -> {len(arr):,} GPT-2 tokens in {time.perf_counter()-t0:.1f}s[/dim]"
    )
    return arr


@torch.no_grad()
def eval_token_array(
    model: torch.nn.Module,
    tokens: np.ndarray,
    device: torch.device,
    seq_len: int = SEQ_LEN,
    batch_size: int = 8,
    max_batches: int = 40,
) -> dict[str, float]:
    model.eval()
    n_seqs = min((len(tokens) - 1) // seq_len, max_batches * batch_size)
    if n_seqs <= 0:
        return {"loss": float("nan"), "ppl": float("nan"), "acc": float("nan"), "seqs": 0}
    total_loss = 0.0
    total_correct = 0
    total_toks = 0
    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        xs = []
        ys = []
        for idx in range(start, end):
            off = idx * seq_len
            chunk = tokens[off : off + seq_len + 1].astype(np.int64)
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        x = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(ys)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, targets=y)
        n_t = y.numel()
        total_loss += float(out.loss.item()) * n_t
        if out.logits is not None:
            preds = out.logits.argmax(dim=-1)
            total_correct += int((preds == y).sum().item())
        total_toks += n_t
    avg_loss = total_loss / max(1, total_toks)
    return {
        "loss": avg_loss,
        "ppl": math.exp(min(avg_loss, 20.0)),
        "acc": total_correct / max(1, total_toks),
        "seqs": n_seqs,
    }


@torch.no_grad()
def sample_text(
    model: torch.nn.Module,
    enc: tiktoken.Encoding,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 140,
) -> str:
    model.eval()
    ids = enc.encode_ordinary(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x[:, -SEQ_LEN:])
        logits = out.logits[:, -1, :].float()
        # Mild repetition penalty + greedy/low-temp decode for reproducible comparison
        recent = set(x[0, -48:].tolist())
        for tok_id in recent:
            if logits[0, tok_id] > 0:
                logits[0, tok_id] /= 1.12
            else:
                logits[0, tok_id] *= 1.12
        next_tok = int(logits.argmax(dim=-1).item())
        if next_tok == EOT:
            break
        x = torch.cat([x, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)
    return enc.decode(x[0, len(ids) :].tolist())


def load_base_model(device: torch.device) -> tuple[torch.nn.Module, ExperimentConfig, dict[str, Any]]:
    ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    cfg.model.extra["mtp_weight"] = 0.0  # PKM cartridge training focuses purely on next-token CE
    cfg.model.extra["use_chunked_ce"] = True
    model = build_model(cfg.model)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(device)
    return model, cfg, ckpt


def evaluate_all(
    model: torch.nn.Module,
    val_s3: np.ndarray,
    val_kb: np.ndarray,
    val_web: np.ndarray,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    return {
        "val_stage3": eval_token_array(model, val_s3, device, max_batches=40),
        "kernelbench_holdout": eval_token_array(model, val_kb, device, max_batches=40),
        "val_fineweb_edu": eval_token_array(model, val_web, device, max_batches=40),
    }


def main() -> None:
    configure_torch_backends(True)
    device = resolve_device("cuda").device
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")

    console.print("[bold cyan]Loading & tokenizing kernel-ds-5b stage3_verified + eval splits...[/bold cyan]")
    train_files = sorted(glob.glob(STAGE3_GLOB))
    train_texts = load_zst_texts(train_files)
    rng = np.random.default_rng(42)
    rng.shuffle(train_texts)
    train_tokens = encode_packed_tokens(train_texts, enc)

    val_s3_tokens = encode_packed_tokens(load_zst_texts([str(VAL_STAGE3_PATH)]), enc)
    val_kb_tokens = encode_packed_tokens(load_zst_texts([str(VAL_KB_PATH)]), enc)
    val_web_tokens = np.memmap(VAL_WEB_BIN, dtype=np.uint16, mode="r")

    # 1. Load frozen-backbone 203M model and evaluate Base + Python Cartridge
    model, cfg, _ = load_base_model(device)
    base_pkm_state = {k: v.detach().cpu().clone() for k, v in model.pkm.state_dict().items()}

    console.print("\n[bold]Evaluating Base 203M (pretraining PKM)...[/bold]")
    eval_base = evaluate_all(model, val_s3_tokens, val_kb_tokens, val_web_tokens, device)
    console.print(f"  Base 203M: {eval_base}")

    eval_py_cart: dict[str, Any] = {}
    if PY_CARTRIDGE.exists():
        console.print("[bold]Evaluating existing Python/Chat PKM Cartridge (51 MB)...[/bold]")
        py_sd = torch.load(PY_CARTRIDGE, map_location=device, weights_only=False)
        model.pkm.load_state_dict(py_sd["pkm_state_dict"])
        eval_py_cart = evaluate_all(model, val_s3_tokens, val_kb_tokens, val_web_tokens, device)
        console.print(f"  Python Cartridge: {eval_py_cart}")
        # Restore Base PKM before training Triton Cartridge
        model.pkm.load_state_dict(base_pkm_state)

    prompts = [
        "import triton\nimport triton.language as tl\n\n@triton.jit\ndef fused_rmsnorm_kernel(",
        "<|concept_start|>\n<|meta|>domain=gpu_kernels; topic=roofline_arithmetic_intensity<|/meta|>\n<|intuition|>\n",
    ]
    base_samples = {p[:48]: sample_text(model, enc, p, device) for p in prompts}

    # 2. Freeze 100% of the 176.5M brain; train ONLY 26.6M `model.pkm`!
    total_params = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.pkm.parameters():
        p.requires_grad_(True)
    pkm_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - pkm_params
    console.print(
        f"\n[bold green]Training Frozen-Brain Triton PKM Cartridge:[/bold green] "
        f"trainable={pkm_params/1e6:.2f}M ({100*pkm_params/total_params:.1f}%) | "
        f"frozen={frozen_params/1e6:.2f}M (100% untouched!)"
    )

    opt = torch.optim.AdamW(
        [p for p in model.pkm.parameters() if p.requires_grad],
        lr=MAX_LR,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=True,
    )
    compiled = torch.compile(model)

    n_train_max = len(train_tokens) - SEQ_LEN - 1
    best_val_s3 = eval_base["val_stage3"]["loss"]
    best_pkm_sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.pkm.state_dict().items()}
    history: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    for step in range(1, MAX_STEPS + 1):
        # Cosine LR with warmup
        if step <= WARMUP_STEPS:
            lr = MAX_LR * (step / WARMUP_STEPS)
        else:
            prog = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
            lr = MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(GRAD_ACCUM):
            starts = rng.integers(0, n_train_max, size=BATCH_SIZE)
            batch_np = np.stack([train_tokens[s : s + SEQ_LEN + 1] for s in starts]).astype(np.int64)
            x = torch.from_numpy(batch_np[:, :-1]).to(device, non_blocking=True)
            y = torch.from_numpy(batch_np[:, 1:]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = compiled(x, targets=y)
                loss = out.loss / GRAD_ACCUM
            loss.backward()
            step_loss += float(loss.item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.pkm.parameters(), 1.0).item())
        opt.step()

        if step % 50 == 0 or step == 1:
            elapsed = time.perf_counter() - t_start
            tok_seen = step * BATCH_SIZE * SEQ_LEN * GRAD_ACCUM
            tok_s = tok_seen / max(elapsed, 1e-6)
            console.print(
                f"  step {step:4d}/{MAX_STEPS} | loss={step_loss:.4f} | lr={lr:.2e} | "
                f"gnorm={gnorm:.3f} | {tok_s:,.0f} tok/s | {tok_seen/1e6:.1f}M tok"
            )

        if step % 125 == 0 or step == MAX_STEPS:
            ev = evaluate_all(model, val_s3_tokens, val_kb_tokens, val_web_tokens, device)
            s3_l = ev["val_stage3"]["loss"]
            kb_l = ev["kernelbench_holdout"]["loss"]
            web_l = ev["val_fineweb_edu"]["loss"]
            console.print(
                f"  [yellow]EVAL step {step}[/yellow] | val_stage3={s3_l:.4f} ({ev['val_stage3']['acc']*100:.1f}%) | "
                f"kernelbench={kb_l:.4f} ({ev['kernelbench_holdout']['acc']*100:.1f}%) | "
                f"fineweb={web_l:.4f}"
            )
            history.append({"step": step, "train_loss": step_loss, "eval": ev})
            if s3_l < best_val_s3:
                best_val_s3 = s3_l
                best_pkm_sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.pkm.state_dict().items()}

    train_secs = time.perf_counter() - t_start
    # Load best cartridge weights & save swappable ~51 MB BF16 file
    model.pkm.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in best_pkm_sd.items()})
    torch.save(
        {
            "name": "triton_gpu_kernels_pkm_cartridge",
            "base_checkpoint": str(BASE_CKPT),
            "trainable_params": pkm_params,
            "frozen_params": frozen_params,
            "tokens_trained": MAX_STEPS * BATCH_SIZE * SEQ_LEN * GRAD_ACCUM,
            "train_seconds": train_secs,
            "pkm_state_dict": best_pkm_sd,
        },
        OUT_CARTRIDGE,
    )
    cart_mb = OUT_CARTRIDGE.stat().st_size / (1024 * 1024)
    eval_triton = evaluate_all(model, val_s3_tokens, val_kb_tokens, val_web_tokens, device)
    triton_samples = {p[:48]: sample_text(model, enc, p, device) for p in prompts}

    # Verify 0.000000 forgetting when unplugged!
    model.pkm.load_state_dict(base_pkm_state)
    eval_unplugged = eval_token_array(model, val_web_tokens, device, max_batches=40)

    report = {
        "cartridge_path": str(OUT_CARTRIDGE),
        "cartridge_size_mb": round(cart_mb, 2),
        "train_tokens": MAX_STEPS * BATCH_SIZE * SEQ_LEN * GRAD_ACCUM,
        "train_seconds": round(train_secs, 1),
        "throughput_tok_s": round((MAX_STEPS * BATCH_SIZE * SEQ_LEN * GRAD_ACCUM) / train_secs, 1),
        "eval_base_203m": eval_base,
        "eval_python_cartridge": eval_py_cart,
        "eval_triton_cartridge": eval_triton,
        "eval_unplugged_fineweb": eval_unplugged,
        "history": history,
        "samples_base": base_samples,
        "samples_triton_cartridge": triton_samples,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"\n[bold green]Saved {OUT_CARTRIDGE} ({cart_mb:.1f} MB) + {OUT_JSON} in {train_secs:.1f}s![/bold green]")


if __name__ == "__main__":
    main()
