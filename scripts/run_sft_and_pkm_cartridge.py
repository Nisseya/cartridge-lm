#!/usr/bin/env python3
"""3-Way Post-Training Experiment on Palier L 203M (`best.pt`, val=2.190):
  1. Base 203M (zero-shot reference)
  2. Frozen-Brain PKM Cartridge (176.5M brain 100% FROZEN -> train ONLY 26.6M `model.pkm`!
     Saves a swappable ~53 MB BF16 cartridge file!)
  3. Full SFT 203M (all weights unfrozen, low LR 6e-5 cosine, ~1.2 epochs)

Dataset (40,000 train + 1,000 held-out val):
  - 50% `iamtarun/python_code_instructions_18k_alpaca` (clean Python coding tasks + solutions)
  - 50% `HuggingFaceTB/smol-smoltalk` (clean conversational Q&A, math, science)
Strict assistant-only cross-entropy loss masking + FineWeb-Edu forgetting check!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from rsilab.config import ExperimentConfig
from rsilab.data.synthetic import IGNORE_INDEX
from rsilab.models import build_model
from rsilab.utils import configure_torch_backends, console, resolve_device

BASE_CKPT = Path("runs/palier_L/20261219_225502_palier_L_ram_cpu_202m_muon_wsd_mtp/best.pt")
VAL_WEB_BIN = Path("data/mix-2.5b-edu-code/val_web.bin")
OUT_ROOT = Path("runs/palier_L/post_train")
EOT = 50256
SEQ_LEN = 512


def format_prompt(user_msg: str) -> str:
    return f"### User:\n{user_msg.strip()}\n\n### Assistant:\n"


class SFTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Pre-tokenized instruction dataset with strict assistant-only loss masking."""

    def __init__(self, pairs: list[tuple[str, str]], enc: tiktoken.Encoding, seq_len: int = SEQ_LEN) -> None:
        self.seq_len = seq_len
        self.samples: list[tuple[list[int], list[int]]] = []
        for u, a in pairs:
            p_ids = enc.encode_ordinary(format_prompt(u))
            a_ids = enc.encode_ordinary(a.strip()) + [EOT]
            full = p_ids + a_ids
            if len(full) < 16 or len(p_ids) >= seq_len - 16:
                continue
            full = full[: seq_len + 1]
            x = full[:-1]
            y = full[1:]
            # Mask user prompt tokens so loss is computed ONLY on assistant output + EOT!
            mask_until = max(0, len(p_ids) - 1)
            y_masked = [IGNORE_INDEX if i < mask_until else tok for i, tok in enumerate(y)]
            self.samples.append((x, y_masked))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x_list, y_list = self.samples[idx]
        x = torch.full((self.seq_len,), EOT, dtype=torch.long)
        y = torch.full((self.seq_len,), IGNORE_INDEX, dtype=torch.long)
        n = len(x_list)
        x[:n] = torch.tensor(x_list, dtype=torch.long)
        y[:n] = torch.tensor(y_list, dtype=torch.long)
        return x, y


def load_sft_splits(enc: tiktoken.Encoding) -> tuple[SFTDataset, SFTDataset, SFTDataset]:
    console.print("[cyan]Loading Python Code (18k) + Smol-SmolTalk (22k) from HuggingFace...[/cyan]")
    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    py_pairs: list[tuple[str, str]] = []
    for row in py_ds:
        inst = str(row.get("instruction", "")).strip()
        inp = str(row.get("input", "")).strip()
        out = str(row.get("output", "")).strip()
        if not inst or not out:
            continue
        user_msg = f"{inst}\n{inp}" if inp else inst
        py_pairs.append((user_msg, out))

    chat_ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    chat_pairs: list[tuple[str, str]] = []
    for row in chat_ds:
        msgs = row.get("messages") or []
        if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
            u = str(msgs[0].get("content", "")).strip()
            a = str(msgs[1].get("content", "")).strip()
            if 10 <= len(u) <= 900 and 15 <= len(a) <= 1800:
                chat_pairs.append((u, a))
        if len(chat_pairs) >= 22_000:
            break

    rng = np.random.default_rng(1337)
    py_idx = rng.permutation(len(py_pairs))
    ch_idx = rng.permutation(len(chat_pairs))
    py_shuf = [py_pairs[int(i)] for i in py_idx]
    ch_shuf = [chat_pairs[int(i)] for i in ch_idx]

    val_py = SFTDataset(py_shuf[:500], enc)
    val_ch = SFTDataset(ch_shuf[:500], enc)
    train_pairs = py_shuf[500:] + ch_shuf[500:]
    rng.shuffle(train_pairs)  # type: ignore[arg-type]
    train_ds = SFTDataset(train_pairs, enc)
    console.print(
        f"[green]SFT splits ready:[/green] train={len(train_ds):,} | "
        f"val_python={len(val_py):,} | val_chat={len(val_ch):,}"
    )
    return train_ds, val_py, val_ch


@torch.no_grad()
def eval_sft(model: torch.nn.Module, ds: Dataset, device: torch.device, batch_size: int = 16) -> dict[str, float]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    losses: list[float] = []
    corr, tot = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x, targets=y)
        losses.append(float(out.loss.item()))
        if out.logits is not None:
            mask = y != IGNORE_INDEX
            corr += int((out.logits.argmax(dim=-1)[mask] == y[mask]).sum().item())
            tot += int(mask.sum().item())
    mean_l = sum(losses) / max(1, len(losses))
    return {"loss": round(mean_l, 4), "ppl": round(math.exp(min(mean_l, 20.0)), 2), "acc_pct": round(100.0 * corr / max(1, tot), 2)}


@torch.no_grad()
def eval_web_forgetting(model: torch.nn.Module, device: torch.device, n_seqs: int = 24) -> float:
    model.eval()
    arr = np.memmap(VAL_WEB_BIN, dtype=np.uint16, mode="r")
    losses = []
    for i in range(n_seqs):
        st = i * 1024
        chunk = torch.from_numpy(np.asarray(arr[st : st + 1025], dtype=np.int64)).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(chunk[:, :-1], targets=chunk[:, 1:])
        losses.append(float(out.loss.item()))
    return round(sum(losses) / len(losses), 4)


@torch.no_grad()
def generate_reply(
    model: torch.nn.Module,
    enc: tiktoken.Encoding,
    user_msg: str,
    device: torch.device,
    max_new_tokens: int = 120,
    temperature: float = 0.5,
    top_k: int = 35,
    rep_penalty: float = 1.12,
) -> str:
    model.eval()
    prompt_ids = enc.encode_ordinary(format_prompt(user_msg))
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    torch.manual_seed(42)
    for _ in range(max_new_tokens):
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x)
        logits = out.logits[:, -1, :].float()
        if rep_penalty > 1.0:
            for tid in set(x[0, -64:].tolist()):
                if logits[0, tid] > 0:
                    logits[0, tid] /= rep_penalty
                else:
                    logits[0, tid] *= rep_penalty
        logits = logits / max(1e-5, temperature)
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        if int(nxt.item()) == EOT:
            break
        x = torch.cat([x, nxt], dim=1)
    return enc.decode(x[0, len(prompt_ids) :].tolist()).strip()


def load_base_model(device: torch.device) -> tuple[torch.nn.Module, ExperimentConfig]:
    ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    # Disable MTP head during SFT so loss is purely assistant next-token cross-entropy
    cfg.model.extra["mtp_weight"] = 0.0
    model = build_model(cfg.model)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(device)
    return model, cfg


def run_finetune(
    label: str,
    train_ds: Dataset,
    val_py: Dataset,
    val_ch: Dataset,
    device: torch.device,
    *,
    pkm_only: bool,
    steps: int,
    lr: float,
    batch_size: int = 16,
    grad_accum: int = 2,
    save_dir: Path,
) -> dict[str, Any]:
    save_dir.mkdir(parents=True, exist_ok=True)
    model, cfg = load_base_model(device)

    if pkm_only:
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("pkm.")
    else:
        for p in model.parameters():
            p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_tot = sum(p.numel() for p in model.parameters())
    console.rule(f"[bold cyan]{label} ({n_train/1e6:.2f}M / {n_tot/1e6:.2f}M trainable, {steps} steps, lr={lr:.1e})[/bold cyan]")

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0 if pkm_only else 0.05, betas=(0.9, 0.95), fused=(device.type == "cuda"))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    it = iter(loader)

    t0 = time.perf_counter()
    warmup = min(80, steps // 10)
    best_comb = float("inf")

    model.train()
    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.08 + 0.46 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x, targets=y)
                loss = out.loss / grad_accum
            loss.backward()
            loss_acc += float(out.loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step % 300 == 0 or step == steps:
            vp = eval_sft(model, val_py, device)
            vc = eval_sft(model, val_ch, device)
            comb = 0.5 * (vp["loss"] + vc["loss"])
            console.print(
                f"  step {step:4d}/{steps} | train={loss_acc:.4f} | "
                f"val_py=[green]{vp['loss']:.4f} ({vp['acc_pct']}%)[/green] | "
                f"val_chat=[cyan]{vc['loss']:.4f} ({vc['acc_pct']}%)[/cyan] | {time.perf_counter()-t0:.0f}s"
            )
            if comb < best_comb:
                best_comb = comb
                if pkm_only:
                    # Save swappable 53 MB BF16 PKM cartridge!
                    cart_sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.pkm.state_dict().items()}
                    torch.save({"pkm_state_dict": cart_sd, "step": step, "val_py": vp, "val_chat": vc}, save_dir / "pkm_cartridge.pt")
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "config": cfg.to_dict(),
                        "metrics": {"val_loss": comb, "val_py": vp["loss"], "val_chat": vc["loss"]},
                    },
                    save_dir / "best.pt",
                )
            model.train()

    # Reload best and measure FineWeb forgetting + sample replies
    best_ckpt = torch.load(save_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device).eval()
    vp = eval_sft(model, val_py, device)
    vc = eval_sft(model, val_ch, device)
    vw = eval_web_forgetting(model, device)
    dt = time.perf_counter() - t0

    del model, opt
    torch.cuda.empty_cache()
    return {
        "trainable_params": n_train,
        "train_s": round(dt, 1),
        "val_python_sft": vp,
        "val_chat_sft": vc,
        "val_fineweb_forgetting": vw,
        "best_ckpt": str(save_dir / "best.pt"),
    }


def main() -> None:
    configure_torch_backends(True)
    dev = resolve_device("auto")
    enc = tiktoken.get_encoding("gpt2")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    train_ds, val_py, val_ch = load_sft_splits(enc)
    report: dict[str, Any] = {"models": {}, "samples": {}}

    # 1. Base 203M zero-shot reference
    console.rule("[bold cyan]0. Base 203M Reference (step 28500, before post-training)[/bold cyan]")
    base_m, _ = load_base_model(dev.device)
    base_vp = eval_sft(base_m, val_py, dev.device)
    base_vc = eval_sft(base_m, val_ch, dev.device)
    base_vw = eval_web_forgetting(base_m, dev.device)
    report["models"]["base_203m"] = {
        "trainable_params": 0,
        "val_python_sft": base_vp,
        "val_chat_sft": base_vc,
        "val_fineweb_forgetting": base_vw,
    }
    console.print(
        f"  [bold]Base 203M[/bold] | val_py={base_vp['loss']:.4f} ({base_vp['acc_pct']}%) | "
        f"val_chat={base_vc['loss']:.4f} ({base_vc['acc_pct']}%) | fineweb={base_vw:.4f}"
    )

    test_prompts = [
        "Write a Python function `binary_search(arr, target)` that returns the index of target in a sorted list or -1 if not found.",
        "Write a Python function `is_prime(n)` that returns True if n is a prime number and False otherwise.",
        "Explain simply how DNA replication works in cells.",
        "Solve the quadratic equation x^2 - 5x + 6 = 0 step by step.",
        "What is a hash table and why is lookup O(1) on average?",
    ]
    report["samples"]["base_203m"] = {p: generate_reply(base_m, enc, p, dev.device) for p in test_prompts}
    del base_m
    torch.cuda.empty_cache()

    # 2. Frozen-Brain PKM Cartridge (train ONLY 26.6M PKM, 176.5M brain 100% frozen!)
    pkm_dir = OUT_ROOT / "pkm_cartridge_python_chat"
    report["models"]["pkm_cartridge_26m"] = run_finetune(
        "1. Frozen-Brain PKM Cartridge (ONLY 26.6M PKM trained!)",
        train_ds, val_py, val_ch, dev.device,
        pkm_only=True, steps=1200, lr=1.5e-3, batch_size=16, grad_accum=2, save_dir=pkm_dir,
    )

    # 3. Full SFT 203M (all weights unfrozen)
    sft_dir = OUT_ROOT / "sft_full_203m_python_chat"
    report["models"]["full_sft_203m"] = run_finetune(
        "2. Full SFT 203M (all weights unfrozen, Python + SmolTalk)",
        train_ds, val_py, val_ch, dev.device,
        pkm_only=False, steps=1500, lr=6.0e-5, batch_size=16, grad_accum=2, save_dir=sft_dir,
    )

    # Generate side-by-side replies for PKM Cartridge & Full SFT
    for key, ckpt_path in [("pkm_cartridge_26m", pkm_dir / "best.pt"), ("full_sft_203m", sft_dir / "best.pt")]:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = build_model(ExperimentConfig.from_dict(ck["config"]).model)
        m.load_state_dict(ck["model_state_dict"])
        m.to(dev.device).eval()
        report["samples"][key] = {p: generate_reply(m, enc, p, dev.device) for p in test_prompts}
        del m
        torch.cuda.empty_cache()

    out_json = OUT_ROOT / "post_train_comparison.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\n[bold green]ALL DONE! Saved 3-way comparison to {out_json}[/bold green]")


if __name__ == "__main__":
    main()
