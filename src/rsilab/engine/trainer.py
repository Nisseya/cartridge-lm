"""Generic, research-grade training and evaluation engine for rsilab."""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from rsilab.config import ExperimentConfig
from rsilab.data import IGNORE_INDEX, build_dataloaders
from rsilab.engine.muon import (
    MuonWithAuxAdam,
    cast_muon_params_to_bf16,
    partition_muon_params,
)
from rsilab.kernels import convert_linears_to_fp8_rowwise
from rsilab.models import BaseLM, build_model
from rsilab.utils import (
    JsonlLogger,
    configure_torch_backends,
    console,
    ensure_c_compiler,
    ensure_triton_cache,
    get_autocast_dtype,
    peak_vram_mb,
    resolve_device,
    seed_everything,
)


def _infinite_batches(loader: DataLoader):
    while True:
        yield from loader


def build_optimizer(model: nn.Module, cfg: ExperimentConfig, is_cuda: bool) -> torch.optim.Optimizer:
    """Build AdamW, Muon+AdamW, or BF16+Stochastic-Rounding Muon+FP32-AdamW (`muon_bf16_sr`)."""
    opt_name = cfg.train.optimizer.lower()
    if opt_name in ("muon", "muon_bf16_sr"):
        muon_lr = cfg.train.muon_lr if cfg.train.muon_lr is not None else 2.0 * cfg.train.lr
        groups = partition_muon_params(
            model,
            lr=cfg.train.lr,
            muon_lr=muon_lr,
            weight_decay=cfg.train.weight_decay,
            muon_momentum=cfg.train.muon_momentum,
            betas=(cfg.train.beta1, cfg.train.beta2),
            stochastic_rounding=(opt_name == "muon_bf16_sr"),
        )
        return MuonWithAuxAdam(groups)

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "norm" in name or "emb" in name or "bias" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": cfg.train.weight_decay, "lr_scale": 1.0},
        {"params": no_decay_params, "weight_decay": 0.0, "lr_scale": 1.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=cfg.train.lr,
        betas=(cfg.train.beta1, cfg.train.beta2),
        fused=is_cuda,
    )


def get_lr(step: int, cfg: ExperimentConfig) -> float:
    """Learning rate schedule supporting both `cosine` and `wsd` (Warmup-Stable-Decay)."""
    max_lr = cfg.train.lr
    min_lr = max_lr * cfg.train.min_lr_ratio
    warmup = cfg.train.warmup_steps
    total = max(1, cfg.train.max_steps)

    if warmup > 0 and step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr

    if cfg.train.lr_schedule.lower() == "wsd":
        if cfg.train.wsd_decay_frac <= 0.0:
            return max_lr
        decay_steps = max(1, int(round(total * cfg.train.wsd_decay_frac)))
        decay_start = max(warmup, total - decay_steps)
        if step < decay_start:
            return max_lr
        progress = (step - decay_start) / max(1, total - decay_start)
        # Smooth cosine decay during the final annealing window
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + coeff * (max_lr - min_lr)

    progress = (step - warmup) / max(1, total - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_model(
    model: BaseLM,
    val_loader: DataLoader,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    max_batches: int = 20,
) -> dict[str, float]:
    """Compute validation loss, perplexity, exact token accuracy, and custom model metrics."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_valid = 0
    num_batches = 0
    extra_sums: dict[str, float] = {}

    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
        if autocast_dtype is not None
        else nullcontext()
    )

    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with amp_ctx:
            out = model(x, targets=y)
        if out.loss is None:
            raise ValueError("Model must return a non-None loss when targets are provided.")
        total_loss += float(out.loss.item())

        # Exact token accuracy over non-ignored positions (when full logits returned)
        if out.logits is not None:
            preds = out.logits.argmax(dim=-1)
            valid_mask = y != IGNORE_INDEX
            total_valid += int(valid_mask.sum().item())
            total_correct += int((preds[valid_mask] == y[valid_mask]).sum().item())

        for k, v in out.metrics.items():
            val = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
            extra_sums[k] = extra_sums.get(k, 0.0) + val
        num_batches += 1

    model.train()
    mean_loss = total_loss / max(1, num_batches)
    ppl = math.exp(min(mean_loss, 20.0))
    acc = total_correct / max(1, total_valid)
    metrics: dict[str, float] = {
        "val_loss": mean_loss,
        "val_ppl": ppl,
        "val_acc": acc,
    }
    for k, v in extra_sums.items():
        metrics[f"val_{k}"] = v / max(1, num_batches)
    return metrics


def make_run_dir(cfg: ExperimentConfig) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.train.output_dir) / f"{stamp}_{cfg.train.run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _fmt_eta(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


def _unwrap_model(model: nn.Module) -> nn.Module:
    m = model
    if isinstance(m, DDP):
        m = m.module
    return getattr(m, "_orig_mod", m)


def _setup_ddp() -> tuple[bool, int, int, int]:
    """Detect torchrun DDP environment -> (is_ddp, rank, local_rank, world_size)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0, 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


def train(cfg: ExperimentConfig) -> dict[str, Any]:
    """Run a complete training experiment (single-GPU or torchrun DDP, AdamW or Muon, Cosine or WSD)."""
    is_ddp, rank, local_rank, world_size = _setup_ddp()
    is_master = rank == 0

    resume_ckpt = None
    resume_step = 0
    if cfg.train.resume_from:
        resume_path = Path(cfg.train.resume_from)
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        resume_step = int(resume_ckpt.get("step", 0))
        run_dir = resume_path.parent
        if is_master:
            console.print(f"[bold yellow]Resuming run from:[/bold yellow] {resume_path}")
    else:
        run_dir = make_run_dir(cfg) if is_master else Path(cfg.train.output_dir)

    seed_everything(cfg.train.seed + rank + resume_step * 9973)
    configure_torch_backends(enable_tf32=True)
    dev_info = resolve_device(f"cuda:{local_rank}" if (is_ddp and torch.cuda.is_available()) else cfg.train.device)
    autocast_dtype = get_autocast_dtype(cfg.train.precision, dev_info)

    if is_master:
        cfg.save_yaml(run_dir / "config.yaml")
    jsonl = JsonlLogger(run_dir / "metrics.jsonl") if is_master else None

    tb_writer = None
    if is_master and cfg.train.use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(log_dir=str(run_dir / "tb"))
        except Exception:
            tb_writer = None

    samples_per_step = cfg.train.batch_size * cfg.train.grad_accum_steps * world_size
    start_sample = resume_step * samples_per_step
    train_loader, val_loader = build_dataloaders(
        cfg.data,
        vocab_size=cfg.model.vocab_size,
        batch_size=cfg.train.batch_size,
        seed=cfg.train.seed,
        pin_memory=dev_info.is_cuda,
        start_sample=start_sample,
        rank=rank,
        world_size=world_size,
    )
    if is_master and resume_step > 0:
        ds_len = len(train_loader.dataset)  # type: ignore[arg-type]
        console.print(
            f"[cyan]ResumableShuffleSampler offset={start_sample % max(1, ds_len):,} / {ds_len:,} "
            f"(epoch {start_sample // max(1, ds_len)}, step {resume_step}) — zero data replay.[/cyan]"
        )

    model: nn.Module = build_model(cfg.model).to(dev_info.device)
    param_counts = model.count_parameters()
    flops_per_token = model.estimate_flops_per_token(seq_len=cfg.data.seq_len)

    if cfg.train.init_from and resume_ckpt is None:
        init_path = Path(cfg.train.init_from)
        init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(init_ckpt["model_state_dict"], strict=False)
        if is_master:
            console.print(
                f"[bold magenta]Initialized weights from:[/bold magenta] {init_path} "
                f"(fresh optimizer={cfg.train.optimizer}, schedule={cfg.train.lr_schedule}, "
                f"missing={len(missing)}, unexpected={len(unexpected)})"
            )

    if cfg.train.optimizer.lower() == "muon_bf16_sr":
        bf16_n, fp32_n = cast_muon_params_to_bf16(model)
        if is_master:
            console.print(
                f"[bold cyan]BF16+Stochastic-Rounding Muon enabled:[/bold cyan] "
                f"BF16 hidden matrices={bf16_n/1e6:.1f}M | FP32 aux (emb/PKM/norm)={fp32_n/1e6:.1f}M"
            )

    if cfg.train.use_fp8 and dev_info.is_cuda:
        n_fp8 = convert_linears_to_fp8_rowwise(model, min_dim=1024, use_fast_accum_bwd=False)
        if is_master:
            console.print(
                f"[bold green]Blackwell/Hopper Fused Rowwise FP8 enabled:[/bold green] "
                f"upgraded {n_fp8} large hidden Linear layers to FP8RowwiseLinear (eval stays BF16)"
            )

    if cfg.train.compile_model:
        cc = ensure_c_compiler()
        ensure_triton_cache()
        if cc:
            if is_master:
                console.print(f"[cyan]Compiling model with torch.compile() (CC={cc})...[/cyan]")
            model = torch.compile(model)  # type: ignore[assignment]
        elif is_master:
            console.print(
                "[yellow]Warning: compile_model=True requested, but no C compiler "
                "was found. Falling back to eager mode.[/yellow]"
            )

    if is_ddp:
        model = DDP(model, device_ids=[local_rank] if dev_info.is_cuda else None)

    optimizer = build_optimizer(_unwrap_model(model), cfg, is_cuda=dev_info.is_cuda)
    use_scaler = dev_info.is_cuda and autocast_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    best_val_loss = float("inf")
    if resume_ckpt is not None:
        raw_model = _unwrap_model(model)
        raw_model.load_state_dict(resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        start_step = int(resume_ckpt.get("step", 0))
        prev_metrics = resume_ckpt.get("metrics") or {}
        if "val_loss" in prev_metrics:
            best_val_loss = float(prev_metrics["val_loss"])
        if is_master:
            console.print(f"[yellow]Restored step={start_step}, best_val_loss={best_val_loss:.4f}[/yellow]")

    if dev_info.is_cuda:
        torch.cuda.reset_peak_memory_stats(dev_info.device)

    tokens_per_step = cfg.train.batch_size * cfg.train.grad_accum_steps * cfg.data.seq_len * world_size

    if is_master:
        console.print(
            f"[bold green]Run:[/bold green] {run_dir.name} | "
            f"[bold]Arch:[/bold] {cfg.model.arch} | "
            f"[bold]Opt:[/bold] {cfg.train.optimizer}/{cfg.train.lr_schedule} | "
            f"[bold]Params:[/bold] {param_counts['total']/1e6:.2f}M "
            f"(non-emb {param_counts['non_embedding']/1e6:.2f}M) | "
            f"[bold]Device:[/bold] {dev_info.name} x{world_size} ({cfg.train.precision}) | "
            f"[bold]Tok/step:[/bold] {tokens_per_step:,}"
        )

    amp_ctx = (
        torch.amp.autocast(device_type=dev_info.device.type, dtype=autocast_dtype)
        if autocast_dtype is not None
        else nullcontext()
    )

    batch_iter = _infinite_batches(train_loader)
    last_val: dict[str, float] = {}
    t_start = time.perf_counter()
    t_window = t_start
    tokens_window = 0

    model.train()
    for step in range(start_step + 1, cfg.train.max_steps + 1):
        lr = get_lr(step - 1, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        extra_metrics: dict[str, float] = {}

        for micro in range(cfg.train.grad_accum_steps):
            x, y = next(batch_iter)
            x = x.to(dev_info.device, non_blocking=True)
            y = y.to(dev_info.device, non_blocking=True)
            sync_ctx = (
                model.no_sync()
                if (is_ddp and isinstance(model, DDP) and micro < cfg.train.grad_accum_steps - 1)
                else nullcontext()
            )
            with sync_ctx, amp_ctx:
                out = model(x, targets=y)
                if out.loss is None:
                    raise ValueError("Model returned loss=None during training.")
                total_loss = out.loss
                if out.aux_loss is not None:
                    total_loss = total_loss + out.aux_loss
                scaled_loss = total_loss / cfg.train.grad_accum_steps

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            loss_accum += float(out.loss.item()) / cfg.train.grad_accum_steps
            for k, v in out.metrics.items():
                val = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
                extra_metrics[k] = extra_metrics.get(k, 0.0) + val / cfg.train.grad_accum_steps

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip).item())
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        tokens_seen = step * tokens_per_step
        flops_seen = tokens_seen * flops_per_token
        tokens_window += tokens_per_step

        if is_master and (step == 1 or step % cfg.train.log_interval == 0 or step == cfg.train.max_steps):
            if dev_info.is_cuda:
                torch.cuda.synchronize()
            now = time.perf_counter()
            dt = max(1e-6, now - t_window)
            tok_per_sec = tokens_window / dt
            vram_mb = peak_vram_mb(dev_info.device)
            record: dict[str, Any] = {
                "type": "train",
                "step": step,
                "tokens_seen": tokens_seen,
                "flops_seen": flops_seen,
                "train_loss": loss_accum,
                "grad_norm": grad_norm,
                "lr": lr,
                "tok_per_sec": tok_per_sec,
                "peak_vram_mb": vram_mb,
                "elapsed_s": now - t_start,
                **extra_metrics,
            }
            if jsonl is not None:
                jsonl.log(record)
            if tb_writer is not None:
                tb_writer.add_scalar("train/loss", loss_accum, step)
                tb_writer.add_scalar("train/lr", lr, step)
                tb_writer.add_scalar("train/grad_norm", grad_norm, step)
                tb_writer.add_scalar("perf/tok_per_sec", tok_per_sec, step)

            eta_s = (cfg.train.max_steps - step) * tokens_per_step / max(1.0, tok_per_sec)
            console.print(
                f"step {step:5d}/{cfg.train.max_steps} | "
                f"loss {loss_accum:.4f} | gnorm {grad_norm:.2f} | "
                f"lr {lr:.2e} | {tok_per_sec:,.0f} tok/s | "
                f"vram {vram_mb:.0f} MB | eta {_fmt_eta(eta_s)}"
            )
            t_window = now
            tokens_window = 0

        if is_master and (step % cfg.train.eval_interval == 0 or step == cfg.train.max_steps):
            val_metrics = evaluate_model(
                model=_unwrap_model(model),
                val_loader=val_loader,
                device=dev_info.device,
                autocast_dtype=autocast_dtype,
                max_batches=cfg.train.eval_batches,
            )
            last_val = val_metrics
            elapsed = time.perf_counter() - t_start
            eval_record: dict[str, Any] = {
                "type": "eval",
                "step": step,
                "tokens_seen": tokens_seen,
                "flops_seen": flops_seen,
                "elapsed_s": elapsed,
                "peak_vram_mb": peak_vram_mb(dev_info.device),
                **val_metrics,
            }
            if jsonl is not None:
                jsonl.log(eval_record)
            if tb_writer is not None:
                tb_writer.add_scalar("val/loss", val_metrics["val_loss"], step)
                tb_writer.add_scalar("val/ppl", val_metrics["val_ppl"], step)
                tb_writer.add_scalar("val/acc", val_metrics["val_acc"], step)

            console.print(
                f"[bold cyan]EVAL step {step:5d}[/bold cyan] | "
                f"val_loss {val_metrics['val_loss']:.4f} | "
                f"ppl {val_metrics['val_ppl']:.2f} | "
                f"acc {val_metrics['val_acc']*100:.2f}% | "
                f"flops {flops_seen:.2e}"
            )

            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                _save_checkpoint(run_dir / "best.pt", model, optimizer, step, cfg, val_metrics)

        if is_master and cfg.train.save_interval > 0 and step % cfg.train.save_interval == 0:
            _save_checkpoint(run_dir / "last.pt", model, optimizer, step, cfg, last_val)

        if is_ddp and (step % cfg.train.eval_interval == 0 or step == cfg.train.max_steps):
            dist.barrier()

    total_elapsed = time.perf_counter() - t_start
    total_tokens = cfg.train.max_steps * tokens_per_step
    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_name": cfg.train.run_name,
        "arch": cfg.model.arch,
        "optimizer": cfg.train.optimizer,
        "lr_schedule": cfg.train.lr_schedule,
        "data_source": cfg.data.source,
        "params_total": param_counts["total"],
        "params_non_embedding": param_counts["non_embedding"],
        "steps": cfg.train.max_steps,
        "tokens_seen": total_tokens,
        "flops_seen": total_tokens * flops_per_token,
        "best_val_loss": best_val_loss,
        "final_val_loss": last_val.get("val_loss"),
        "final_val_ppl": last_val.get("val_ppl"),
        "final_val_acc": last_val.get("val_acc"),
        "avg_tok_per_sec": total_tokens / max(1e-6, total_elapsed),
        "peak_vram_mb": peak_vram_mb(dev_info.device),
        "elapsed_s": total_elapsed,
        "device": dev_info.name,
        "world_size": world_size,
        "precision": cfg.train.precision,
    }
    if is_master:
        with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if tb_writer is not None:
            tb_writer.close()
        console.print(
            f"[bold green]Finished![/bold green] best_val_loss={best_val_loss:.4f} | "
            f"final_acc={summary['final_val_acc']*100 if summary['final_val_acc'] is not None else 0:.2f}% | "
            f"elapsed={total_elapsed:.1f}s | saved to [underline]{run_dir}[/underline]"
        )
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()
    return summary


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: ExperimentConfig,
    metrics: dict[str, float],
) -> None:
    raw_model = _unwrap_model(model)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg.to_dict(),
            "metrics": metrics,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)
