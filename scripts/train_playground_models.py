#!/usr/bin/env python3
"""Train & save 3 fast Rich Mini-Python v2 checkpoints for the interactive Playground App (~2.5 min).

Saves to `runs/playground_py/`:
  - baseline_8L.pt        (8x Full Attention)
  - qwen4_hybrid_8L.pt    (6x Householder Exact-WY DeltaNet + 2x GQA)
  - ram_cpu_cross_mod.pt  (4x Dedicated Householder DeltaNet RAM + Cross-MoD CPU x3 + Coda)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from explore_ram_cpu import MiniPythonV2Dataset
from rd_round1_deltanet import DeltaNetBlockV2
from rd_round2_arch import CrossMoDBlockV2
from rsilab.data.synthetic import IGNORE_INDEX
from rsilab.models.layers import RMSNorm, RotaryEmbedding
from rsilab.utils import configure_torch_backends, console, resolve_device

OUT_DIR = Path("runs/playground_py")


class PlaygroundPythonModel(torch.nn.Module):
    """Self-contained model class shared cleanly between training and playground serving."""

    def __init__(self, arch: str, vocab_size: int, d_model: int = 256, n_head: int = 4, d_ff: int = 688) -> None:
        super().__init__()
        self.arch = arch
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_head = n_head
        self.d_ff = d_ff

        self.tok_emb = torch.nn.Embedding(vocab_size, d_model)
        self.rope = RotaryEmbedding(d_model // n_head, 2048, theta=100000.0)
        self.final_norm = RMSNorm(d_model)
        self.lm_head = torch.nn.Linear(d_model, vocab_size, bias=False)

        if arch == "baseline_8L":
            self.blocks = torch.nn.ModuleList([
                DeltaNetBlockV2(d_model, n_head, d_ff, use_attention=True)
                for _ in range(8)
            ])
        elif arch == "qwen4_hybrid_8L":
            self.blocks = torch.nn.ModuleList([
                DeltaNetBlockV2(d_model, n_head, d_ff, use_attention=((i + 1) % 4 == 0), kernel_mode="householder")
                for i in range(8)
            ])
        elif arch == "ram_cpu_cross_mod":
            self.ram_blocks = torch.nn.ModuleList([
                DeltaNetBlockV2(d_model, n_head, d_ff, use_attention=False, kernel_mode="householder")
                for _ in range(4)
            ])
            self.cpu_block = CrossMoDBlockV2(d_model, n_head, d_ff)
            self.routers = torch.nn.ModuleList([torch.nn.Linear(d_model, 1) for _ in range(2)])
            self.step_emb = torch.nn.Embedding(3, d_model)
            torch.nn.init.zeros_(self.step_emb.weight)
            self.loop_mod = torch.nn.Parameter(torch.zeros(3, 6, d_model))
            self.ram_gate = torch.nn.Parameter(torch.full((3,), 0.15))
            self.coda = CrossMoDBlockV2(d_model, n_head, d_ff)
        else:
            raise ValueError(arch)

        self.lm_head.weight = self.tok_emb.weight

    def forward(
        self, x: torch.Tensor, return_routing: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[list[int]]]:
        _, t = x.shape
        h = self.tok_emb(x)
        cos, sin = self.rope(t, h.dtype)
        routed_sets: list[list[int]] = []

        if self.arch in ("baseline_8L", "qwen4_hybrid_8L"):
            for blk in self.blocks:
                h = blk(h, cos, sin)
        else:
            for blk in self.ram_blocks:
                h = blk(h, cos, sin)
            h_ram = h
            for k, cap in enumerate([1.0, 0.5, 0.25]):
                mod = self.loop_mod[k].to(h.dtype)
                if k == 0:
                    h = self.cpu_block(h, h, cos, sin, cos, sin, q_positions=None, adaln=mod)
                else:
                    t_cap = max(1, int(round(t * cap)))
                    r = self.routers[k - 1](h).squeeze(-1)
                    _, idx = torch.topk(r, k=t_cap, dim=1, sorted=False)
                    idx, _ = torch.sort(idx, dim=1)
                    if return_routing:
                        routed_sets.append(idx[0].detach().cpu().tolist())
                    w = torch.sigmoid(torch.gather(r, 1, idx)).unsqueeze(-1).to(h.dtype)
                    idx_e = idx.unsqueeze(-1).expand(-1, -1, self.d_model)
                    h_sub = torch.gather(h, 1, idx_e)
                    ram_sub = torch.gather(h_ram, 1, idx_e)
                    cos_s = cos[0, 0][idx].unsqueeze(1)
                    sin_s = sin[0, 0][idx].unsqueeze(1)
                    hw = h_sub + self.ram_gate[k].to(h.dtype) * ram_sub + self.step_emb.weight[k].to(h.dtype)
                    hw = self.cpu_block(hw, h, cos_s, sin_s, cos, sin, q_positions=idx, adaln=mod)
                    h = h.scatter_add(1, idx_e, w * (hw - h_sub))
            h = self.coda(h, h, cos, sin, cos, sin, q_positions=None)

        logits = self.lm_head(self.final_norm(h))
        if return_routing:
            return logits, routed_sets
        return logits


def main() -> None:
    configure_torch_backends(True)
    dev = resolve_device("auto")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = MiniPythonV2Dataset(num_samples=80_000, seq_len=512, n_lines=24, eval_final_only=False, seed=401)
    val24 = MiniPythonV2Dataset(num_samples=256, seq_len=512, n_lines=24, eval_final_only=False, seed=7201)
    val48 = MiniPythonV2Dataset(num_samples=128, seq_len=1024, n_lines=48, eval_final_only=False, seed=7202)

    steps = 1500
    batch_size = 32
    lr = 1.5e-3
    meta: dict = {}

    for arch in ["baseline_8L", "qwen4_hybrid_8L", "ram_cpu_cross_mod"]:
        ckpt_path = OUT_DIR / f"{arch}.pt"
        torch.manual_seed(42)
        model = PlaygroundPythonModel(arch, vocab_size=train_ds.vocab_size).to(dev.device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
        it = iter(loader)
        t0 = time.perf_counter()
        model.train()
        for step in range(steps):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            x, y = x.to(dev.device, non_blocking=True), y.to(dev.device, non_blocking=True)
            if step < 60:
                cur_lr = lr * (step + 1) / 60
            else:
                prog = (step - 60) / max(1, steps - 60)
                cur_lr = lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.device.type, dtype=torch.bfloat16, enabled=dev.device.type == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE_INDEX)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        dt = time.perf_counter() - t0
        model.eval()
        scores = {}
        with torch.no_grad():
            for label, ds, bs in [("L24_id", val24, 32), ("L48_ood", val48, 16)]:
                corr, tot = 0, 0
                for x, y in DataLoader(ds, batch_size=bs, shuffle=False):
                    x, y = x.to(dev.device), y.to(dev.device)
                    with torch.amp.autocast(device_type=dev.device.type, dtype=torch.bfloat16, enabled=dev.device.type == "cuda"):
                        logits = model(x)
                    mask = y != IGNORE_INDEX
                    corr += int((logits.argmax(dim=-1)[mask] == y[mask]).sum().item())
                    tot += int(mask.sum().item())
                scores[label] = round(100.0 * corr / max(1, tot), 2)

        params = sum(p.numel() for p in model.parameters())
        torch.save(
            {
                "arch": arch,
                "vocab": MiniPythonV2Dataset.VOCAB,
                "d_model": 256,
                "n_head": 4,
                "d_ff": 688,
                "params": params,
                "scores": scores,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            },
            ckpt_path,
        )
        meta[arch] = {"params": params, "train_s": round(dt, 1), "scores": scores}
        console.print(f"[bold]{arch:18s}[/bold] ({params/1e6:.2f}M, {dt:5.1f}s) | 24L: [green]{scores['L24_id']:.2f}%[/green] | 48L OOD: [cyan]{scores['L48_ood']:.2f}%[/cyan] -> {ckpt_path}")
        del model
        torch.cuda.empty_cache()

    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
