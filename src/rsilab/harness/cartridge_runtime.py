"""CartridgeRuntime: single-load 1B BF16 core with <25 ms PKM / LoRA / Hybrid cartridge hot-swapping."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from rsilab.config import ExperimentConfig
from rsilab.models import build_model

TARGET_LINEAR_SUFFIXES = (".q_proj", ".k_proj", ".v_proj", ".o_proj", ".w_gate_up", ".w_down")


class RuntimeLoRALinear(nn.Module):
    """Lightweight hot-swappable LoRA wrapper around a frozen base Linear."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.lora_A = nn.Parameter(
            torch.zeros(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype),
            requires_grad=False,
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype),
            requires_grad=False,
        )
        self.enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        return out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


class CartridgeRuntime:
    """Loads Cartridge-LM 1.0B once in BF16 (~2 GB VRAM) and hot-swaps PKM / LoRA cartridges."""

    def __init__(
        self,
        base_ckpt: Path | str,
        tokenizer_json: Path | str = "data/kernel-ds-15b-smollm2/tokenizer/tokenizer.json",
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.tok = Tokenizer.from_file(str(tokenizer_json))
        self.eos_id = self.tok.token_to_id("<|endoftext|>")
        if self.eos_id is None:
            self.eos_id = 0

        ckpt = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        self.cfg = ExperimentConfig.from_dict(ckpt["config"])
        self.cfg.model.extra["mtp_weight"] = 0.0
        self.cfg.model.extra["use_chunked_ce"] = False
        self.cfg.model.extra["gradient_checkpointing"] = False

        self.model = build_model(self.cfg.model)
        sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
        self.model.load_state_dict(sd, strict=False)
        self.model.to(device=self.device, dtype=torch.bfloat16)
        self.model.eval()

        # Backup base PKM on CPU for exact 0% forgetting restore
        self._base_pkm_sd: dict[str, torch.Tensor] | None = (
            {k: v.detach().cpu().clone() for k, v in self.model.pkm.state_dict().items()}
            if getattr(self.model, "pkm", None) is not None
            else None
        )
        self._lora_attached_cfg: tuple[int, int, int] | None = None
        self.active_pkm: str | None = None
        self.active_lora: str | None = None

    def mount_pkm(self, cartridge_path: Path | str) -> float:
        """Hot-swap a 73.7 MB PKM cartridge onto the frozen backbone. Returns swap time in ms."""
        if getattr(self.model, "pkm", None) is None:
            raise RuntimeError("Model has no PKM module.")
        t0 = time.perf_counter()
        blob = torch.load(cartridge_path, map_location="cpu", weights_only=False)
        pkm_sd = blob["pkm_state_dict"] if "pkm_state_dict" in blob else blob
        casted = {k: v.to(device=self.device, dtype=torch.bfloat16) for k, v in pkm_sd.items()}
        self.model.pkm.load_state_dict(casted, strict=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.active_pkm = Path(cartridge_path).name
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def unmount_pkm(self) -> float:
        """Restore exact base PKM weights (0.000% forgetting). Returns swap time in ms."""
        if self._base_pkm_sd is None:
            return 0.0
        t0 = time.perf_counter()
        casted = {k: v.to(device=self.device, dtype=torch.bfloat16) for k, v in self._base_pkm_sd.items()}
        self.model.pkm.load_state_dict(casted, strict=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.active_pkm = None
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def _ensure_lora_slots(self, cpu_rank: int, ram_rank: int, ram_start_layer: int) -> None:
        key = (cpu_rank, ram_rank, ram_start_layer)
        if self._lora_attached_cfg == key:
            return
        if self._lora_attached_cfg is not None:
            # Unwrap existing slots first so new rank geometry attaches cleanly
            for name, m in list(self.model.named_modules()):
                if isinstance(m, RuntimeLoRALinear):
                    parent_name, attr = name.rsplit(".", 1)
                    setattr(self.model.get_submodule(parent_name), attr, m.base)
        targets: list[tuple[str, int]] = []
        for name, mod in self.model.named_modules():
            if not isinstance(mod, nn.Linear) or not name.endswith(TARGET_LINEAR_SUFFIXES):
                continue
            if name.startswith(("cpu_block.", "coda.")):
                targets.append((name, cpu_rank))
            elif name.startswith("ram_blocks."):
                parts = name.split(".")
                if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) >= ram_start_layer:
                    targets.append((name, ram_rank))
        for full_name, r in targets:
            parent_name, attr = full_name.rsplit(".", 1)
            parent = self.model.get_submodule(parent_name)
            setattr(parent, attr, RuntimeLoRALinear(getattr(parent, attr), rank=r, alpha=float(2 * r)))
        self._lora_attached_cfg = key

    def mount_lora(self, lora_path: Path | str) -> float:
        """Hot-swap a portable LoRA adapter onto the frozen backbone. Returns swap time in ms."""
        t0 = time.perf_counter()
        blob = torch.load(lora_path, map_location="cpu", weights_only=False)
        lcfg = blob["lora_config"]
        self._ensure_lora_slots(
            int(lcfg["cpu_rank"]),
            int(lcfg["ram_rank"]),
            int(lcfg["ram_start_layer"]),
        )
        sd = blob["lora_state_dict"]
        for name, m in self.model.named_modules():
            if isinstance(m, RuntimeLoRALinear):
                m.lora_A.data.copy_(sd[f"{name}.lora_A"].to(device=self.device, dtype=torch.bfloat16))
                m.lora_B.data.copy_(sd[f"{name}.lora_B"].to(device=self.device, dtype=torch.bfloat16))
                m.enabled = True
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.active_lora = Path(lora_path).name
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def unmount_lora(self) -> float:
        """Disable active LoRA adapter (bit-exact base restoration). Returns ms."""
        t0 = time.perf_counter()
        for m in self.model.modules():
            if isinstance(m, RuntimeLoRALinear):
                m.enabled = False
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.active_lora = None
        return round((time.perf_counter() - t0) * 1000.0, 2)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 220,
        temperature: float = 0.0,
        top_k: int = 40,
        rep_penalty: float = 1.05,
        stop_strings: list[str] | None = None,
        seed: int | None = None,
        max_ctx: int = 2048,
        include_stop: bool = False,
    ) -> dict[str, Any]:
        if seed is not None:
            torch.manual_seed(seed)
        ids = self.tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        amp = torch.amp.autocast(self.device.type, dtype=torch.bfloat16)
        stops = stop_strings or []
        gen_ids: list[int] = []
        t0 = time.perf_counter()

        for step in range(max_new_tokens):
            with amp:
                logits = self.model(x[:, -max_ctx:]).logits[:, -1, :].float()
            if rep_penalty > 1.0 and gen_ids:
                for tid in set(x[0, -48:].tolist()):
                    logits[0, tid] = logits[0, tid] / rep_penalty if logits[0, tid] > 0 else logits[0, tid] * rep_penalty
            if temperature <= 1e-5:
                nxt = int(logits.argmax(dim=-1).item())
            else:
                logits = logits / temperature
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
                nxt = int(torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).item())
            if nxt == self.eos_id:
                break
            gen_ids.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=self.device)], dim=1)
            if stops and step >= 2 and step % 2 == 0:
                partial = self.tok.decode(gen_ids)
                if any(st in partial for st in stops):
                    break

        dt = time.perf_counter() - t0
        raw = self.tok.decode(gen_ids)
        earliest = len(raw)
        matched_stop = ""
        for st in stops:
            idx = raw.find(st)
            if idx != -1 and idx < earliest:
                earliest = idx
                matched_stop = st
        text = raw[: earliest + (len(matched_stop) if (include_stop and matched_stop) else 0)]
        return {
            "text": text,
            "tokens": len(gen_ids),
            "seconds": round(dt, 2),
            "tok_s": round(len(gen_ids) / max(dt, 1e-6), 1),
            "active_pkm": self.active_pkm,
            "active_lora": self.active_lora,
        }
