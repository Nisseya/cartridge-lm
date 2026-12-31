"""BF16 `.safetensors` Checkpoint & Hugging Face Model-Group I/O for `Cartridge-LM v2.4`.

Zero `pickle` (`torch.load` arbitrary code execution): both the shared Universal Sidecar
(`sidecar.safetensors`) and every 2.62 MB Motor Cartridge (`<mcp>.safetensors`) serialize as
pure BF16 `safetensors` accompanied by clean JSON metadata.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from cartridge_lm.device import resolve_amp_dtype, resolve_device
from rsilab.models.brain_cerebellum import CerebellumCartridge
from rsilab.models.sidecar_cerebellum import ExternalBrainSidecar


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_bundle_path(path_or_repo_id: str | Path) -> Path:
    """Resolve a local bundle directory OR download a Hugging Face repo ID (`org/model`)."""
    p = Path(path_or_repo_id)
    if p.exists():
        return p
    repo_str = str(path_or_repo_id)
    if "/" in repo_str and not repo_str.startswith((".", "/")):
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(repo_id=repo_str)
        return Path(local_dir)
    raise FileNotFoundError(f"Bundle path or Hugging Face repo not found: {path_or_repo_id}")


def save_sidecar_safetensors(
    sidecar: ExternalBrainSidecar,
    out_dir: str | Path,
    tokenizer_src_dir: str | Path | None = None,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export Universal Sidecar (`v2.4`) in BF16 `.safetensors` + `config.json` + `tokenizer/`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors_bf16: dict[str, torch.Tensor] = {}
    for k, v in sidecar.state_dict().items():
        if k == "core.brain.lm_head.weight":
            # Tied with `core.brain.tok_emb.weight` (`tie_embeddings=True`): omit duplicate 88 MB tensor!
            continue
        t = v.detach().cpu().contiguous()
        if t.is_floating_point() and k != "no_tool_margin":
            t = t.to(torch.bfloat16)
        tensors_bf16[k] = t

    st_path = out / "sidecar.safetensors"
    save_file(
        tensors_bf16,
        str(st_path),
        metadata={"format": "pt", "architecture": "CartridgeLM-Sidecar-v2.4", "dtype": "bfloat16"},
    )

    if tokenizer_src_dir is not None:
        tok_src = Path(tokenizer_src_dir)
        tok_dst = out / "tokenizer"
        if tok_src.exists() and tok_src.resolve() != tok_dst.resolve():
            if tok_dst.exists():
                shutil.rmtree(tok_dst)
            shutil.copytree(tok_src, tok_dst)

    cfg = {
        "architecture": "CartridgeLM-Sidecar-v2.4",
        "version": "2.4.0",
        "d_ext": sidecar.d_ext,
        "d_action_emb": sidecar.d_action_emb,
        "d_cer": sidecar.d_cer,
        "cer_layers": sidecar.cer_layers,
        "cer_heads": sidecar.cer_heads,
        "cer_kv_heads": sidecar.cer_kv_heads,
        "cer_ff": sidecar.cer_ff,
        "m_spec_slots": sidecar.m_spec_slots,
        "ntk_base_seq_len": int(sidecar.core.brain.rope.ntk_base_seq_len or 1024),
        "no_tool_margin_tau": float(sidecar.no_tool_margin.item()),
        "compatible_engines": [
            "Basalt v0.12+ (NVIDIA Blackwell NVFP4 — Linux/Windows/DGX Spark)",
            "Strata / MLX / llama.cpp (macOS Apple Silicon Metal Unified Memory)",
            "vLLM / SGLang / any OpenAI-compatible /v1/chat/completions server",
        ],
        "compatible_world_brains": ["Qwen4-35B-A3B", "Qwen3.8-27B", "Qwen3.5-4B", "OpenAI-compatible LLMs"],
        "sidecar_size_mb": round(st_path.stat().st_size / 1e6, 2),
        "sidecar_sha256": _sha256_file(st_path),
    }
    if extra_config:
        cfg.update(extra_config)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg


def load_sidecar_safetensors(
    bundle_dir_or_repo: str | Path,
    device: str | torch.device = "auto",
) -> tuple[ExternalBrainSidecar, Any, dict[str, Any]]:
    """Load Universal Sidecar + Action Tokenizer onto `cuda`, `mps` (Mac Metal), or `cpu`."""
    bdir = resolve_bundle_path(bundle_dir_or_repo)
    dev = resolve_device(str(device)) if not isinstance(device, torch.device) else device
    cfg_path = bdir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    sidecar = ExternalBrainSidecar(d_ext=int(cfg.get("d_ext", 2560)))
    st_path = bdir / "sidecar.safetensors"
    sd = load_file(str(st_path), device="cpu")
    missing_k, unexpected_k = sidecar.load_state_dict(sd, strict=False)
    if unexpected_k or [k for k in missing_k if k != "core.brain.lm_head.weight"]:
        raise RuntimeError(f"Unexpected safetensors state_dict mismatch: missing={missing_k}, unexpected={unexpected_k}")
    sidecar.core.brain.lm_head.weight = sidecar.core.brain.tok_emb.weight

    work_dt = resolve_amp_dtype(dev) if dev.type != "cpu" else torch.float32
    sidecar = sidecar.to(device=dev)
    sidecar.core.brain.to(work_dt)
    sidecar.eval()
    sidecar.freeze_base_sidecar()

    tok_dir = bdir / "tokenizer"
    tok = AutoTokenizer.from_pretrained(str(tok_dir if tok_dir.exists() else bdir))
    return sidecar, tok, cfg


def save_cartridge_safetensors(
    cartridge: CerebellumCartridge,
    out_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a single `2.62 MB` MCP Motor Cartridge in BF16 `.safetensors` + `.json` manifest."""
    out_p = Path(out_path)
    if out_p.suffix != ".safetensors":
        out_p = out_p.with_suffix(".safetensors")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    tensors_bf16 = {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in cartridge.state_dict().items()}
    str_meta = {"format": "pt", "architecture": "CartridgeLM-MCP-Cartridge-v2.4", "rank": str(cartridge.rank)}
    if metadata and "mcp_name" in metadata:
        str_meta["mcp_name"] = str(metadata["mcp_name"])
    save_file(tensors_bf16, str(out_p), metadata=str_meta)

    d_kv = cartridge.sa_k[0].up.out_features
    manifest: dict[str, Any] = {
        "architecture": "CartridgeLM-MCP-Cartridge-v2.4",
        "d_brain": cartridge.d_brain,
        "d_cer": cartridge.d_cer,
        "n_layers": cartridge.n_layers,
        "d_ff": cartridge.d_ff,
        "rank": cartridge.rank,
        "m_spec_slots": cartridge.m_spec_slots,
        "d_kv": d_kv,
        "size_bytes": out_p.stat().st_size,
        "size_mb": round(out_p.stat().st_size / 1e6, 2),
        "sha256": _sha256_file(out_p),
    }
    if metadata:
        manifest.update(metadata)
    out_p.with_suffix(".json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


_OPTIONAL_V25_CARTRIDGE_KEYS = {
    "copy_shift_gate.weight",
    "copy_shift_gate.bias",
    "tok_shift_filter.weight",
    "tok_shift_filter.bias",
    "span_cursor_proj.weight",
    "span_lookahead_proj.down.weight",
    "span_lookahead_proj.up.weight",
}


def load_cartridge_safetensors(
    cartridge_path: str | Path,
    device: str | torch.device = "auto",
) -> tuple[CerebellumCartridge, dict[str, Any]]:
    """Load a `2.63 MB` `.safetensors` MCP Cartridge (`v2.4` or `v2.5`) onto `cuda`, `mps`, or `cpu`."""
    cp = Path(cartridge_path)
    if cp.is_dir():
        cands = sorted(cp.glob("*.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No .safetensors cartridge inside {cp}")
        cp = cands[0]
    meta_p = cp.with_suffix(".json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

    dev = resolve_device(str(device)) if not isinstance(device, torch.device) else device
    cart = CerebellumCartridge(
        d_brain=int(meta.get("d_brain", 896)),
        d_cer=int(meta.get("d_cer", 512)),
        n_layers=int(meta.get("n_layers", 5)),
        d_ff=int(meta.get("d_ff", 1408)),
        rank=int(meta.get("rank", 16)),
        m_spec_slots=int(meta.get("m_spec_slots", 96)),
        d_kv=int(meta.get("d_kv", 128)),
    )
    sd = load_file(str(cp), device="cpu")
    missing_k, unexpected_k = cart.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing_k if k not in _OPTIONAL_V25_CARTRIDGE_KEYS]
    if bad_missing or unexpected_k:
        raise RuntimeError(
            f"Cartridge state_dict mismatch for {cp.name}: missing={bad_missing}, unexpected={unexpected_k}"
        )
    cart = cart.to(device=dev)
    cart.eval()
    return cart, meta
