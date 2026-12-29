#!/usr/bin/env python3
"""Export `Cartridge-LM v2.4` Checkpoints into a Clean BF16 `.safetensors` Hugging Face Model Collection.

Generates `release/hf_collection/`:
  1. `cartridge-lm-qwen4-v2.4/` — Complete ready-to-run Qwen4 bundle (`sidecar.safetensors` + `tokenizer/` + all `2.65 MB` cartridges).
  2. `per_mcp_repos/cartridge-qwen4-<mcp>/` — Individual `2.65 MB` per-Model × per-MCP repos ready to group inside a
     Hugging Face Collection (`Nisseya/cartridge-lm-qwen4`), plus an opt-in `--push` publisher (dry-run by default).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from cartridge_lm.checkpoint import save_cartridge_safetensors, save_sidecar_safetensors
from rsilab.data.v23_mcp_generators import MCP_ORDER_6, load_v23_6mcp_specs
from rsilab.models.sidecar_cerebellum import ExternalBrainSidecar
from scripts.run_sidecar_qwen4_35b_basalt import ACT_TOK_DIR

V23_BENCH_DIR = Path("runs/v23_bench")
RELEASE_ROOT = Path("release/hf_collection")

MCP_DESCRIPTIONS: dict[str, dict[str, object]] = {
    "dwa": {
        "title": "Marp / Headless Chromium Executive Slide Decks (`dwa`)",
        "mode": "token_pointer_induction_shift",
        "bench": "15/15 Suite-1 holdouts · 11/12 zero-error non-IT decks (-67.5% Qwen4-35B tokens, 18x fewer CSS errors)",
    },
    "typst": {
        "title": "Typst Scientific PDF Document Compiler (`typst`)",
        "mode": "token_pointer_induction_shift",
        "bench": "15/15 Suite-1 live PDF compilation holdouts · 0 Qwen4-35B decode tokens",
    },
    "sql": {
        "title": "Multi-Table SQLite Analytics (`sql`)",
        "mode": "token_pointer_induction_shift",
        "bench": "15/15 Suite-1 live SQLite query holdouts · 0 Qwen4-35B decode tokens",
    },
    "git": {
        "title": "Git Repository Operations (`git`)",
        "mode": "token_pointer_induction_shift",
        "bench": "15/15 Suite-1 live sandboxed Git holdouts · 0 Qwen4-35B decode tokens",
    },
    "codefs": {
        "title": "Multi-Span Python Module & Test Runner (`codefs` v2.4 All-Span)",
        "mode": "all_span_m3_bracket_matched",
        "bench": "15/15 Suite-1 · 12/12 STD-12 lossless · 6/6 XL-6 lossless (vs 0/6 Raw 35B JSON) · 8/8 XXL up to 6,125 tokens in 35 steps",
    },
    "dataops": {
        "title": "6-Argument Structured CSV Aggregation (`dataops`)",
        "mode": "token_pointer_induction_shift",
        "bench": "15/15 Suite-1 live 6-argument CSV aggregation holdouts · 0 Qwen4-35B decode tokens",
    },
}


def _build_main_model_card(sidecar_mb: float, cart_sizes: dict[str, float]) -> str:
    rows = "\n".join(
        f"| `{m}` | `{cart_sizes[m]:.2f} MB` | {MCP_DESCRIPTIONS[m]['mode']} | {MCP_DESCRIPTIONS[m]['bench']} |"
        for m in MCP_ORDER_6
    )
    return f"""---
license: other
license_name: uoal-copyleft-1.1
library_name: cartridge-lm
tags:
  - mcp
  - tool-calling
  - qwen4
  - basalt
  - strata
  - nvfp4
  - apple-silicon
  - agents
---

# Cartridge-LM (`v2.4`) — Qwen4 Sidecar & `2.6 MB` MCP Motor Cartridges

Frozen World Brains (`Qwen4-35B-A3B` with **0% tool docs in prompt** and **97.8% multi-turn KV-cache preservation across tool switches**) paired with hot-swappable **`2.65 MB` BF16 `.safetensors` MCP Motor Cartridges**.

- **Linux / Windows NVIDIA Blackwell (`RTX 5080 / 5090 / DGX Spark`)**: co-resident alongside **`Basalt` `NVFP4`** (`~390–500 tok/s`, `647.8 MB` Sidecar VRAM).
- **macOS Apple Silicon (`M1 / M2 / M3 / M4` Unified Memory)**: runs natively on PyTorch **`mps`** (Metal) or `cpu` alongside **`Strata`**, **`MLX`**, or **`llama.cpp`** OpenAI endpoints (zero Triton dependency).

## Included Files
- `sidecar.safetensors` (`{sidecar_mb:.1f} MB` BF16, zero pickle) + `tokenizer/` + `config.json`
- `cartridges/<mcp>.safetensors` (`6` verified MCP Cartridges + `typst_v2` hot-patch):

| Cartridge | Disk Size (BF16) | Decoder Mechanism | Live Benchmark (`Qwen4-35B-NVFP4` + Real Stdio MCP) |
| --- | ---: | --- | --- |
{rows}

## 15-Line Quickstart (`CUDA` or macOS `MPS`)

```python
from cartridge_lm import CartridgeRuntime

# Auto-selects `cuda` (RTX 5080), `mps` (Mac Apple Silicon), or `cpu`
rt = CartridgeRuntime.from_pretrained("Nisseya/cartridge-lm-qwen4-v2.4", device="auto")

# 1. Direct MCP call (0 Qwen4-35B decode tokens!)
out_sql = rt.route_and_decode("Donne le total des ventes par région dans la table `sales_q4`.")
print(out_sql["routed_to"], out_sql["tool_call"])

# 2. Multi-Span O(1) Long-Code Serialization (35 fixed steps even for 400-line / 6,000-token files!)
out_code = rt.route_and_decode(
    "Écris le module Python `pkg/graph/kmp.py` exposant le symbole `kmp_find_all` avec exactement ce code :\\n"
    "```python\\ndef kmp_find_all(text: str, pat: str) -> list[int]:\\n    return [0]\\n```"
)
print(out_code["routed_to"], out_code["decode_steps"], out_code["tool_call"])
```

## Auto-Compile Any Custom MCP Server into a `2.6 MB` Cartridge

```bash
# Inspect tools & JSON schemas on a live Stdio MCP server
cartridge inspect --mcp "npx -y @modelcontextprotocol/server-sqlite test.db" --probe

# Compile into a 2.65 MB .safetensors cartridge (optionally guided by local Qwen4 on Basalt or Strata)
cartridge compile \\
  --bundle Nisseya/cartridge-lm-qwen4-v2.4 \\
  --mcp "npx -y @modelcontextprotocol/server-sqlite test.db" \\
  --name sqlite_custom \\
  --out cartridges/sqlite_custom.safetensors \\
  --llm-url http://127.0.0.1:8092/v1
```
"""


def _build_per_mcp_card(mcp: str, size_mb: float, org: str) -> str:
    info = MCP_DESCRIPTIONS[mcp]
    return f"""---
license: other
license_name: uoal-copyleft-1.1
library_name: cartridge-lm
tags:
  - mcp
  - cartridge-lm
  - qwen4
  - {mcp}
---

# `cartridge-qwen4-{mcp}` (`{size_mb:.2f} MB` BF16 MCP Motor Cartridge)

Plug-and-play **`{size_mb:.2f} MB`** `.safetensors` Motor Cartridge for **{info['title']}**, compatible with [`{org}/cartridge-lm-qwen4-v2.4`](https://huggingface.co/{org}/cartridge-lm-qwen4-v2.4) across **NVIDIA CUDA (`Basalt` NVFP4)** and **macOS Apple Silicon (`Strata` / `MPS`)**.

- **Extraction mechanism**: `{info['mode']}`
- **Live verified score**: {info['bench']}
- **Hot-swap latency (`mmap -> GPU`)**: `5.71 ms` p50 (`0%` World Brain weight drift, `97.8%` multi-turn KV-cache hit across tool switches)

```python
from cartridge_lm import CartridgeRuntime

rt = CartridgeRuntime.from_pretrained("{org}/cartridge-lm-qwen4-v2.4", mount_all_cartridges=False)
rt.mount_cartridge("{mcp}.safetensors", name="{mcp}")
```
"""


def _push_prepared_collection(org: str, bundle_dir: Path, per_mcp_root: Path) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    main_id = f"{org}/cartridge-lm-qwen4-v2.4"
    api.create_repo(repo_id=main_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(bundle_dir),
        repo_id=main_id,
        repo_type="model",
        commit_message="Release Cartridge-LM v2.4 Universal Sidecar + 6 MCP Cartridges (BF16 safetensors)",
    )
    print(f"  [HF Uploaded] https://huggingface.co/{main_id}", flush=True)
    repo_ids = [main_id]
    for m_name in MCP_ORDER_6:
        rid = f"{org}/cartridge-qwen4-{m_name}"
        api.create_repo(repo_id=rid, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(per_mcp_root / f"cartridge-qwen4-{m_name}"),
            repo_id=rid,
            repo_type="model",
            commit_message=f"Release Cartridge-LM v2.4 `{m_name}` 2.63 MB BF16 MCP Cartridge",
        )
        print(f"  [HF Uploaded] https://huggingface.co/{rid}", flush=True)
        repo_ids.append(rid)

    try:
        col = api.create_collection(
            title="Cartridge-LM v2.4 — Qwen4 MCP Motor Cartridges",
            namespace=org,
            description=(
                "Frozen World Brains (Qwen4-35B on Basalt NVFP4 & Strata Mac Metal) + "
                "Hot-Swappable 2.63 MB BF16 MCP Motor Cartridges (97.8% KV-cache hit, O(1) Multi-Span pointers)."
            ),
            exists_ok=True,
        )
        existing_ids = {it.item_id for it in (col.items or [])}
        for rid in repo_ids:
            if rid not in existing_ids:
                api.add_collection_item(
                    collection_slug=col.slug,
                    item_id=rid,
                    item_type="model",
                    exists_ok=True,
                )
        print(f"  [HF Collection Ready] https://huggingface.co/collections/{col.slug}", flush=True)
    except Exception as exc:
        print(f"  [HF Collection Note] {exc}", flush=True)
    print(f"Uploaded {len(repo_ids)} repos to Hugging Face under {org}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", default="Nisseya", help="Hugging Face username or organization for Collection metadata")
    ap.add_argument("--push", action="store_true", help="Export and push repos + Collection to Hugging Face Hub (requires write HF_TOKEN)")
    ap.add_argument("--push-only", action="store_true", help="Push already-exported release/hf_collection without re-exporting tensors")
    args = ap.parse_args()

    bundle_dir = RELEASE_ROOT / "cartridge-lm-qwen4-v2.4"
    per_mcp_root = RELEASE_ROOT / "per_mcp_repos"
    if args.push_only:
        if not (bundle_dir / "sidecar.safetensors").exists():
            raise FileNotFoundError(f"Exported bundle missing at {bundle_dir}; run without --push-only first.")
        _push_prepared_collection(args.org, bundle_dir, per_mcp_root)
        return

    sc_pt = V23_BENCH_DIR / "sidecar_v24_6mcp.pt"
    if not sc_pt.exists():
        raise FileNotFoundError(f"Missing trained v2.4 sidecar checkpoint: {sc_pt}")

    act_tok = AutoTokenizer.from_pretrained(str(ACT_TOK_DIR))
    specs_6 = load_v23_6mcp_specs()
    compile_stats = json.loads((V23_BENCH_DIR / "compile_v24_stats.json").read_text(encoding="utf-8"))

    sidecar = ExternalBrainSidecar(d_ext=2560)
    sidecar.load_state_dict(torch.load(sc_pt, map_location="cpu", weights_only=False), strict=True)
    sidecar.eval()

    if RELEASE_ROOT.exists():
        shutil.rmtree(RELEASE_ROOT)
    (bundle_dir / "cartridges").mkdir(parents=True, exist_ok=True)
    per_mcp_root.mkdir(parents=True, exist_ok=True)

    sc_cfg = save_sidecar_safetensors(
        sidecar,
        out_dir=bundle_dir,
        tokenizer_src_dir=ACT_TOK_DIR,
        extra_config={
            "hf_collection": f"{args.org}/cartridge-lm-qwen4",
            "default_mcps": list(MCP_ORDER_6),
        },
    )
    print(f"[Exported Sidecar] {bundle_dir / 'sidecar.safetensors'} ({sc_cfg['sidecar_size_mb']} MB BF16)")

    v2_rule = 'Règle API v2 obligatoire : margin 1.5cm avec numbering "1" et pied de page `#text(fill: navy)[*Document vérifié v2*]`.''.'[:-1]
    cart_sizes: dict[str, float] = {}
    registry_entries: list[dict[str, object]] = []

    all_to_export = [(m, specs_6[m], V23_BENCH_DIR / f"cartridge_v24_{m}.pt") for m in MCP_ORDER_6] + [
        ("typst_v2", v2_rule + "\n" + specs_6["typst"], V23_BENCH_DIR / "cartridge_v24_typst_v2.pt")
    ]

    for m_name, sp_txt, pt_file in all_to_export:
        sp_ids = torch.tensor([act_tok.encode(sp_txt, add_special_tokens=False)[:128]], dtype=torch.long)
        cart = sidecar.compile_spec_zeroshot(sp_ids, rank=16)
        cart.load_state_dict(torch.load(pt_file, map_location="cpu", weights_only=False), strict=True)
        cart.eval()

        st_key = "codefs_v24_allspan" if m_name == "codefs" else ("typst_v2_hotpatch" if m_name == "typst_v2" else m_name)
        meta_out = save_cartridge_safetensors(
            cart,
            bundle_dir / "cartridges" / f"{m_name}.safetensors",
            metadata={
                "mcp_name": m_name,
                "spec_text": sp_txt,
                "model_group": "qwen4",
                "compatible_models": ["Qwen4-35B-A3B", "Qwen3.8-27B", "Qwen3.5-4B"],
                "compatible_engines": ["Basalt (CUDA NVFP4)", "Strata / MLX (macOS Metal)", "vLLM / llama.cpp"],
                "compile_stats": compile_stats.get(st_key, {}),
            },
        )
        cart_sizes[m_name] = float(meta_out["size_mb"])
        registry_entries.append({
            "mcp_name": m_name,
            "file": f"{m_name}.safetensors",
            "size_mb": meta_out["size_mb"],
            "sha256": meta_out["sha256"],
            "hf_repo": f"{args.org}/cartridge-qwen4-{m_name}",
        })
        print(f"  [Cartridge {m_name:8s}] {meta_out['size_mb']} MB BF16 .safetensors (sha256={str(meta_out['sha256'])[:12]}...)")

        # Also materialize individual per-Model × per-MCP repo for HF Collection grouping!
        if m_name in MCP_ORDER_6:
            sub_repo = per_mcp_root / f"cartridge-qwen4-{m_name}"
            sub_repo.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bundle_dir / "cartridges" / f"{m_name}.safetensors", sub_repo / f"{m_name}.safetensors")
            shutil.copy2(bundle_dir / "cartridges" / f"{m_name}.json", sub_repo / f"{m_name}.json")
            (sub_repo / "README.md").write_text(
                _build_per_mcp_card(m_name, float(meta_out["size_mb"]), args.org),
                encoding="utf-8",
            )

    registry_obj = {
        "collection_title": "Cartridge-LM v2.4 — Qwen4 MCP Motor Cartridges",
        "organization": args.org,
        "base_sidecar_repo": f"{args.org}/cartridge-lm-qwen4-v2.4",
        "default_mount_order": list(MCP_ORDER_6),
        "supported_runtimes": {
            "linux_windows_blackwell_nvfp4": "Basalt v0.12+ (CUDA bf16 Sidecar)",
            "macos_apple_silicon_unified_mem": "Strata / MLX / llama.cpp (PyTorch MPS Metal Sidecar)",
            "generic_openai_local": "vLLM / SGLang / llama-server",
        },
        "cartridges": registry_entries,
    }
    (bundle_dir / "cartridges" / "registry.json").write_text(
        json.dumps(registry_obj, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (bundle_dir / "README.md").write_text(
        _build_main_model_card(float(sc_cfg["sidecar_size_mb"]), cart_sizes), encoding="utf-8"
    )
    if Path("LICENSE").exists():
        shutil.copy2("LICENSE", bundle_dir / "LICENSE")
        for m_name in MCP_ORDER_6:
            shutil.copy2("LICENSE", per_mcp_root / f"cartridge-qwen4-{m_name}" / "LICENSE")
    (RELEASE_ROOT / "collection_manifest.json").write_text(
        json.dumps(registry_obj, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.push:
        _push_prepared_collection(args.org, bundle_dir, per_mcp_root)
    else:
        print(f"\n[Ready Locally — No Outbound Push Executed] Collection prepared in: {RELEASE_ROOT.resolve()}")
        print(f"To publish to Hugging Face when ready: .venv/bin/python scripts/export_hf_model_group.py --org {args.org} --push-only")


if __name__ == "__main__":
    main()
