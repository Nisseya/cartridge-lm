#!/usr/bin/env python3
"""Minimal 25-line Cartridge-LM v2.4 Quickstart (`CUDA` Basalt NVFP4 / macOS `MPS` Strata / `CPU`)."""

from __future__ import annotations

from pathlib import Path

from cartridge_lm import CartridgeRuntime

BUNDLE = Path("release/hf_collection/cartridge-lm-qwen4-v2.4")


def main() -> None:
    # Auto-detects NVIDIA CUDA, Apple Silicon Metal (`mps`), or CPU
    rt = CartridgeRuntime.from_pretrained(BUNDLE, device="auto")
    print(f"Loaded Sidecar on `{rt.device}` with {len(rt.mounted)} cartridges: {[m.name for m in rt.mounted]}")

    # 1. Adversarial LaTeX NO_TOOL prompt -> cleanly rejected (0 false tool calls)
    r_nt = rt.route_and_decode("Écris en LaTeX l'identité d'Euler e^{i\\pi} + 1 = 0 sans utiliser d'outil.")
    print("[NO_TOOL Check ]", r_nt["routed_to"], f"({r_nt['route_ms']} ms)")

    # 2. Direct SQL tool call (0 Qwen4-35B decode tokens needed)
    r_sql = rt.route_and_decode("Calcule la production totale 2025 en TWh pour chaque pays dans `euro_grid.db`.")
    print("[Direct SQL MCP]", r_sql["routed_to"], "->", r_sql["tool_call"])

    # 3. Multi-Span O(1) Python Module Serialization (35 fixed steps regardless of code length)
    r_code = rt.route_and_decode(
        "Écris le module Python `pkg/text/kmp_search.py` exposant le symbole `kmp_find_all` avec exactement ce code :\n"
        "```python\ndef kmp_find_all(text: str, pat: str) -> list[int]:\n    return [0] if pat in text else []\n```"
    )
    print("[All-Span Code ]", r_code["routed_to"], f"steps={r_code['decode_steps']}", "->", r_code["tool_call"])


if __name__ == "__main__":
    main()
