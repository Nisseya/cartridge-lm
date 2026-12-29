"""Cartridge-LM (`v2.4`): Frozen World Brains + Hot-Swappable `2.62 MB` MCP Motor Cartridges.

Compatible across Linux/Windows NVIDIA Blackwell (`Basalt` NVFP4), macOS Apple Silicon (`Strata` / `MLX` / `MPS`),
and any OpenAI-compatible local inference server (`vLLM`, `SGLang`, `llama.cpp`).
"""

from cartridge_lm.checkpoint import (
    load_cartridge_safetensors,
    load_sidecar_safetensors,
    save_cartridge_safetensors,
    save_sidecar_safetensors,
)
from cartridge_lm.compiler import compile_mcp_cartridge
from cartridge_lm.device import device_autocast, resolve_amp_dtype, resolve_device
from cartridge_lm.mcp_inspector import CartridgeSpecReport, inspect_mcp_server
from cartridge_lm.runtime import CartridgeRuntime, openai_compatible_chat

__version__ = "2.4.0"

__all__ = [
    "CartridgeRuntime",
    "CartridgeSpecReport",
    "compile_mcp_cartridge",
    "device_autocast",
    "inspect_mcp_server",
    "load_cartridge_safetensors",
    "load_sidecar_safetensors",
    "openai_compatible_chat",
    "resolve_amp_dtype",
    "resolve_device",
    "save_cartridge_safetensors",
    "save_sidecar_safetensors",
]
