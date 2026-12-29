"""Command-Line Interface (`cartridge`) for Inspecting MCP Servers, Compiling `.safetensors` Cartridges, and Running Live."""

from __future__ import annotations

import argparse
import json
import platform
import urllib.request
from pathlib import Path

import torch

from cartridge_lm.checkpoint import load_sidecar_safetensors
from cartridge_lm.compiler import compile_mcp_cartridge
from cartridge_lm.device import resolve_amp_dtype, resolve_device
from cartridge_lm.mcp_inspector import inspect_mcp_server
from cartridge_lm.runtime import CartridgeRuntime


def _cmd_doctor(args: argparse.Namespace) -> None:
    dev = resolve_device(args.device)
    dt = resolve_amp_dtype(dev)
    has_mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    info: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "selected_device": str(dev),
        "amp_dtype": str(dt),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "apple_mps_available": has_mps,
    }
    if args.bundle and Path(args.bundle).exists():
        bdir = Path(args.bundle)
        cfiles = sorted((bdir / "cartridges").glob("*.safetensors")) if (bdir / "cartridges").exists() else []
        info["bundle"] = {
            "path": str(bdir),
            "sidecar_exists": (bdir / "sidecar.safetensors").exists(),
            "cartridges_found": [p.stem for p in cfiles],
        }
    if args.llm_url:
        try:
            url = args.llm_url.rstrip("/") + "/models"
            with urllib.request.urlopen(url, timeout=3.0) as r:
                mdata = json.loads(r.read().decode("utf-8"))
            info["llm_endpoint"] = {"url": args.llm_url, "reachable": True, "models": mdata.get("data", [])}
        except Exception as exc:
            info["llm_endpoint"] = {"url": args.llm_url, "reachable": False, "error": str(exc)}
    print(json.dumps(info, indent=2, ensure_ascii=False))


def _cmd_inspect(args: argparse.Namespace) -> None:
    rep, _ = inspect_mcp_server(args.mcp, mcp_name=args.name, run_safe_probes=args.probe)
    print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))


def _cmd_compile(args: argparse.Namespace) -> None:
    sidecar, tok, _ = load_sidecar_safetensors(args.bundle, device=args.device)
    manifest = compile_mcp_cartridge(
        sidecar=sidecar,
        tok=tok,
        mcp_cmd=args.mcp,
        mcp_name=args.name,
        out_safetensors_path=args.out,
        sft_steps=args.steps,
        n_episodes=args.episodes,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        run_safe_probes=not args.no_probe,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def _cmd_run(args: argparse.Namespace) -> None:
    rt = CartridgeRuntime.from_pretrained(args.bundle, device=args.device, mount_all_cartridges=True)
    for extra_c in args.cartridge or []:
        rt.mount_cartridge(extra_c)
    for bind_spec in args.mcp or []:
        if "=" not in bind_spec:
            raise ValueError(f"--mcp binding must be `<name>=<stdio command>`, got: {bind_spec}")
        cname, ccmd = bind_spec.split("=", 1)
        rt.bind_mcp_command(cname.strip(), ccmd.strip())

    out = rt.act(
        prompt=args.prompt,
        execute_mcp=not args.dry_run,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        force_mcp=args.force_mcp,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(prog="cartridge", description="Cartridge-LM v2.4 — Hot-Swappable 2.6 MB MCP Motor Cartridges")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Check CUDA / Apple Silicon MPS / CPU support, bundle & local LLM endpoint")
    p_doc.add_argument("--device", default="auto")
    p_doc.add_argument("--bundle", default="release/hf_collection/cartridge-lm-qwen4-v2.4")
    p_doc.add_argument("--llm-url", default=None)
    p_doc.set_defaults(func=_cmd_doctor)

    p_ins = sub.add_parser("inspect", help="Connect to a live Stdio MCP server, analyze JSON tool schemas & probe tools")
    p_ins.add_argument("--mcp", required=True, help='Stdio command, e.g. "python -m rsilab.mcps.sql_mcp --dir /tmp/db"')
    p_ins.add_argument("--name", default="custom_mcp")
    p_ins.add_argument("--probe", action="store_true", help="Execute zero-arg read-only tools live to verify health")
    p_ins.set_defaults(func=_cmd_inspect)

    p_cmp = sub.add_parser("compile", help="Auto-compile a live MCP server into a 2.62 MB .safetensors Cartridge")
    p_cmp.add_argument("--bundle", default="release/hf_collection/cartridge-lm-qwen4-v2.4", help="Local bundle dir or HF repo ID")
    p_cmp.add_argument("--mcp", required=True, help="Stdio MCP server launch command")
    p_cmp.add_argument("--name", required=True, help="Cartridge identifier")
    p_cmp.add_argument("--out", required=True, help="Output .safetensors path")
    p_cmp.add_argument("--steps", type=int, default=160)
    p_cmp.add_argument("--episodes", type=int, default=120)
    p_cmp.add_argument("--device", default="auto")
    p_cmp.add_argument("--llm-url", default=None, help="Optional OpenAI-compatible teacher URL (Basalt / Strata / vLLM)")
    p_cmp.add_argument("--llm-model", default="qwen4")
    p_cmp.add_argument("--no-probe", action="store_true")
    p_cmp.set_defaults(func=_cmd_compile)

    p_run = sub.add_parser("run", help="Route a prompt across mounted MCP Cartridges and execute on live MCP server")
    p_run.add_argument("--bundle", default="release/hf_collection/cartridge-lm-qwen4-v2.4", help="Local bundle dir or HF repo ID")
    p_run.add_argument("--cartridge", action="append", help="Mount additional .safetensors cartridge(s)")
    p_run.add_argument("--mcp", action="append", help='Bind live MCP command: `<name>=<stdio command>`')
    p_run.add_argument("--prompt", required=True)
    p_run.add_argument("--device", default="auto")
    p_run.add_argument("--llm-url", default=None, help="Optional OpenAI-compatible Brain URL (Basalt / Strata / vLLM)")
    p_run.add_argument("--llm-model", default="qwen4")
    p_run.add_argument("--force-mcp", default=None)
    p_run.add_argument("--dry-run", action="store_true", help="Synthesize tool call JSON without invoking Stdio server")
    p_run.set_defaults(func=_cmd_run)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
