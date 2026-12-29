#!/usr/bin/env python3
"""Local Sandboxed Code & Module Execution MCP Server (`codefs-sandbox-mcp`).

Stress-tests Family-C heavy multi-hundred-line code payloads (`write_python_module`) where raw Python code
contains double quotes `"..."`, newlines `\n`, escape sequences `\d+`, and repeated loop headers
(`for i in range(n):`, `return None`), validating Cartridge-LM v2.3's Hybrid Token + Atomic Span-Pointer.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

from rsilab.mcps.base_stdio import StdioMCPServer, ToolDef

CODEFS_SKILL_MD = """# CodeFS Module & Test Sandbox MCP (`codefs-sandbox`)
Tools:
- `write_python_module(path, entry_fn, code)`: Write a complete Python module `.py` inside the workspace, verify AST syntax, and check that `entry_fn` is defined.
- `run_module_test(path, assertion_code)`: Import `path` in an isolated Python subprocess and execute `assertion_code`.
Rules:
- Relative paths only (no `..` traversal), valid Python 3.12 syntax, zero network calls.
"""


def _safe_rel_path(root: Path, rel: str) -> Path:
    clean = rel.strip().lstrip("/")
    if not clean or ".." in Path(clean).parts:
        raise ValueError(f"Unsafe relative path: {rel!r}")
    full = (root / clean).resolve()
    root_res = root.resolve()
    if root_res not in full.parents and full != root_res:
        raise ValueError(f"Path escapes sandbox: {rel!r}")
    return full


def build_codefs_server(root_dir: Path) -> StdioMCPServer:
    root_dir.mkdir(parents=True, exist_ok=True)

    def h_write_module(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        try:
            rel = str(args["path"])
            entry_fn = str(args["entry_fn"]).strip()
            code = str(args["code"])
            target = _safe_rel_path(root_dir, rel)
            tree = ast.parse(code, filename=rel)
            fn_names = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            if entry_fn not in fn_names:
                return True, {"error": f"Entry symbol {entry_fn!r} not found in AST definitions {sorted(fn_names)}"}
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(code, encoding="utf-8")
            return False, {
                "ok": True,
                "path": rel,
                "entry_fn": entry_fn,
                "lines": len(code.splitlines()),
                "chars": len(code),
                "defined_symbols": sorted(fn_names),
            }
        except Exception as exc:
            return True, {"error": f"{type(exc).__name__}: {exc}"}

    def h_run_test(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        try:
            rel = str(args["path"])
            assertion_code = str(args["assertion_code"])
            target = _safe_rel_path(root_dir, rel)
            if not target.exists():
                return True, {"error": f"Module {rel!r} does not exist"}
            runner = (
                "import importlib.util, pathlib\n"
                f"p = pathlib.Path({str(target)!r})\n"
                "spec = importlib.util.spec_from_file_location('tested_mod', p)\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "globals().update({k: getattr(mod, k) for k in dir(mod) if not k.startswith('__')})\n"
                f"{assertion_code}\n"
                "print('ALL_ASSERTIONS_PASSED')\n"
            )
            res = subprocess.run(
                [sys.executable, "-I", "-c", runner],
                capture_output=True,
                text=True,
                timeout=6.0,
            )
            if res.returncode != 0 or "ALL_ASSERTIONS_PASSED" not in res.stdout:
                return True, {"error": f"Test failed (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}"}
            return False, {"ok": True, "path": rel, "stdout": res.stdout.strip()}
        except Exception as exc:
            return True, {"error": f"{type(exc).__name__}: {exc}"}

    tools = [
        ToolDef(
            name="write_python_module",
            description="Write a Python module file, validate AST syntax, and verify entry_fn symbol.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "entry_fn": {"type": "string"},
                    "code": {"type": "string"},
                },
                "required": ["path", "entry_fn", "code"],
            },
            handler=h_write_module,
        ),
        ToolDef(
            name="run_module_test",
            description="Execute unit assertions against a written Python module in an isolated subprocess.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "assertion_code": {"type": "string"},
                },
                "required": ["path", "assertion_code"],
            },
            handler=h_run_test,
        ),
    ]
    return StdioMCPServer("codefs-sandbox-mcp", "0.1.0", CODEFS_SKILL_MD, tools)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    args = p.parse_args()
    build_codefs_server(args.dir).serve_forever()


if __name__ == "__main__":
    main()
