#!/usr/bin/env python3
"""Local Typst Scientific Document MCP Server (`typst-doc-mcp`).

Wraps `/home/nisseya/.local/bin/typst compile` as a fast (<30 ms) deterministic compiler oracle.
Crucial anti-pretraining testbed: Typst syntax (`#set`, `#table`, `$ frac(a, b) $`, `*bold*`,
`= Heading`) directly conflicts with pretrained LaTeX reflexes (`\\frac`, `\\textbf`, `\\begin{}`).
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from typing import Any

from rsilab.mcps.base_stdio import StdioMCPServer, ToolDef

TYPST_BIN = Path("/home/nisseya/.local/bin/typst")

TYPST_SKILL_MD = """# Typst Scientific Document MCP (`typst-doc`)
Rules (STRICT — NEVER emit LaTeX commands like `\\frac`, `\\textbf`, `\\section`, `\\begin{}`):
- Headings: `= Title`, `== Section`, `=== Subsection`.
- Bold/Italic: `*bold*`, `_italic_`.
- Page & typography setup: `#set page(paper: "a4", margin: 2cm)`, `#set text(size: 10pt)`.
- Tables: `#table(columns: (1fr, auto, auto), table.header[*Col1*][*Col2*][*Col3*], [a], [b], [c])`.
- Math inline `$ a + b $`, display `$ frac(a, b) = sum_(i=1)^n x_i $` (spaces inside `$ ... $` for block math!).
- Subscripts/superscripts in math: `x_i`, `x^2`, `sum_(i=1)^n`, `integral_0^infinity`, `sqrt(x)`, `alpha`, `beta`, `sigma`, `Delta`, `arrow.r`.
- Callout boxes: `#rect(fill: luma(245), inset: 8pt, radius: 3pt)[*Note:* ...]`.
- Always verify compilation (`compile=true` or `compile_typst`) until `ok: true` and `errors: []`.
"""


def _safe_path(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if root.resolve() not in p.parents and p != root.resolve():
        raise ValueError(f"Path escapes sandbox: {rel}")
    return p


def _count_pdf_pages(pdf_path: Path) -> int:
    if not pdf_path.exists():
        return 0
    raw = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page\b", raw))


def _compile_file(root: Path, rel: str) -> dict[str, Any]:
    src = _safe_path(root, rel)
    if not src.exists():
        return {"ok": False, "path": rel, "errors": [f"File not found: {rel}"], "pdf_path": None, "pages": 0}
    pdf = src.with_suffix(".pdf")
    proc = subprocess.run(
        [str(TYPST_BIN), "compile", "--root", str(root.resolve()), str(src), str(pdf)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    stderr = proc.stderr.strip()
    errs = [l for l in stderr.splitlines() if l.strip()] if proc.returncode != 0 else []
    pages = _count_pdf_pages(pdf) if proc.returncode == 0 else 0
    return {
        "ok": proc.returncode == 0 and pdf.exists() and pages >= 1,
        "path": rel,
        "exit_code": proc.returncode,
        "errors": errs[:12],
        "pdf_path": pdf.name if pdf.exists() else None,
        "pdf_bytes": pdf.stat().st_size if pdf.exists() else 0,
        "pages": pages,
    }


def build_typst_server(root_dir: Path) -> StdioMCPServer:
    root = root_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)

    def h_create(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rel = str(args["path"])
        content = str(args["content"])
        do_compile = bool(args.get("compile", True))
        dst = _safe_path(root, rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        res: dict[str, Any] = {"written": rel, "bytes": len(content.encode("utf-8"))}
        if do_compile:
            comp = _compile_file(root, rel)
            res.update(comp)
            return (not comp["ok"], res)
        return (False, res)

    def h_edit(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rel = str(args["path"])
        search = str(args["search"])
        replace = str(args["replace"])
        do_compile = bool(args.get("compile", True))
        dst = _safe_path(root, rel)
        if not dst.exists():
            return (True, {"error": f"File not found: {rel}"})
        txt = dst.read_text(encoding="utf-8")
        if search not in txt:
            return (True, {"error": f"`search` snippet not found in {rel}"})
        new_txt = txt.replace(search, replace, 1)
        dst.write_text(new_txt, encoding="utf-8")
        res: dict[str, Any] = {"edited": rel}
        if do_compile:
            comp = _compile_file(root, rel)
            res.update(comp)
            return (not comp["ok"], res)
        return (False, res)

    def h_read(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rel = str(args["path"])
        dst = _safe_path(root, rel)
        if not dst.exists():
            return (True, {"error": f"File not found: {rel}"})
        return (False, {"path": rel, "content": dst.read_text(encoding="utf-8")})

    def h_compile(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        comp = _compile_file(root, str(args["path"]))
        return (not comp["ok"], comp)

    def h_list(_args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        files = sorted(str(p.relative_to(root)) for p in root.rglob("*.typ"))
        pdfs = sorted(str(p.relative_to(root)) for p in root.rglob("*.pdf"))
        return (False, {"typ_files": files, "pdf_files": pdfs})

    tools = [
        ToolDef(
            name="create_typst",
            description="Create a Typst (.typ) file and optionally compile it to PDF via `typst compile`.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative .typ filename"},
                    "content": {"type": "string", "description": "Valid Typst markup source"},
                    "compile": {"type": "boolean", "description": "Compile immediately to PDF (default true)"},
                },
                "required": ["path", "content"],
            },
            handler=h_create,
        ),
        ToolDef(
            name="edit_typst",
            description="Surgically replace one exact snippet in an existing .typ file and recompile.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "search": {"type": "string"},
                    "replace": {"type": "string"},
                    "compile": {"type": "boolean"},
                },
                "required": ["path", "search", "replace"],
            },
            handler=h_edit,
        ),
        ToolDef(
            name="read_typst",
            description="Read the full source of a .typ file in the workspace.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=h_read,
        ),
        ToolDef(
            name="compile_typst",
            description="Compile an existing .typ file to .pdf and return compiler diagnostics + page count.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=h_compile,
        ),
        ToolDef(
            name="list_typst_files",
            description="List all .typ and compiled .pdf files in the workspace.",
            input_schema={"type": "object", "properties": {}, "required": []},
            handler=h_list,
        ),
    ]
    return StdioMCPServer("typst-doc-mcp", "0.1.0", TYPST_SKILL_MD, tools)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    args = p.parse_args()
    build_typst_server(args.dir).serve_forever()


if __name__ == "__main__":
    main()
