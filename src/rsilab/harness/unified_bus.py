"""Unified Tool Bus for Cartridge-LM 1.0B:
Exposes MCP server tools, composite incremental tools (`append_slide`), and optional
cartridge hot-swap controls behind ONE flat JSON-schema validated tool interface.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from rsilab.harness.mcp_client import (
    MCPStdioClient,
    MCPTool,
    MCPToolCallResult,
    format_tools_compact,
    validate_tool_arguments,
)

APPEND_SLIDE_TOOL = MCPTool(
    name="append_slide",
    description=(
        "Append ONE new DWA slide (`<!-- _class: ... -->` + Markdown body, without leading `---`) "
        "to an existing local `.md` deck, validate structure + Chromium overflow, and re-export `.pptx`."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the existing local `.md` presentation."},
            "slide_markdown": {
                "type": "string",
                "description": "Markdown for the single new slide starting with `<!-- _class: ... -->`.",
            },
            "css": {"type": "string", "description": "Optional local `.css` theme file path."},
            "export_pptx": {"type": "boolean", "description": "Re-export `.pptx` (default true)."},
        },
        "required": ["path", "slide_markdown"],
    },
)


class UnifiedDwaToolBus:
    """Drop-in replacement for `MCPStdioClient` inside `MCPAgentLoop` adding `append_slide`
    (and optional cartridge/local tools) under the exact same `tools` / `tools_by_name` / `call_tool` API."""

    def __init__(
        self,
        mcp_client: MCPStdioClient,
        workdir: Path | str,
        *,
        extra_tools: dict[str, tuple[MCPTool, Callable[[dict[str, Any]], MCPToolCallResult]]] | None = None,
    ) -> None:
        self.mcp = mcp_client
        self.workdir = Path(workdir)
        self._extra: dict[str, tuple[MCPTool, Callable[[dict[str, Any]], MCPToolCallResult]]] = {
            APPEND_SLIDE_TOOL.name: (APPEND_SLIDE_TOOL, self._exec_append_slide),
        }
        if extra_tools:
            self._extra.update(extra_tools)

        self.tools: list[MCPTool] = list(self.mcp.tools) + [spec for spec, _ in self._extra.values()]
        self.tools_by_name: dict[str, MCPTool] = {t.name: t for t in self.tools}

    def _resolve_local(self, raw_path: str) -> Path:
        p = Path(raw_path.strip())
        if not p.is_absolute():
            p = self.workdir / p
        if p.suffix.lower() not in (".md", ".markdown"):
            p = Path(str(p) + ".md")
        return p

    def _exec_append_slide(self, args: dict[str, Any]) -> MCPToolCallResult:
        t0 = time.perf_counter()
        raw_path = str(args.get("path", "")).strip()
        slide_md = str(args.get("slide_markdown", "")).strip()
        if not raw_path or not slide_md:
            return MCPToolCallResult(
                tool_name="append_slide",
                arguments=args,
                is_error=True,
                text="Both `path` and `slide_markdown` are required.",
                structured={"error": "Both `path` and `slide_markdown` are required."},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Strip accidental leading separator so we never create blank slides
        if slide_md.startswith("---"):
            slide_md = slide_md.lstrip("-").lstrip("\r\n")

        fp = self._resolve_local(raw_path)
        if not fp.exists():
            return MCPToolCallResult(
                tool_name="append_slide",
                arguments=args,
                is_error=True,
                text=f"Deck not found: {raw_path}. Call `create_deck` first.",
                structured={"error": f"Deck not found: {raw_path}. Call `create_deck` first."},
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        existing = fp.read_text(encoding="utf-8").rstrip()
        combined = existing + "\n\n---\n\n" + slide_md + "\n"

        edit_args: dict[str, Any] = {"path": raw_path, "markdown": combined}
        if args.get("css"):
            edit_args["css"] = str(args["css"])
        if "export_pptx" in args:
            edit_args["export_pptx"] = bool(args["export_pptx"])

        res = self.mcp.call_tool("edit_deck", edit_args)
        st = res.structured or {}
        compact_st = {
            "md_path": st.get("md_path", str(fp)),
            "slide_count": st.get("slide_count"),
            "issues": st.get("issues", []),
            "exported": st.get("exported", False),
        }
        return MCPToolCallResult(
            tool_name="append_slide",
            arguments=args,
            is_error=res.is_error,
            text=json.dumps(compact_st, ensure_ascii=False, separators=(",", ":")),
            structured=compact_st,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            raw=res.raw,
        )

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> MCPToolCallResult:
        args = arguments or {}
        if name in self._extra:
            _, fn = self._extra[name]
            return fn(args)
        return self.mcp.call_tool(name, args)

    def format_tools(self) -> str:
        return format_tools_compact(self.tools)

    def validate(self, name: str, arguments: Any) -> tuple[bool, list[str]]:
        return validate_tool_arguments(self.tools_by_name, name, arguments)
