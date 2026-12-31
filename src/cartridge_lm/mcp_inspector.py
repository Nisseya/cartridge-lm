"""Live MCP Server Introspector & Tool Prober (`cartridge inspect`).

Connects directly to any Stdio MCP server, queries `tools/list`, analyzes JSON inputSchemas
to classify arguments into `span` (`<SPAN_k>` O(1) slice), `copy` (token-pointer), or `scalar/enum`,
synthesizes the canonical `Spec_p` string for `SpecEncoder`, and optionally probes safe read tools live.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import asdict, dataclass, field
from typing import Any

from rsilab.harness.mcp_client import MCPStdioClient, MCPTool, format_tools_compact

_SPAN_ARG_HINTS = (
    "code", "content", "source", "body", "script", "patch", "diff", "markdown",
    "path", "file", "filename", "module", "entry_fn", "symbol", "function",
)
_READONLY_PROBE_PREFIXES = ("list_", "get_", "describe_", "status", "health", "info", "schema", "tables")


@dataclass
class ArgumentProfile:
    name: str
    json_type: str
    required: bool
    extraction_mode: str  # "span" | "copy" | "enum_or_scalar"
    enum_values: list[Any] = field(default_factory=list)
    description: str = ""


@dataclass
class ToolProfile:
    name: str
    description: str
    arguments: list[ArgumentProfile]
    recommended_decoder_mode: str  # "all_span" | "hybrid_span_token" | "token_pointer"


@dataclass
class CartridgeSpecReport:
    mcp_name: str
    command: list[str]
    tool_count: int
    tools: list[ToolProfile]
    canonical_spec_text: str
    probe_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_argument(prop_name: str, prop_spec: dict[str, Any], is_required: bool) -> ArgumentProfile:
    jtype = str(prop_spec.get("type", "string"))
    desc = str(prop_spec.get("description", ""))
    enums = list(prop_spec.get("enum", [])) if isinstance(prop_spec.get("enum"), list) else []

    if enums or jtype in ("boolean", "integer", "number"):
        mode = "enum_or_scalar"
    elif jtype == "string":
        # v2.5 All-Span default: extract EVERY free-form string argument via atomic UTF-8 character offsets
        # `<SPAN_k>(s*, e*)`, eliminating BPE leading-space (`Ġ`) mismatches and repeated-token shift hijacks!
        mode = "span"
    else:
        mode = "enum_or_scalar"

    return ArgumentProfile(
        name=prop_name,
        json_type=jtype,
        required=is_required,
        extraction_mode=mode,
        enum_values=enums,
        description=desc[:140],
    )


def analyze_mcp_tools(mcp_name: str, command: list[str], tools: list[MCPTool]) -> CartridgeSpecReport:
    profiles: list[ToolProfile] = []
    for t in tools:
        req = set(t.required)
        arg_profs = [
            classify_argument(pname, pspec if isinstance(pspec, dict) else {}, pname in req)
            for pname, pspec in t.properties.items()
        ]
        n_span = sum(1 for a in arg_profs if a.extraction_mode == "span")
        n_copy = sum(1 for a in arg_profs if a.extraction_mode == "copy")
        if n_span > 0 and n_copy == 0:
            rec_mode = "all_span"
        elif n_span > 0:
            rec_mode = "hybrid_span_token"
        else:
            rec_mode = "token_pointer"
        profiles.append(
            ToolProfile(
                name=t.name,
                description=t.description[:160],
                arguments=arg_profs,
                recommended_decoder_mode=rec_mode,
            )
        )

    compact_cat = format_tools_compact(tools, max_desc_chars=120)
    canonical_spec = f"MCP `{mcp_name}` JSON tools:\n{compact_cat}".strip()
    return CartridgeSpecReport(
        mcp_name=mcp_name,
        command=command,
        tool_count=len(tools),
        tools=profiles,
        canonical_spec_text=canonical_spec,
    )


def inspect_mcp_server(
    mcp_cmd: str | list[str],
    mcp_name: str = "custom_mcp",
    run_safe_probes: bool = False,
    env: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[CartridgeSpecReport, list[MCPTool]]:
    """Connect to a live Stdio MCP server, introspect its JSON tool schemas, and optionally probe read-only tools."""
    cmd_list = shlex.split(mcp_cmd) if isinstance(mcp_cmd, str) else list(mcp_cmd)
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)

    with MCPStdioClient(cmd_list, env=merged_env, timeout=timeout) as client:
        tools = client.tools
        report = analyze_mcp_tools(mcp_name, cmd_list, tools)
        if run_safe_probes:
            for t in tools:
                lname = t.name.lower()
                # Only auto-probe tools that require 0 arguments and match read-only prefixes
                if len(t.required) == 0 and lname.startswith(_READONLY_PROBE_PREFIXES):
                    res = client.call_tool(t.name, {})
                    report.probe_results.append({
                        "tool": t.name,
                        "is_error": res.is_error,
                        "latency_ms": round(res.latency_ms, 2),
                        "preview": res.text[:200],
                    })
        return report, tools
