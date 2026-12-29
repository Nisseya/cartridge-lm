"""Lightweight, zero-dependency MCP Stdio (JSON-RPC 2.0) Client & Schema Validator.

Speaks standard MCP stdio (newline-delimited JSON-RPC 2.0, protocol 2025-03-26)
so Cartridge-LM 1.0B can connect to any local MCP server (e.g. `dwa mcp`).
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MCPTool:
    name: str
    description: str
    input_schema: dict[str, Any]

    @property
    def properties(self) -> dict[str, Any]:
        props = self.input_schema.get("properties")
        return props if isinstance(props, dict) else {}

    @property
    def required(self) -> list[str]:
        req = self.input_schema.get("required")
        return [str(r) for r in req] if isinstance(req, list) else []


@dataclass
class MCPToolCallResult:
    tool_name: str
    arguments: dict[str, Any]
    is_error: bool
    text: str
    structured: dict[str, Any] | None
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)


def _check_json_type(val: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(val, str)
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    if expected == "null":
        return val is None
    return True


def validate_tool_arguments(
    tools_by_name: dict[str, MCPTool],
    name: str,
    arguments: Any,
    *,
    allow_unknown_keys: bool = False,
) -> tuple[bool, list[str]]:
    """Validate a candidate tool call against the live MCP server's JSON inputSchema."""
    errors: list[str] = []
    if not isinstance(name, str) or not name.strip():
        return False, ["Missing or non-string tool `name`."]
    tool = tools_by_name.get(name)
    if tool is None:
        avail = ", ".join(sorted(tools_by_name.keys()))
        return False, [f"Unknown tool `{name}`. Available tools: {avail}."]
    if not isinstance(arguments, dict):
        return False, [f"`arguments` for `{name}` must be a JSON object, got {type(arguments).__name__}."]

    props = tool.properties
    for req_key in tool.required:
        if req_key not in arguments or arguments[req_key] is None:
            errors.append(f"Missing required argument `{req_key}` for tool `{name}`.")

    for key, val in arguments.items():
        if key not in props:
            if not allow_unknown_keys:
                errors.append(f"Unknown argument `{key}` for tool `{name}`. Allowed: {', '.join(props.keys())}.")
            continue
        spec = props[key]
        if not isinstance(spec, dict):
            continue
        expected_type = spec.get("type")
        if isinstance(expected_type, str) and val is not None:
            if not _check_json_type(val, expected_type):
                errors.append(
                    f"Argument `{key}` expected type `{expected_type}`, got `{type(val).__name__}`."
                )
        enum_vals = spec.get("enum")
        if isinstance(enum_vals, list) and val is not None and val not in enum_vals:
            errors.append(f"Argument `{key}` must be one of {enum_vals}, got {val!r}.")

    return (len(errors) == 0), errors


def format_tools_compact(tools: list[MCPTool], *, max_desc_chars: int = 110) -> str:
    """Format MCP tools into a compact, 1B-friendly signature catalogue."""
    lines: list[str] = []
    for t in tools:
        req = set(t.required)
        sig_parts: list[str] = []
        for pname, pspec in t.properties.items():
            ptype = pspec.get("type", "any") if isinstance(pspec, dict) else "any"
            if isinstance(pspec, dict) and "enum" in pspec:
                ptype = "|".join(str(v) for v in pspec["enum"])
            opt = "" if pname in req else "?"
            sig_parts.append(f"{pname}{opt}: {ptype}")
        desc = " ".join(t.description.split())
        if len(desc) > max_desc_chars:
            desc = desc[: max_desc_chars - 3].rstrip() + "..."
        lines.append(f"- {t.name}({', '.join(sig_parts)}): {desc}")
    return "\n".join(lines)


class MCPStdioClient:
    """Standard JSON-RPC 2.0 MCP client over subprocess stdin/stdout."""

    def __init__(
        self,
        command: list[str],
        *,
        cwd: Path | str | None = None,
        env: dict[str, str] | None = None,
        timeout: float = 30.0,
        client_name: str = "cartridge-lm-harness",
        client_version: str = "0.2.0",
    ) -> None:
        self.command = command
        self.cwd = str(cwd) if cwd is not None else None
        self.env = env
        self.timeout = timeout
        self.client_name = client_name
        self.client_version = client_version

        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self.server_info: dict[str, Any] = {}
        self.instructions: str = ""
        self.tools: list[MCPTool] = []
        self.tools_by_name: dict[str, MCPTool] = {}

    def start(self) -> dict[str, Any]:
        if self._proc is not None:
            return self.server_info
        proc_env = os.environ.copy()
        if self.env:
            proc_env.update(self.env)
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=self.cwd,
            env=proc_env,
        )

        def _drain_stderr() -> None:
            assert self._proc is not None and self._proc.stderr is not None
            for line in self._proc.stderr:
                self._stderr_lines.append(line.rstrip("\n"))
                if len(self._stderr_lines) > 200:
                    self._stderr_lines.pop(0)

        self._stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        self._stderr_thread.start()

        init_res = self._request(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": self.client_name, "version": self.client_version},
            },
        )
        self.server_info = init_res.get("serverInfo", {}) if isinstance(init_res, dict) else {}
        self.instructions = str(init_res.get("instructions", "")) if isinstance(init_res, dict) else ""
        self._notify("notifications/initialized", {})
        self.list_tools()
        return self.server_info

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
            self._proc.wait(timeout=3.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        finally:
            for stream in (self._proc.stdout, self._proc.stderr):
                try:
                    if stream and not stream.closed:
                        stream.close()
                except Exception:
                    pass
            self._proc = None

    def __enter__(self) -> MCPStdioClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines[-20:])

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP process is not running.")
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("MCP process is not running.")
        self._req_id += 1
        req_id = self._req_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

        deadline = time.monotonic() + self.timeout
        fd = self._proc.stdout.fileno()
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(
                    f"MCP timeout ({self.timeout}s) waiting for `{method}` (id={req_id}). stderr={self.stderr_tail}"
                )
            rlist, _, _ = select.select([fd], [], [], min(rem, 0.25))
            if not rlist:
                if self._proc.poll() is not None:
                    raise RuntimeError(
                        f"MCP server exited with code {self._proc.returncode} during `{method}`. stderr={self.stderr_tail}"
                    )
                continue
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"MCP stdout EOF during `{method}` (rc={self._proc.poll()}). stderr={self.stderr_tail}"
                )
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg.get("id") != req_id:
                # Ignore server notifications / out-of-band messages
                continue
            if "error" in msg and msg["error"] is not None:
                err = msg["error"]
                raise RuntimeError(f"MCP JSON-RPC error {err.get('code')}: {err.get('message')}")
            return msg.get("result")

    def list_tools(self) -> list[MCPTool]:
        res = self._request("tools/list", {})
        raw_tools = res.get("tools", []) if isinstance(res, dict) else []
        parsed: list[MCPTool] = []
        for t in raw_tools:
            parsed.append(
                MCPTool(
                    name=str(t["name"]),
                    description=str(t.get("description", "")),
                    input_schema=t.get("inputSchema", {"type": "object", "properties": {}}),
                )
            )
        self.tools = parsed
        self.tools_by_name = {t.name: t for t in parsed}
        return parsed

    def list_resources(self) -> list[dict[str, Any]]:
        res = self._request("resources/list", {})
        return list(res.get("resources", [])) if isinstance(res, dict) else []

    def read_resource(self, uri: str) -> Any:
        return self._request("resources/read", {"uri": uri})

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> MCPToolCallResult:
        args = arguments or {}
        t0 = time.perf_counter()
        res = self._request("tools/call", {"name": name, "arguments": args})
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        is_error = bool(res.get("isError", False)) if isinstance(res, dict) else True
        texts: list[str] = []
        for item in (res.get("content", []) if isinstance(res, dict) else []):
            if isinstance(item, dict) and item.get("type") == "text":
                texts.append(str(item.get("text", "")))
        joined = "\n".join(texts)
        structured = res.get("structuredContent") if isinstance(res, dict) else None
        if structured is None and joined:
            try:
                maybe = json.loads(joined)
                if isinstance(maybe, dict):
                    structured = maybe
            except Exception:
                structured = None
        return MCPToolCallResult(
            tool_name=name,
            arguments=args,
            is_error=is_error,
            text=joined,
            structured=structured,
            latency_ms=dt_ms,
            raw=res if isinstance(res, dict) else {},
        )
