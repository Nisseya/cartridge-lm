"""Minimal, zero-dependency JSON-RPC 2.0 MCP stdio server base (protocol 2025-03-26)."""

from __future__ import annotations

import json
import sys
import traceback
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolDef:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], tuple[bool, dict[str, Any]]]


class StdioMCPServer:
    """Newline-delimited JSON-RPC 2.0 MCP stdio server compatible with `MCPStdioClient`."""

    def __init__(self, name: str, version: str, instructions: str, tools: list[ToolDef]) -> None:
        self.name = name
        self.version = version
        self.instructions = instructions
        self.tools = tools
        self.tools_by_name = {t.name: t for t in tools}

    def _reply(self, req_id: Any, result: dict[str, Any]) -> None:
        msg = {"jsonrpc": "2.0", "id": req_id, "result": result}
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    def _error(self, req_id: Any, code: int, message: str) -> None:
        msg = {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    def serve_forever(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                self._error(None, -32700, f"Parse error: {exc}")
                continue

            req_id = req.get("id")
            method = req.get("method", "")
            params = req.get("params") or {}

            # JSON-RPC notification (no id -> no reply)
            if req_id is None:
                continue

            if method == "initialize":
                self._reply(
                    req_id,
                    {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": self.name, "version": self.version},
                        "instructions": self.instructions,
                    },
                )
            elif method == "tools/list":
                self._reply(
                    req_id,
                    {
                        "tools": [
                            {
                                "name": t.name,
                                "description": t.description,
                                "inputSchema": t.input_schema,
                            }
                            for t in self.tools
                        ]
                    },
                )
            elif method == "tools/call":
                tname = str(params.get("name", ""))
                targs = params.get("arguments") or {}
                tool = self.tools_by_name.get(tname)
                if tool is None:
                    self._reply(
                        req_id,
                        {
                            "isError": True,
                            "content": [{"type": "text", "text": f"Unknown tool: {tname}"}],
                            "structuredContent": {"error": f"Unknown tool: {tname}"},
                        },
                    )
                    continue
                try:
                    is_err, payload = tool.handler(targs if isinstance(targs, dict) else {})
                    text = json.dumps(payload, ensure_ascii=False)
                    self._reply(
                        req_id,
                        {
                            "isError": bool(is_err),
                            "content": [{"type": "text", "text": text}],
                            "structuredContent": payload,
                        },
                    )
                except Exception as exc:
                    payload = {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-600:]}
                    self._reply(
                        req_id,
                        {
                            "isError": True,
                            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                            "structuredContent": payload,
                        },
                    )
            else:
                self._error(req_id, -32601, f"Method not found: {method}")
