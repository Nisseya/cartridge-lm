"""MCP Tool-Calling Agent Loop backed by CartridgeRuntime (or any generation backend)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from rsilab.harness.mcp_client import (
    MCPStdioClient,
    MCPTool,
    format_tools_compact,
    validate_tool_arguments,
)

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
FINAL_OPEN = "<final>"
FINAL_CLOSE = "</final>"

DEFAULT_SYSTEM_RULES = (
    "You are an assistant connected to an MCP server. "
    "To call a tool, output ONLY:\n"
    '<tool_call>{"name": "<tool_name>", "arguments": {...}}</tool_call>\n'
    "When finished, output:\n"
    "<final>concise answer</final>"
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FINAL_RE = re.compile(r"<final>(.*?)</final>", re.DOTALL)


@dataclass
class ParsedAction:
    kind: str  # "tool_call" | "final" | "invalid_tool_call" | "raw_text"
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    final_text: str | None = None
    strict_tag: bool = False
    parse_error: str | None = None


def _extract_balanced_json(text: str, start_idx: int) -> str | None:
    """Extract the first balanced JSON object starting at `start_idx`."""
    depth = 0
    in_str = False
    escape = False
    for i in range(start_idx, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_idx : i + 1]
    return None


def parse_model_action(text: str) -> ParsedAction:
    """Parse a model generation into a structured tool call or final answer."""
    stripped = text.strip()

    # 1. Strict `<tool_call>{...}</tool_call>` tag
    if TOOL_CALL_OPEN in stripped:
        open_idx = stripped.find(TOOL_CALL_OPEN)
        body = stripped[open_idx + len(TOOL_CALL_OPEN) :]
        close_idx = body.find(TOOL_CALL_CLOSE)
        has_close = close_idx != -1
        inner = body[:close_idx].strip() if has_close else body.strip()
        brace_idx = inner.find("{")
        if brace_idx == -1:
            return ParsedAction(
                kind="invalid_tool_call",
                strict_tag=has_close,
                parse_error="Found <tool_call> tag without a JSON object.",
            )
        candidate = _extract_balanced_json(inner, brace_idx) or inner[brace_idx:]
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return ParsedAction(
                kind="invalid_tool_call",
                strict_tag=has_close,
                parse_error=f"Malformed JSON inside <tool_call>: {exc}",
            )
        if not isinstance(obj, dict) or "name" not in obj:
            return ParsedAction(
                kind="invalid_tool_call",
                strict_tag=has_close,
                parse_error="JSON object inside <tool_call> must contain `name` and `arguments`.",
            )
        return ParsedAction(
            kind="tool_call",
            tool_name=str(obj["name"]),
            arguments=obj.get("arguments", {}),
            strict_tag=has_close,
        )

    # 2. Explicit `<final>...</final>`
    m_fin = _FINAL_RE.search(stripped)
    if m_fin:
        return ParsedAction(kind="final", final_text=m_fin.group(1).strip(), strict_tag=True)
    if FINAL_OPEN in stripped:
        idx = stripped.find(FINAL_OPEN)
        return ParsedAction(kind="final", final_text=stripped[idx + len(FINAL_OPEN) :].strip(), strict_tag=False)

    # 3. Lenient fallback: raw JSON object containing `"name"` and `"arguments"`
    brace_idx = stripped.find("{")
    if brace_idx != -1:
        candidate = _extract_balanced_json(stripped, brace_idx)
        if candidate:
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str) and "arguments" in obj:
                    return ParsedAction(
                        kind="tool_call",
                        tool_name=obj["name"],
                        arguments=obj["arguments"],
                        strict_tag=False,
                    )
            except json.JSONDecodeError:
                pass

    return ParsedAction(kind="raw_text", final_text=stripped, strict_tag=False)


def build_mcp_prompt(
    *,
    tools: list[MCPTool],
    user_request: str,
    history: list[dict[str, str]] | None = None,
    domain_hint: str = "",
    few_shot_block: str = "",
) -> str:
    """Build a compact, exact-position-0 prompt for 1B MCP tool-calling."""
    parts = [
        "### System",
        DEFAULT_SYSTEM_RULES,
    ]
    if domain_hint:
        parts.append(domain_hint.strip())
    parts.append("\n### Tools\n" + format_tools_compact(tools))
    if few_shot_block:
        parts.append("\n### Examples\n" + few_shot_block.strip())
    parts.append(f"\n### User\n{user_request.strip()}")

    for turn in (history or []):
        role = turn["role"]
        content = turn["content"]
        if role == "assistant":
            parts.append(f"\n### Assistant\n{content}")
        elif role == "tool":
            parts.append(f"\n### ToolResult\n{content}")
    parts.append("\n### Assistant\n")
    return "\n".join(parts)


def _compact_observation(payload: dict[str, Any], max_chars: int = 900) -> str:
    """Keep tool observations short enough for a 1B context window."""
    if isinstance(payload, dict):
        # Drop huge verbose fields when not needed
        slim = {}
        for k, v in payload.items():
            if k in ("rendered_html", "rendered_css"):
                continue
            slim[k] = v
        txt = json.dumps(slim, ensure_ascii=False, separators=(",", ":"))
    else:
        txt = str(payload)
    if len(txt) > max_chars:
        txt = txt[: max_chars - 24] + '..."truncated":true}'
    return txt


class MCPAgentLoop:
    """Runs multi-turn tool calls from a model against a real MCPStdioClient."""

    def __init__(
        self,
        mcp_client: Any,
        generate_fn: Callable[[str], dict[str, Any]],
        *,
        domain_hint: str = "",
        few_shot_block: str = "",
        arg_guard: Callable[[str, dict[str, Any]], str | None] | None = None,
        compact_append_history: bool = False,
    ) -> None:
        self.mcp = mcp_client
        self.generate_fn = generate_fn
        self.domain_hint = domain_hint
        self.few_shot_block = few_shot_block
        self.arg_guard = arg_guard
        self.compact_append_history = compact_append_history

    def run(self, user_request: str, *, max_turns: int = 4) -> dict[str, Any]:
        history: list[dict[str, str]] = []
        trace: list[dict[str, Any]] = []
        final_answer: str | None = None
        tool_calls_attempted = 0
        tool_calls_valid_json = 0
        tool_calls_schema_ok = 0
        tool_calls_exec_ok = 0

        for turn_idx in range(1, max_turns + 1):
            prompt = build_mcp_prompt(
                tools=self.mcp.tools,
                user_request=user_request,
                history=history,
                domain_hint=self.domain_hint,
                few_shot_block=self.few_shot_block,
            )
            gen = self.generate_fn(prompt)
            raw_text = str(gen.get("text", ""))
            action = parse_model_action(raw_text)

            rec: dict[str, Any] = {
                "turn": turn_idx,
                "raw_output": raw_text,
                "tokens": gen.get("tokens", 0),
                "seconds": gen.get("seconds", 0.0),
                "parsed_kind": action.kind,
                "strict_tag": action.strict_tag,
            }

            if action.kind == "final":
                final_answer = action.final_text or ""
                rec["final_text"] = final_answer
                trace.append(rec)
                break

            if action.kind == "raw_text":
                # Model answered directly without calling a tool
                final_answer = action.final_text or ""
                rec["final_text"] = final_answer
                trace.append(rec)
                break

            tool_calls_attempted += 1
            if action.kind == "invalid_tool_call":
                rec["parse_error"] = action.parse_error
                trace.append(rec)
                history.append({"role": "assistant", "content": raw_text.strip()})
                history.append(
                    {
                        "role": "tool",
                        "content": json.dumps(
                            {"error": action.parse_error, "hint": 'Use <tool_call>{"name":"...","arguments":{...}}</tool_call>'},
                            ensure_ascii=False,
                        ),
                    }
                )
                continue

            # action.kind == "tool_call"
            tool_calls_valid_json += 1
            tname = action.tool_name or ""
            targs = action.arguments if isinstance(action.arguments, dict) else action.arguments
            rec["tool_name"] = tname
            rec["arguments"] = targs

            ok_schema, schema_errors = validate_tool_arguments(self.mcp.tools_by_name, tname, targs)
            rec["schema_ok"] = ok_schema
            if not ok_schema:
                rec["schema_errors"] = schema_errors
                trace.append(rec)
                history.append(
                    {
                        "role": "assistant",
                        "content": f"<tool_call>{json.dumps({'name': tname, 'arguments': targs}, ensure_ascii=False)}</tool_call>",
                    }
                )
                history.append(
                    {
                        "role": "tool",
                        "content": json.dumps({"schema_error": schema_errors}, ensure_ascii=False),
                    }
                )
                continue

            tool_calls_schema_ok += 1
            assert isinstance(targs, dict)
            if self.arg_guard is not None:
                guard_err = self.arg_guard(tname, targs)
                if guard_err:
                    rec["guard_blocked"] = guard_err
                    trace.append(rec)
                    history.append(
                        {
                            "role": "assistant",
                            "content": f"<tool_call>{json.dumps({'name': tname, 'arguments': targs}, ensure_ascii=False)}</tool_call>",
                        }
                    )
                    history.append({"role": "tool", "content": json.dumps({"error": guard_err}, ensure_ascii=False)})
                    continue

            call_res = self.mcp.call_tool(tname, targs)
            rec["mcp_is_error"] = call_res.is_error
            rec["mcp_latency_ms"] = call_res.latency_ms
            rec["mcp_structured"] = call_res.structured
            rec["mcp_text"] = call_res.text[:1200]
            if not call_res.is_error:
                tool_calls_exec_ok += 1
            trace.append(rec)

            obs = (
                _compact_observation(call_res.structured)
                if call_res.structured is not None
                else call_res.text[:900]
            )
            hist_args = targs
            if (
                self.compact_append_history
                and tname == "append_slide"
                and not call_res.is_error
                and isinstance(call_res.structured, dict)
                and call_res.structured.get("slide_count") is not None
            ):
                sc = call_res.structured["slide_count"]
                hist_args = {"path": targs.get("path", ""), "slide_markdown": f"<!-- slide {sc} written -->"}
            history.append(
                {
                    "role": "assistant",
                    "content": f"<tool_call>{json.dumps({'name': tname, 'arguments': hist_args}, ensure_ascii=False)}</tool_call>",
                }
            )
            history.append({"role": "tool", "content": obs})

        return {
            "request": user_request,
            "final_answer": final_answer,
            "turns": len(trace),
            "tool_calls_attempted": tool_calls_attempted,
            "tool_calls_valid_json": tool_calls_valid_json,
            "tool_calls_schema_ok": tool_calls_schema_ok,
            "tool_calls_exec_ok": tool_calls_exec_ok,
            "trace": trace,
        }
