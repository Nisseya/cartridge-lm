"""Unit + live integration tests for the Cartridge-LM MCP Harness (`mcp_client` + `mcp_agent`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rsilab.harness.mcp_agent import MCPAgentLoop, build_mcp_prompt, parse_model_action
from rsilab.harness.mcp_client import (
    MCPStdioClient,
    MCPTool,
    format_tools_compact,
    validate_tool_arguments,
)

DWA_BIN = Path("/home/nisseya/slides/cli-rs/target/release/dwa")


def test_parse_model_action_variants() -> None:
    a1 = parse_model_action('<tool_call>{"name": "list_themes", "arguments": {}}</tool_call>')
    assert a1.kind == "tool_call"
    assert a1.strict_tag is True
    assert a1.tool_name == "list_themes"
    assert a1.arguments == {}

    a2 = parse_model_action('<tool_call>{"name": "create_deck", "arguments": {"path": "a.md", "text": "# Hi"}}')
    assert a2.kind == "tool_call"
    assert a2.strict_tag is False
    assert a2.arguments == {"path": "a.md", "text": "# Hi"}

    a3 = parse_model_action('<tool_call>{"name": "create_deck", broken json}</tool_call>')
    assert a3.kind == "invalid_tool_call"
    assert a3.parse_error is not None

    a4 = parse_model_action("<final>Deck created with 2 slides.</final>")
    assert a4.kind == "final"
    assert a4.final_text == "Deck created with 2 slides."

    a5 = parse_model_action('{"name": "list_decks", "arguments": {"recursive": true}}')
    assert a5.kind == "tool_call"
    assert a5.strict_tag is False
    assert a5.tool_name == "list_decks"


def test_validate_tool_arguments_rules() -> None:
    tools = {
        "create_theme": MCPTool(
            name="create_theme",
            description="Create a theme",
            input_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "primary": {"type": "string"},
                    "install": {"type": "boolean"},
                    "mode": {"type": "string", "enum": ["slides", "document"]},
                },
                "required": ["name", "primary"],
            },
        )
    }

    ok, errs = validate_tool_arguments(tools, "create_theme", {"name": "Ocean", "primary": "#0055aa"})
    assert ok and errs == []

    ok, errs = validate_tool_arguments(tools, "missing_tool", {})
    assert not ok and "Unknown tool" in errs[0]

    ok, errs = validate_tool_arguments(tools, "create_theme", {"name": "Ocean"})
    assert not ok and "primary" in errs[0]

    ok, errs = validate_tool_arguments(
        tools, "create_theme", {"name": "Ocean", "primary": "#0055aa", "install": "yes"}
    )
    assert not ok and "boolean" in errs[0]

    ok, errs = validate_tool_arguments(
        tools, "create_theme", {"name": "Ocean", "primary": "#0055aa", "extra_key": 1}
    )
    assert not ok and "Unknown argument" in errs[0]

    ok, errs = validate_tool_arguments(
        tools, "create_theme", {"name": "Ocean", "primary": "#0055aa", "mode": "invalid"}
    )
    assert not ok and "must be one of" in errs[0]


@pytest.mark.skipif(not DWA_BIN.exists(), reason="Local dwa binary not found")
def test_live_dwa_mcp_stdio_roundtrip_and_agent_self_repair(tmp_path: Path) -> None:
    """Connects the real MCP harness to `dwa mcp --dir <tmp_path>` and tests full tool + repair loop."""
    with MCPStdioClient([str(DWA_BIN), "mcp", "--dir", str(tmp_path)]) as client:
        assert client.server_info.get("name") == "dwa-local-mcp"
        tool_names = {t.name for t in client.tools}
        assert {"create_deck", "edit_deck", "read_deck", "check_file", "list_decks", "list_themes", "create_theme"} <= tool_names

        compact = format_tools_compact(client.tools)
        assert "create_deck(path: string" in compact

        # 1. Deterministic live MCP tool calls
        themes = client.call_tool("list_themes", {})
        assert not themes.is_error
        assert themes.structured is not None and themes.structured["count"] >= 1

        # 2. Multi-turn MCPAgentLoop with scripted model that makes 1 intentional schema error then self-repairs!
        deck_md = (
            "---\nmarp: true\ntheme: DWA\n---\n\n"
            "<!-- _class: title -->\n\n"
            "# Cartridge-LM Demo\n\n"
            "## Live MCP Harness Test\n\n"
            "---\n\n"
            "<!-- _class: content with-title cols-2 cards -->\n\n"
            "# Architecture\n\n"
            "> ## RAM\n>\n> 15 layers of Exact-WY Gated DeltaNet\n\n"
            "<!-- -->\n\n"
            "> ## CPU\n>\n> 5 layers of Asymmetric Cross-MoD\n"
        )
        scripted_turns = iter(
            [
                # Turn 1: intentional missing required `path` argument -> validator must catch & feed back error!
                {"text": '<tool_call>{"name": "create_deck", "arguments": {"title": "Broken"}}</tool_call>', "tokens": 12, "seconds": 0.01},
                # Turn 2: corrected create_deck call -> real DWA MCP writes .md + validates + exports .pptx!
                {"text": f'<tool_call>{json.dumps({"name": "create_deck", "arguments": {"path": "demo.md", "text": deck_md}})}</tool_call>', "tokens": 64, "seconds": 0.02},
                # Turn 3: surgical edit_deck
                {"text": '<tool_call>{"name": "edit_deck", "arguments": {"path": "demo.md", "search": "Live MCP Harness Test", "replace": "Verified End-to-End"}}</tool_call>', "tokens": 25, "seconds": 0.01},
                # Turn 4: final answer
                {"text": "<final>Created and edited demo.md with valid PPTX export.</final>", "tokens": 10, "seconds": 0.01},
            ]
        )

        def fake_generate(prompt: str) -> dict[str, Any]:
            assert "### Tools" in prompt
            return next(scripted_turns)

        loop = MCPAgentLoop(client, fake_generate)
        res = loop.run("Create a 2-slide demo deck about Cartridge-LM and update its subtitle.", max_turns=5)

        assert res["turns"] == 4
        assert res["tool_calls_attempted"] == 3
        assert res["tool_calls_valid_json"] == 3
        assert res["tool_calls_schema_ok"] == 2  # Turn 1 blocked by validator, Turns 2 & 3 valid
        assert res["tool_calls_exec_ok"] == 2
        assert res["trace"][0]["schema_ok"] is False
        assert res["trace"][1]["mcp_is_error"] is False
        assert res["trace"][2]["mcp_is_error"] is False
        assert "demo.md" in (res["final_answer"] or "")

        # Verify actual files on disk inside tmp_path
        md_file = tmp_path / "demo.md"
        assert md_file.exists()
        assert "Verified End-to-End" in md_file.read_text(encoding="utf-8")
        assert res["trace"][1]["mcp_structured"]["slide_count"] == 2
        assert res["trace"][1]["mcp_structured"]["issues"] == []
        if res["trace"][1]["mcp_structured"].get("exported"):
            pptx_file = tmp_path / "demo.pptx"
            assert pptx_file.exists() and pptx_file.stat().st_size > 10_000

        # Verify check_file, read_deck, list_decks, and create_theme (sandboxed, install=False)
        chk = client.call_tool("check_file", {"path": "demo.md"})
        assert not chk.is_error
        assert chk.structured is not None
        assert chk.structured.get("errors", 0) == 0

        listed = client.call_tool("list_decks", {})
        assert not listed.is_error
        assert listed.structured is not None and listed.structured["count"] == 1

        theme_res = client.call_tool(
            "create_theme",
            {"name": "SandboxBlue", "primary": "#0057B8", "install": False, "install_project": False},
        )
        assert not theme_res.is_error
        assert (tmp_path / "SandboxBlue.css").exists()
