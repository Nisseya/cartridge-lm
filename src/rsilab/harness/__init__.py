"""Cartridge-LM Agentic Harness: universal tools, MCP stdio bridge, and hot-swappable PKM/LoRA cartridges."""

from rsilab.harness.agent_loop import KernelOptimizationLoop
from rsilab.harness.cartridge_runtime import CartridgeRuntime
from rsilab.harness.mcp_agent import MCPAgentLoop, build_mcp_prompt, parse_model_action
from rsilab.harness.mcp_client import (
    MCPStdioClient,
    MCPTool,
    MCPToolCallResult,
    format_tools_compact,
    validate_tool_arguments,
)
from rsilab.harness.tools import (
    bench_triton_gpu,
    edit_patch,
    read_file,
    run_python,
    search_files,
)

__all__ = [
    "CartridgeRuntime",
    "KernelOptimizationLoop",
    "MCPAgentLoop",
    "MCPStdioClient",
    "MCPTool",
    "MCPToolCallResult",
    "build_mcp_prompt",
    "format_tools_compact",
    "parse_model_action",
    "validate_tool_arguments",
    "read_file",
    "edit_patch",
    "search_files",
    "run_python",
    "bench_triton_gpu",
]
