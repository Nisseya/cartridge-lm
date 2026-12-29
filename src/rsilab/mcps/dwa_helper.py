"""DWA Slides MCP helper guaranteeing `DWA_BROWSER` is always configured."""

from __future__ import annotations

import os
from pathlib import Path

DWA_BIN = Path("/home/nisseya/slides/cli-rs/target/release/dwa")
DWA_BROWSER_DEFAULT = "/home/nisseya/.local/bin/dwa-chromium"
DWA_SKILL_MD_PATH = Path("/home/nisseya/slides/skills/dwa-slides/SKILL.md")


def ensure_dwa_browser_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Ensure `DWA_BROWSER` points to our verified userspace Chromium wrapper."""
    target = dict(os.environ if env is None else env)
    if Path(DWA_BROWSER_DEFAULT).exists():
        target.setdefault("DWA_BROWSER", DWA_BROWSER_DEFAULT)
        os.environ.setdefault("DWA_BROWSER", DWA_BROWSER_DEFAULT)
    return target


def dwa_mcp_command(sandbox_dir: Path | str) -> list[str]:
    return [str(DWA_BIN), "mcp", "--dir", str(sandbox_dir)]
