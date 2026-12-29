"""Local MCP server suite (`dwa`, `typst`, `sql`, `git`) + 60-task benchmark & oracles."""

from rsilab.mcps.dwa_helper import DWA_BIN, DWA_BROWSER_DEFAULT, ensure_dwa_browser_env

__all__ = ["DWA_BIN", "DWA_BROWSER_DEFAULT", "ensure_dwa_browser_env"]
