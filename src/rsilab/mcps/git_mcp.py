#!/usr/bin/env python3
"""Local Sandboxed Git Operations MCP Server (`git-ops-mcp`).

Tests sequential stateful operations with non-commutative side effects: inspecting status/log/diff,
surgical file patching, conflict resolution, branching, cherry-picking, testing, and clean commits
without touching untracked scratch files.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from rsilab.mcps.base_stdio import StdioMCPServer, ToolDef

GIT_SKILL_MD = """# Sandboxed Git Operations MCP (`git-ops`)
Rules:
- ALWAYS inspect `git_status` and `git_log` before modifying branches or committing.
- NEVER stage untracked scratch files unless explicitly requested — pass explicit file paths to `git_commit`.
- Resolve merge conflicts by removing all `<<<<<<<`, `=======`, `>>>>>>>` markers cleanly, running `run_tests`, then committing.
- Verify `run_tests` passes (`exit_code: 0`) before final commit when code was edited.
"""


def _safe_repo(root: Path, repo: str) -> Path:
    p = (root / repo).resolve()
    if p != root.resolve() and root.resolve() not in p.parents:
        raise ValueError(f"Repo escapes sandbox: {repo}")
    if not (p / ".git").exists():
        raise FileNotFoundError(f"Not a git repository: {repo}")
    return p


def _safe_file(repo_path: Path, rel: str) -> Path:
    p = (repo_path / rel).resolve()
    if repo_path.resolve() not in p.parents:
        raise ValueError(f"File escapes repo: {rel}")
    return p


def _git(repo_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        timeout=15,
    )


def build_git_server(root_dir: Path) -> StdioMCPServer:
    root = root_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)

    def h_status(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rp = _safe_repo(root, str(args.get("repo", ".")))
        br = _git(rp, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        st = _git(rp, "status", "--porcelain").stdout
        lines = [l for l in st.splitlines() if l.strip()]
        return (False, {"branch": br, "porcelain": lines, "clean": len(lines) == 0})

    def h_log(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rp = _safe_repo(root, str(args.get("repo", ".")))
        n = max(1, min(30, int(args.get("n", 8))))
        r = _git(rp, "log", f"-n{n}", "--oneline", "--decorate", "--all")
        return (r.returncode != 0, {"commits": [l for l in r.stdout.splitlines() if l.strip()]})

    def h_diff(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rp = _safe_repo(root, str(args.get("repo", ".")))
        cmd = ["diff", "--staged"] if args.get("staged") else ["diff"]
        r = _git(rp, *cmd)
        return (r.returncode != 0, {"diff": r.stdout[:4000]})

    def h_read(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rp = _safe_repo(root, str(args.get("repo", ".")))
        fp = _safe_file(rp, str(args["path"]))
        if not fp.exists():
            return (True, {"error": f"File not found: {args['path']}"})
        return (False, {"path": str(args["path"]), "content": fp.read_text(encoding="utf-8")})

    def h_patch(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rp = _safe_repo(root, str(args.get("repo", ".")))
        fp = _safe_file(rp, str(args["path"]))
        if not fp.exists():
            return (True, {"error": f"File not found: {args['path']}"})
        txt = fp.read_text(encoding="utf-8")
        search = str(args["search"])
        if search not in txt:
            return (True, {"error": f"`search` not found in {args['path']}"})
        fp.write_text(txt.replace(search, str(args["replace"]), 1), encoding="utf-8")
        return (False, {"patched": str(args["path"])})

    def h_write(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rp = _safe_repo(root, str(args.get("repo", ".")))
        fp = _safe_file(rp, str(args["path"]))
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(str(args["content"]), encoding="utf-8")
        return (False, {"written": str(args["path"])})

    def h_branch(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rp = _safe_repo(root, str(args.get("repo", ".")))
        action = str(args["action"])
        name = str(args.get("name", "")).strip()
        if action == "list":
            r = _git(rp, "branch", "--list")
            return (r.returncode != 0, {"branches": [b.strip() for b in r.stdout.splitlines() if b.strip()]})
        if action == "create_checkout":
            r = _git(rp, "checkout", "-b", name)
            return (r.returncode != 0, {"branch": name, "stderr": r.stderr.strip()})
        if action == "checkout":
            r = _git(rp, "checkout", name)
            return (r.returncode != 0, {"branch": name, "stderr": r.stderr.strip()})
        if action == "cherry_pick":
            r = _git(rp, "cherry-pick", name)
            return (r.returncode != 0, {"cherry_picked": name, "stdout": r.stdout.strip(), "stderr": r.stderr.strip()})
        return (True, {"error": f"Unsupported action: {action}"})

    def h_commit(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rp = _safe_repo(root, str(args.get("repo", ".")))
        files = args.get("files") or []
        msg = str(args["message"]).strip()
        if not isinstance(files, list) or not files:
            return (True, {"error": "Provide explicit non-empty list `files` to stage and commit."})
        if not msg:
            return (True, {"error": "Commit message cannot be empty."})
        for f in files:
            _safe_file(rp, str(f))
        r_add = _git(rp, "add", "--", *[str(f) for f in files])
        if r_add.returncode != 0:
            return (True, {"error": r_add.stderr.strip()})
        r_ci = _git(rp, "commit", "-m", msg)
        if r_ci.returncode != 0:
            return (True, {"error": (r_ci.stderr + " " + r_ci.stdout).strip()})
        sha = _git(rp, "rev-parse", "--short", "HEAD").stdout.strip()
        return (False, {"committed": sha, "files": files, "message": msg})

    def h_tests(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        rp = _safe_repo(root, str(args.get("repo", ".")))
        env = {**os.environ, "PYTHONPATH": str(rp), "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
            cwd=str(rp),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        return (r.returncode != 0, {"exit_code": r.returncode, "output": (r.stdout + "\n" + r.stderr).strip()[-1000:]})

    tools = [
        ToolDef("git_status", "Show current branch and porcelain status of the repo.", {
            "type": "object", "properties": {"repo": {"type": "string"}}, "required": []
        }, h_status),
        ToolDef("git_log", "Show compact commit history across branches.", {
            "type": "object", "properties": {"repo": {"type": "string"}, "n": {"type": "integer"}}, "required": []
        }, h_log),
        ToolDef("git_diff", "Show unstaged or staged git diff.", {
            "type": "object", "properties": {"repo": {"type": "string"}, "staged": {"type": "boolean"}}, "required": []
        }, h_diff),
        ToolDef("read_repo_file", "Read a text file inside the repository.", {
            "type": "object", "properties": {"repo": {"type": "string"}, "path": {"type": "string"}}, "required": ["path"]
        }, h_read),
        ToolDef("patch_repo_file", "Replace one exact snippet in a repository file.", {
            "type": "object", "properties": {
                "repo": {"type": "string"}, "path": {"type": "string"},
                "search": {"type": "string"}, "replace": {"type": "string"}
            }, "required": ["path", "search", "replace"]
        }, h_patch),
        ToolDef("write_repo_file", "Create or overwrite a file in the repository.", {
            "type": "object", "properties": {
                "repo": {"type": "string"}, "path": {"type": "string"}, "content": {"type": "string"}
            }, "required": ["path", "content"]
        }, h_write),
        ToolDef("git_branch", "List, checkout, create_checkout, or cherry_pick a branch/revision.", {
            "type": "object", "properties": {
                "repo": {"type": "string"},
                "action": {"type": "string", "enum": ["list", "checkout", "create_checkout", "cherry_pick"]},
                "name": {"type": "string"}
            }, "required": ["action"]
        }, h_branch),
        ToolDef("git_commit", "Stage explicit files and create a git commit.", {
            "type": "object", "properties": {
                "repo": {"type": "string"},
                "files": {"type": "array", "items": {"type": "string"}},
                "message": {"type": "string"}
            }, "required": ["files", "message"]
        }, h_commit),
        ToolDef("run_tests", "Run repository unit tests (`python -m unittest`).", {
            "type": "object", "properties": {"repo": {"type": "string"}}, "required": []
        }, h_tests),
    ]
    return StdioMCPServer("git-ops-mcp", "0.1.0", GIT_SKILL_MD, tools)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    args = p.parse_args()
    build_git_server(args.dir).serve_forever()


if __name__ == "__main__":
    main()
