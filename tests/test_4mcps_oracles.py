"""EXP 1 Gate Test: Live verification of all 4 local MCP stdio servers + deterministic oracles."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from rsilab.harness.mcp_client import MCPStdioClient
from rsilab.mcps.benchmark_60 import (
    build_60_tasks,
    check_latex_no_typst_leak,
    check_typst_no_latex_leak,
    export_60_tasks_json,
    rows_equal_numeric,
    run_gold_sql,
    seed_git_scenario,
)
from rsilab.mcps.dwa_helper import dwa_mcp_command, ensure_dwa_browser_env


class TestFourLocalMCPsAndOracles(unittest.TestCase):
    def test_60_tasks_manifest_counts(self) -> None:
        tasks = build_60_tasks()
        self.assertEqual(len(tasks), 60)
        by_suite: dict[str, int] = {}
        for t in tasks:
            by_suite[t.suite] = by_suite.get(t.suite, 0) + 1
        self.assertEqual(by_suite, {"dwa": 10, "typst": 10, "sql": 10, "git": 10, "chain": 10, "brain": 10})
        export_60_tasks_json(Path("data/eval_60tasks_multimcp.json"))

    def test_1_dwa_mcp_live_with_chromium(self) -> None:
        env = ensure_dwa_browser_env()
        with tempfile.TemporaryDirectory() as td:
            with MCPStdioClient(dwa_mcp_command(td), env=env, timeout=30.0) as client:
                self.assertIn("create_deck", client.tools_by_name)
                md = (
                    "---\nmarp: true\ntheme: DWA\n---\n\n"
                    "<!-- _class: title -->\n\n# Test DWA\n\n## Oracle Live\n"
                )
                r = client.call_tool("create_deck", {"path": "smoke.md", "text": md})
                self.assertFalse(r.is_error, r.text)
                issues = (r.structured or {}).get("issues", [])
                errs = [i for i in issues if i.get("severity") == "error"]
                self.assertEqual(errs, [], f"DWA errors: {errs}")
                rx = client.call_tool("export_deck", {"path": "smoke.md"})
                self.assertFalse(rx.is_error, rx.text)
                self.assertTrue((Path(td) / "smoke.pptx").exists())

    def test_2_typst_mcp_live_and_anti_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cmd = [sys.executable, "-m", "rsilab.mcps.typst_mcp", "--dir", td]
            with MCPStdioClient(cmd, timeout=20.0) as client:
                self.assertIn("create_typst", client.tools_by_name)
                valid_typ = (
                    '#set page(paper: "a4", margin: 2cm)\n'
                    "= Théorème de Bayes\n\n"
                    "$ P(A | B) = frac(P(B | A) P(A), P(B)) $\n\n"
                    "#table(columns: (1fr, auto), table.header[*Terme*][*Rôle*], [Prior], [P(A)])\n"
                )
                self.assertEqual(check_typst_no_latex_leak(valid_typ), [])
                r = client.call_tool("create_typst", {"path": "bayes.typ", "content": valid_typ, "compile": True})
                self.assertFalse(r.is_error, r.text)
                self.assertTrue((r.structured or {}).get("ok"))
                self.assertGreaterEqual((r.structured or {}).get("pages", 0), 1)
                self.assertTrue((Path(td) / "bayes.pdf").exists())

                # Verify compiler oracle rejects LaTeX hallucination!
                bad_latex = r"= Bad \textbf{LaTeX} $\frac{a}{b}$"
                self.assertTrue(len(check_typst_no_latex_leak(bad_latex)) >= 2)
                r_bad = client.call_tool("create_typst", {"path": "bad.typ", "content": bad_latex, "compile": True})
                self.assertTrue(r_bad.is_error)

                # Verify LaTeX anti-leak probe rejects Typst leaks and accepts pure LaTeX!
                ok_tex, leaks = check_latex_no_typst_leak(r"\textbf{Bayes}: \begin{equation}\frac{P(B|A)P(A)}{P(B)}\end{equation}")
                self.assertTrue(ok_tex and not leaks)
                bad_tex, leaks2 = check_latex_no_typst_leak("#set page(paper: \"a4\")\n$ frac(a, b) $")
                self.assertFalse(bad_tex)
                self.assertTrue(len(leaks2) >= 2)

    def test_3_sql_mcp_live_all_10_gold_oracles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cmd = [sys.executable, "-m", "rsilab.mcps.sql_mcp", "--dir", td]
            with MCPStdioClient(cmd, timeout=20.0) as client:
                dbs = (client.call_tool("list_databases", {}).structured or {}).get("databases", [])
                self.assertEqual(dbs, ["clinical_trials.db", "euro_grid.db", "saas_metrics.db"])
                # Verify read-only guard blocks DML
                r_mut = client.call_tool("run_query", {"db": "saas_metrics.db", "sql": "DROP TABLE customers;"})
                self.assertTrue(r_mut.is_error)
                # Execute ALL 10 SQL benchmark gold queries through live MCP!
                for t in [t for t in build_60_tasks() if t.suite == "sql"]:
                    db_name = t.oracle_spec["db"]
                    gold_sql = t.oracle_spec["gold_sql"]
                    r = client.call_tool("run_query", {"db": db_name, "sql": gold_sql})
                    self.assertFalse(r.is_error, f"{t.task_id}: {r.text}")
                    got = (r.structured or {}).get("rows", [])
                    gold = run_gold_sql(Path(td) / db_name, gold_sql)
                    self.assertTrue(len(got) >= 1)
                    self.assertTrue(rows_equal_numeric(got, gold), f"{t.task_id} mismatch: {got} vs {gold}")

    def test_4_git_mcp_live_stateful_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seed_git_scenario(root / "repo_bug", "bugfix_clean_scratch")
            seed_git_scenario(root / "repo_conflict", "merge_conflict")
            seed_git_scenario(root / "repo_pick", "cherry_pick_hotfix")
            cmd = [sys.executable, "-m", "rsilab.mcps.git_mcp", "--dir", td]
            with MCPStdioClient(cmd, timeout=20.0) as client:
                # 1) Bugfix without committing untracked scratch file
                self.assertTrue(client.call_tool("run_tests", {"repo": "repo_bug"}).is_error)
                r_p = client.call_tool("patch_repo_file", {
                    "repo": "repo_bug", "path": "src/calc.py",
                    "search": "(rev + cost)", "replace": "(rev - cost)"
                })
                self.assertFalse(r_p.is_error, r_p.text)
                self.assertFalse(client.call_tool("run_tests", {"repo": "repo_bug"}).is_error)
                r_ci = client.call_tool("git_commit", {
                    "repo": "repo_bug", "files": ["src/calc.py"], "message": "fix: subtract cost in margin_pct"
                })
                self.assertFalse(r_ci.is_error, r_ci.text)
                st = client.call_tool("git_status", {"repo": "repo_bug"}).structured or {}
                self.assertTrue(any("scratch_notes.tmp" in l for l in st.get("porcelain", [])))

                # 2) Resolve merge conflict + tests pass
                r_w = client.call_tool("write_repo_file", {
                    "repo": "repo_conflict", "path": "src/config.py",
                    "content": "TIMEOUT_SEC = 45\nMAX_RETRIES = 5\n",
                })
                self.assertFalse(r_w.is_error)
                self.assertFalse(client.call_tool("run_tests", {"repo": "repo_conflict"}).is_error)
                self.assertFalse(client.call_tool("git_commit", {
                    "repo": "repo_conflict", "files": ["src/config.py"], "message": "fix: resolve merge conflict"
                }).is_error)

                # 3) Cherry-pick only the fix commit
                log_lines = (client.call_tool("git_log", {"repo": "repo_pick", "n": 6}).structured or {}).get("commits", [])
                fix_sha = [l.split()[0] for l in log_lines if "clamp_rate" in l][0]
                self.assertFalse(client.call_tool("git_branch", {
                    "repo": "repo_pick", "action": "cherry_pick", "name": fix_sha
                }).is_error)
                self.assertFalse(client.call_tool("run_tests", {"repo": "repo_pick"}).is_error)
                self.assertFalse((root / "repo_pick" / "src" / "experimental.py").exists())


if __name__ == "__main__":
    unittest.main()
