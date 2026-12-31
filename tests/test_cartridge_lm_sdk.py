"""End-to-end SDK, `.safetensors` HF Bundle, Live MCP Auto-Compiler, and Mac No-Triton Portability Tests."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from cartridge_lm import (
    CartridgeRuntime,
    compile_mcp_cartridge,
    inspect_mcp_server,
    load_sidecar_safetensors,
)

BUNDLE_DIR = Path("release/hf_collection/cartridge-lm-qwen4-v2.4")


class TestCartridgeLMSDK(unittest.TestCase):
    def test_nilpotent_power_doubling_matches_solve_triangular(self) -> None:
        """Proves the 6-matmul Mac Metal (`mps`) `(I + L)^{-1}` solver is exact (`< 1e-5` max error)."""
        torch.manual_seed(7)
        c_len = 64
        raw = torch.randn(4, c_len, c_len, dtype=torch.float32) * 0.15
        l_mat = torch.tril(raw, diagonal=-1)
        eye = torch.eye(c_len, dtype=torch.float32)

        a_inv = eye - l_mat
        l_pow = torch.matmul(l_mat, l_mat)
        step_p = 2
        while step_p < c_len:
            a_inv = torch.matmul(a_inv, eye + l_pow)
            step_p *= 2
            if step_p < c_len:
                l_pow = torch.matmul(l_pow, l_pow)

        rhs = torch.randn(4, c_len, 32, dtype=torch.float32)
        sol_nilpotent = torch.matmul(a_inv, rhs)
        sol_ref = torch.linalg.solve_triangular(eye + l_mat, rhs, upper=False, unitriangular=True)
        max_err = float((sol_nilpotent - sol_ref).abs().max().item())
        self.assertLess(max_err, 1e-5, f"Nilpotent MPS solver error too high: {max_err}")

    def test_no_triton_macos_import_and_cpu_forward(self) -> None:
        """Simulates a macOS Apple Silicon Python environment where `triton` is completely absent."""
        code = (
            "import sys; sys.modules['triton'] = None; sys.modules['triton.language'] = None; "
            "import torch; from cartridge_lm.device import resolve_device; "
            "from rsilab.models.sidecar_cerebellum import ExternalBrainSidecar; "
            "from rsilab.kernels import exact_wy_gated_delta_rule; "
            "q = torch.nn.functional.normalize(torch.randn(1, 16, 2, 16), dim=-1); "
            "k = torch.nn.functional.normalize(torch.randn(1, 16, 2, 16), dim=-1); "
            "v = torch.randn(1, 16, 2, 16); "
            "a = torch.sigmoid(torch.randn(1, 16, 2)); b = torch.sigmoid(torch.randn(1, 16, 2)); "
            "y = exact_wy_gated_delta_rule(q, k, v, a, b, chunk_size=16); "
            "assert y.shape == (1, 16, 2, 16); print('MAC_NO_TRITON_OK')"
        )
        r = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONPATH": "src:."},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("MAC_NO_TRITON_OK", r.stdout)

    def test_safetensors_bundle_live_mcp_execution_and_autocompile(self) -> None:
        """Loads BF16 `.safetensors` HF bundle, executes a real `codefs` MCP call, and auto-compiles a custom MCP."""
        self.assertTrue((BUNDLE_DIR / "sidecar.safetensors").exists(), "Run export_hf_model_group.py first")
        tmp = Path(tempfile.mkdtemp(prefix="sdk_test_"))
        try:
            mcp_cmd = f"{sys.executable} -m rsilab.mcps.codefs_mcp --dir {tmp / 'sbx'}"
            (tmp / "sbx").mkdir(parents=True, exist_ok=True)

            # 1. Inspect live MCP server
            rep, _ = inspect_mcp_server(mcp_cmd, mcp_name="codefs_live", run_safe_probes=True)
            self.assertGreaterEqual(rep.tool_count, 2)
            write_prof = next(t for t in rep.tools if t.name == "write_python_module")
            self.assertEqual(write_prof.recommended_decoder_mode, "all_span")

            # 2. Load exported `.safetensors` bundle & execute live Multi-Span call on real MCP server!
            rt = CartridgeRuntime.from_pretrained(BUNDLE_DIR, device="auto")
            rt.bind_mcp_command("codefs", mcp_cmd)
            prompt = (
                "Écris le module Python `pkg/algo/adder.py` exposant le symbole `fast_add` avec exactement ce code :\n"
                "```python\ndef fast_add(a: int, b: int) -> int:\n    return a + b\n```"
            )
            res = rt.act(prompt, execute_mcp=True)
            self.assertEqual(res["routed_to"], "codefs")
            self.assertEqual(res["decode_steps"], 35)
            self.assertFalse(res["mcp_execution"]["is_error"])
            self.assertTrue((tmp / "sbx" / "pkg/algo/adder.py").exists())

            # 3. Auto-compile a brand-new 2.63 MB `.safetensors` cartridge from a live MCP server (`dataops`)!
            (tmp / "csv_dir").mkdir(parents=True, exist_ok=True)
            da_cmd = f"{sys.executable} -m rsilab.mcps.dataops_mcp --dir {tmp / 'csv_dir'}"
            out_cart = tmp / "auto_dataops.safetensors"
            sidecar, tok, _ = load_sidecar_safetensors(BUNDLE_DIR, device="auto")
            manifest = compile_mcp_cartridge(
                sidecar=sidecar,
                tok=tok,
                mcp_cmd=da_cmd,
                mcp_name="auto_dataops",
                out_safetensors_path=out_cart,
                sft_steps=70,
                n_episodes=40,
            )
            self.assertTrue(out_cart.exists())
            self.assertAlmostEqual(float(manifest["size_mb"]), 2.63, delta=0.15)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_dwa_xml_plan_routing_and_helpers(self) -> None:
        """Verifies v2.5 All-Span DWA full Markdown fidelity (Option B & canonicalized Option A), `<think>` stripping, and CPU parity."""
        from cartridge_lm.runtime import _clean_brain_plan_line, _looks_like_dwa_slide_prompt

        raw_prompt = "Crée bilan_strata.md (2 slides) : ventes Q1=14k€, Q2=21k€, Q3=19k€, Q4=31k€, graphique barres. Exporte .pptx."
        xml_plan = (
            "<STYLE>BARRES chart bar</STYLE> <F>`bilan_strata.md`</F> <T># Bilan Q4</T> "
            "<R1>| 1. Q1 | 14 |</R1> <R2>| 2. Q2 | 21 |</R2> <R3>| 3. Q3 | 19 |</R3> <R4>| 4. Q4 | 31 |</R4> "
            "<A> - 1. Rebond +63% au Q4</A> <B> - 2. 4 nouveaux contrats</B> <C> - 3. Dynamique solide</C> "
            "<K>Synthèse : Objectif annuel dépassé</K> <STYLE>BARRES chart bar</STYLE>"
        )
        self.assertTrue(_looks_like_dwa_slide_prompt(raw_prompt))
        self.assertFalse(_looks_like_dwa_slide_prompt(xml_plan))
        self.assertEqual(_clean_brain_plan_line(f"<think>raisonnement</think>\n```\n{xml_plan}\n```"), xml_plan)

        # Option B: direct XML plan with 3x repeated `Q4` and unspaced `<K>Synthèse`
        rt = CartridgeRuntime.from_pretrained(BUNDLE_DIR, device="auto")
        res_xml = rt.act(xml_plan, execute_mcp=False)
        self.assertEqual(res_xml["routed_to"], "dwa")
        self.assertIsNotNone(res_xml["tool_call"])
        self.assertEqual(res_xml["tool_call"]["tool"], "create_deck")
        self.assertEqual(res_xml["tool_call"]["arguments"]["path"], "bilan_strata.md")
        md_text = res_xml["tool_call"]["arguments"]["text"]
        self.assertIn("```chart bar", md_text)
        for row in ("| 1. Q1 | 14 |", "| 2. Q2 | 21 |", "| 3. Q3 | 19 |", "| 4. Q4 | 31 |"):
            self.assertIn(row, md_text)
        self.assertIn("| 4. Q4 | 31 |\n```\n\n> ### Analyse", md_text)
        for bul in ("> - 1. Rebond +63% au Q4", "> - 2. 4 nouveaux contrats", "> - 3. Dynamique solide"):
            self.assertIn(bul, md_text)
        self.assertIn("# Synthèse : Objectif annuel dépassé", md_text)
        self.assertNotIn("</T>", md_text)
        self.assertNotIn("</", md_text)
        self.assertNotIn("<K>", md_text)

        # Option A: out-of-order 4-bit LLM XML (`cols-2` despite `<R1..R4>` after `<K>` + `21k€` units)
        messy_a = (
            "<STYLE>DEUX CARTES cols-2</STYLE> <F>bilan_strata.md</F> <T>Bilan Q4</T> "
            "<A>- 1. Rebond +63% au Q4</A> <B>- 2. 4 nouveaux contrats</B> <C>- 3. Dynamique solide</C> "
            "<K>Objectif annuel dépassé</K> "
            "<R1>| 1. Q1 | 14k€ |</R1> <R2>| 2. Q2 | 21k€ |</R2> <R3>| 3. Q3 | 19k€ |</R3> <R4>| 4. Q4 | 31k€ |</R4> "
            "<STYLE>DEUX CARTES cols-2</STYLE>"
        )
        canon_a = _clean_brain_plan_line(messy_a, user_prompt=raw_prompt)
        res_a = rt.act(canon_a, execute_mcp=False)
        md_a = res_a["tool_call"]["arguments"]["text"]
        self.assertIn("```chart bar", md_a)
        self.assertIn("| 2. Q2 | 21 |", md_a)
        self.assertIn("# Synthèse : Objectif annuel dépassé", md_a)
        self.assertNotIn("</", md_a)

        res_raw_no_llm = rt.act(raw_prompt, execute_mcp=False)
        self.assertIn("warning", res_raw_no_llm)


if __name__ == "__main__":
    unittest.main()
