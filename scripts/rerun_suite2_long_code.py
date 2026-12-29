#!/usr/bin/env python3
"""Re-run Suite 2 (12 Standard Multi-Function Modules + 6 XL 130-190 Line Stress Modules) on live Basalt Qwen4-35B.

Uses the saved `sidecar_v23_6mcp.pt` router, recompiles `codefs_v23_span` with delexicalized span-interior training
(`delexicalize_body=True`) + `codefs_v22_token` ablation, verifies 15/15 Suite-1 `codefs` holdout parity, and runs:
  1. Tier A (12 unseen 45-85 line algorithms): `v2.3 Hybrid Span` vs `v2.2 Token-only` vs `Raw 35B Single-Line JSON`
  2. Tier B (6 unseen XL 130-190 line multi-component modules with heavy docstrings & quotes, `max_tokens=2400`):
     empirically measures the length/escaping crossover between `Raw 35B Single-Line JSON` and `v2.3 Hybrid Span`.
Updates `runs/v23_bench/cartridge_lm_v23_full_report.json` in place.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from rsilab.data.spec_hiding import SpecHidingEpisode
from rsilab.data.v23_mcp_generators import (
    LONG_CODE_12_TASKS,
    MCP_ORDER_6,
    build_v23_codefs_episodes,
    compile_v23_span_cartridge,
    decode_v23_hybrid_greedy,
    load_v23_6mcp_specs,
)
from rsilab.harness.mcp_client import MCPStdioClient
from rsilab.models.sidecar_cerebellum import ExternalBrainSidecar
from scripts.bench_qwen35_retention_crossdomain import _extract_code, _run_py_test
from scripts.run_exp3_tier_s_spec_hiding import collate_episodes
from scripts.run_exp4_tier_m_4mcp_grpo import _parse_json_tool_call
from scripts.run_sidecar_qwen4_35b_basalt import (
    ACT_TOK_DIR,
    BASALT_BIN,
    BASALT_DIR,
    basalt_chat,
    basalt_http_json,
    build_wsl2_basalt_env,
)
from scripts.run_v23_comprehensive_bench import REPORT_V23, V23_DIR, compile_v23_token_cartridge

XL_STRESS_6_TASKS: list[tuple[str, str, str, str, str]] = [
    (
        "xl_01_dijkstra_suite",
        "pkg/graph/dijkstra_routing_suite.py",
        "dijkstra_shortest_paths",
        "Écris un module Python complet, richement documenté et structuré de 135 à 175 lignes (avec docstrings détaillées incluant des exemples entre guillemets, "
        "classe `GraphAuditReport`, validation stricte des poids négatifs levant `ValueError(\"negative edge weight\")`, reconstruction des chemins complets `reconstruct_path`, "
        "calcul d'excentricité depuis la source, et helpers privés) exposant `def dijkstra_shortest_paths(adj: dict[str, list[tuple[str, float]]], source: str) -> dict[str, float]:`.",
        "res = dijkstra_shortest_paths({'A': [('B', 2.0), ('C', 5.0)], 'B': [('C', 1.5)], 'C': []}, 'A'); assert abs(res['A'] - 0.0) < 1e-6 and abs(res['B'] - 2.0) < 1e-6 and abs(res['C'] - 3.5) < 1e-6",
    ),
    (
        "xl_02_tarjan_condensation",
        "pkg/graph/tarjan_condensation_dag.py",
        "tarjan_scc",
        "Écris un module Python complet et très détaillé de 135 à 180 lignes (avec docstrings multi-paragraphes contenant des guillemets doubles, "
        "classe `SCCAnalysis`, construction du DAG de condensation inter-composantes, tri topologique du DAG condensé, détection de puits/sources, "
        "et helpers de validation) exposant `def tarjan_scc(adj: dict[int, list[int]]) -> list[list[int]]:` (composantes triées).",
        "sccs = [sorted(c) for c in tarjan_scc({0:[1], 1:[2], 2:[0,3], 3:[4], 4:[3]})]; assert [0,1,2] in sccs and [3,4] in sccs",
    ),
    (
        "xl_03_lru_instrumented",
        "pkg/cache/lru_instrumented_engine.py",
        "run_lru_ops",
        "Écris un module Python complet de 140 à 185 lignes (sans `functools.lru_cache`, implémentant `_DLLNode`, `_DoublyLinkedList`, `CacheTelemetry` avec compteurs hit/miss/eviction, "
        "vérificateur d'invariants bidirectionnels levant `AssertionError(\"broken pointer invariant\")`, méthodes `peek`/`snapshot` et docstrings détaillées avec exemples JSON entre guillemets) "
        "exposant `def run_lru_ops(capacity: int, ops: list[tuple]) -> list[int]:` (`('put', k, v)` et `('get', k)` -> valeur ou -1).",
        "out = run_lru_ops(2, [('put',1,10), ('put',2,20), ('get',1), ('put',3,30), ('get',2), ('get',3)]); assert out == [10, -1, 30]",
    ),
    (
        "xl_04_edit_alignment",
        "pkg/text/edit_alignment_suite.py",
        "levenshtein_distance",
        "Écris un module Python complet de 135 à 180 lignes (avec docstrings riches citant des exemples comme `\"chaton\" -> \"maison\"`, "
        "matrice complète de programmation dynamique, reconstruction d'alignement optimal `align_strings` produisant des opérations `\"MATCH\"`/`\"SUB\"`/`\"INS\"`/`\"DEL\"`, "
        "version optimisée à 2 lignes mémoire, similarité normalisée et validation) exposant `def levenshtein_distance(a: str, b: str) -> int:`.",
        "assert levenshtein_distance('chaton', 'maison') == 3 and levenshtein_distance('', 'abc') == 3 and levenshtein_distance('identique', 'identique') == 0",
    ),
    (
        "xl_05_sparse_csr_csc",
        "pkg/linalg/sparse_matrix_engine.py",
        "dense_to_csr_matvec",
        "Écris un module Python complet de 135 à 180 lignes (classe `CSRMatrix` avec validation des dimensions, conversion Dense -> CSR, CSR -> Dense, "
        "transposition CSR -> CSC, norme de Frobenius, addition creuse, produit matrice-vecteur et docstrings détaillées avec messages d'erreur entre guillemets) "
        "exposant `def dense_to_csr_matvec(matrix: list[list[float]], vec: list[float]) -> list[float]:`.",
        "y = dense_to_csr_matvec([[2.0, 0.0, -1.0], [0.0, 3.0, 4.0]], [5.0, 2.0, 1.0]); assert abs(y[0] - 9.0) < 1e-6 and abs(y[1] - 10.0) < 1e-6",
    ),
    (
        "xl_06_segtree_agg",
        "pkg/ds/segment_tree_aggregator.py",
        "segtree_range_mins",
        "Écris un module Python complet de 140 à 185 lignes (classe `SegmentTreeEngine` supportant simultanément min, max et somme sur intervalle `[l..r]` inclusif 0-indexed, "
        "mise à jour ponctuelle, audit d'arbre, sérialisation texte de diagnostic avec guillemets, et docstrings complètes) "
        "exposant `def segtree_range_mins(init_vals: list[int], ops: list[tuple]) -> list[int]:` (`('set', idx, val)` et `('min', l, r)`).",
        "ans = segtree_range_mins([8, 3, 6, 2, 9], [('min', 0, 2), ('min', 1, 4), ('set', 3, 12), ('min', 1, 4)]); assert ans == [3, 2, 3]",
    ),
]


def _run_code_tier(
    tier_label: str,
    tasks: list[tuple[str, str, str, str, str]],
    max_gen_toks: int,
    max_ctx_toks: int,
    sys_md_msg: str,
    sidecar: ExternalBrainSidecar,
    act_tok: Any,
    mounted_6: list[str],
    cart_v23: Any,
    cart_v22: Any,
    clients: dict[str, MCPStdioClient],
) -> dict[str, Any]:
    n_t = len(tasks)
    v23_serial_ok, v23_e2e_ok, v22_e2e_ok, raw_json_serial_ok, raw_json_e2e_ok, brain_valid = 0, 0, 0, 0, 0, 0
    v23_ms_tot, v22_ms_tot = 0.0, 0.0
    tot_lines, tot_toks = 0, 0
    details: list[dict[str, Any]] = []

    for lcid, rel_path, entry_fn, algo_prompt, test_assert in tasks:
        raw_code_resp, _, gt_code, _ = basalt_chat(
            [
                {"role": "system", "content": sys_md_msg},
                {"role": "user", "content": algo_prompt},
            ],
            max_tokens=max_gen_toks,
        )
        clean_py = _extract_code(raw_code_resp)
        n_lines = len(clean_py.splitlines())
        tot_lines += n_lines
        tot_toks += gt_code
        algo_self_ok = _run_py_test(clean_py, test_assert)
        brain_valid += int(algo_self_ok)

        ctx_for_sidecar = (
            f"Écris le module Python `{rel_path}` exposant le symbole `{entry_fn}` avec exactement ce code :\n"
            f"```python\n{clean_py}\n```"
        )
        ep_lc = SpecHidingEpisode(ctx_for_sidecar, mounted_6, 5, "", [rel_path, entry_fn], "codefs")
        cb_lc = collate_episodes(act_tok, [ep_lc], max_ctx=max_ctx_toks, max_spec=128, max_act=64)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ro_lc = sidecar.route_and_emit_intent(cb_lc["ctx_ids"], cb_lc["ctx_mask"], cb_lc["spec_ids"], cb_lc["spec_pad"], h_ext=None)
            routed_codefs = (int(ro_lc["ptr_logits"].argmax(-1).item()) == 5)
            p_v23, m_v23 = decode_v23_hybrid_greedy(
                sidecar, act_tok, ro_lc["h_tok_ctx"], cb_lc["ctx_ids"], cb_lc["ctx_mask"], ro_lc["z_intent"],
                cart_v23, raw_ctx_texts=[ctx_for_sidecar], max_new=88,
            )
            p_v22, m_v22 = decode_v23_hybrid_greedy(
                sidecar, act_tok, ro_lc["h_tok_ctx"], cb_lc["ctx_ids"], cb_lc["ctx_mask"], ro_lc["z_intent"],
                cart_v22, raw_ctx_texts=None, max_new=760,
            )
        v23_ms_tot += m_v23["decode_ms"]
        v22_ms_tot += m_v22["decode_ms"]

        v23_ser, v23_pass = False, False
        pr23 = _parse_json_tool_call(p_v23[0])
        if routed_codefs and pr23 is not None and pr23[1].get("path") == rel_path and pr23[1].get("entry_fn") == entry_fn:
            rw23 = clients["codefs"].call_tool(pr23[0], pr23[1])
            v23_ser = (not rw23.is_error) and (pr23[1].get("code", "").strip() == clean_py.strip())
            rt23 = clients["codefs"].call_tool("run_module_test", {"path": rel_path, "assertion_code": test_assert})
            v23_pass = (not rw23.is_error) and (not rt23.is_error)
        else:
            print(f"  [DEBUG {tier_label} {lcid}] routed={routed_codefs} pr23_none={pr23 is None} head={p_v23[0][:150]}", flush=True)
        v23_serial_ok += int(v23_ser)
        v23_e2e_ok += int(v23_pass)

        v22_pass = False
        pr22 = _parse_json_tool_call(p_v22[0])
        if pr22 is not None and pr22[1].get("path") == rel_path:
            rw22 = clients["codefs_v22"].call_tool(pr22[0], pr22[1])
            rt22 = clients["codefs_v22"].call_tool("run_module_test", {"path": rel_path, "assertion_code": test_assert})
            v22_pass = (not rw22.is_error) and (not rt22.is_error)
        v22_e2e_ok += int(v22_pass)

        raw_json_resp, _, gt_rj, _ = basalt_chat(
            [
                {
                    "role": "system",
                    "content": (
                        'Réponds UNIQUEMENT par un objet JSON valide sur une seule ligne pour appeler l\'outil MCP : '
                        '{"tool": "write_python_module", "arguments": {"path": "...", "entry_fn": "...", "code": "..."}} '
                        'en échappant correctement tous les guillemets et retours à la ligne.'
                    ),
                },
                {"role": "user", "content": f"Fichier cible : `{rel_path}`, fonction `{entry_fn}`.\n{algo_prompt}"},
            ],
            max_tokens=max_gen_toks,
        )
        rj_ser, raw_j_pass = False, False
        pr_rj = _parse_json_tool_call(raw_json_resp)
        if pr_rj is not None and pr_rj[1].get("path") == rel_path:
            rwr = clients["codefs_raw"].call_tool(pr_rj[0], pr_rj[1])
            rj_ser = not rwr.is_error
            rtr = clients["codefs_raw"].call_tool("run_module_test", {"path": rel_path, "assertion_code": test_assert})
            raw_j_pass = (not rwr.is_error) and (not rtr.is_error)
        raw_json_serial_ok += int(rj_ser)
        raw_json_e2e_ok += int(raw_j_pass)

        print(
            f"  [{tier_label} {lcid}] lines={n_lines} toks={gt_code} | BrainValid={algo_self_ok} | "
            f"v2.3(ser={v23_ser}, e2e={v23_pass}, {m_v23['decode_ms']}ms) | v2.2={v22_pass} | RawJSON(ser={rj_ser}, e2e={raw_j_pass}, rj_toks={gt_rj})",
            flush=True,
        )
        details.append({
            "id": lcid,
            "path": rel_path,
            "code_lines": n_lines,
            "code_tokens_35b": gt_code,
            "brain_35b_code_valid": algo_self_ok,
            "v23_span_lossless_serialization": v23_ser,
            "v23_hybrid_span_pass": v23_pass,
            "v22_token_only_pass": v22_pass,
            "raw_35b_json_ast_valid": rj_ser,
            "raw_35b_json_toolcall_pass": raw_j_pass,
            "v23_cerebellum_ms": m_v23["decode_ms"],
            "v22_cerebellum_ms": m_v22["decode_ms"],
        })

    return {
        "num_tasks": n_t,
        "avg_code_lines": round(tot_lines / max(1, n_t), 1),
        "avg_code_tokens_35b": round(tot_toks / max(1, n_t), 1),
        "brain_35b_standalone_code_valid": f"{brain_valid}/{n_t}",
        "v23_lossless_toolcall_serialization": f"{v23_serial_ok}/{n_t}",
        "v23_lossless_serialization_pct": round(100.0 * v23_serial_ok / max(1, n_t), 2),
        "v23_hybrid_token_plus_span_pass": f"{v23_e2e_ok}/{n_t}",
        "v23_hybrid_pass_pct": round(100.0 * v23_e2e_ok / max(1, n_t), 2),
        "v22_token_pointer_only_pass": f"{v22_e2e_ok}/{n_t}",
        "v22_token_only_pass_pct": round(100.0 * v22_e2e_ok / max(1, n_t), 2),
        "raw_35b_direct_json_ast_valid": f"{raw_json_serial_ok}/{n_t}",
        "raw_35b_direct_json_ast_valid_pct": round(100.0 * raw_json_serial_ok / max(1, n_t), 2),
        "raw_35b_direct_json_toolcall_pass": f"{raw_json_e2e_ok}/{n_t}",
        "raw_35b_direct_json_pass_pct": round(100.0 * raw_json_e2e_ok / max(1, n_t), 2),
        "v23_avg_cerebellum_decode_ms": round(v23_ms_tot / max(1, n_t), 2),
        "v22_avg_cerebellum_decode_ms": round(v22_ms_tot / max(1, n_t), 2),
        "cerebellum_speedup_x": round(v22_ms_tot / max(0.1, v23_ms_tot), 2),
        "tasks": details,
    }


def main() -> None:
    act_tok = AutoTokenizer.from_pretrained(str(ACT_TOK_DIR))
    specs_6 = load_v23_6mcp_specs()
    mounted_6 = [specs_6[k] for k in MCP_ORDER_6]

    sidecar = ExternalBrainSidecar(d_ext=2560).cuda()
    sidecar.load_state_dict(torch.load(V23_DIR / "sidecar_v23_6mcp.pt", map_location="cuda", weights_only=False))
    sidecar.eval()
    sidecar.freeze_base_sidecar()

    tr_code = build_v23_codefs_episodes(n=320, seed=820, specs_6=specs_6, delexicalize_body=True, tok=act_tok)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cart_v23, cs_v23 = compile_v23_span_cartridge(sidecar, act_tok, specs_6["codefs"], tr_code, sft_steps=420)
    cs_v23["peak_compile_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    torch.save(cart_v23.state_dict(), V23_DIR / "cartridge_v23_codefs.pt")

    tr_v22 = build_v23_codefs_episodes(n=120, seed=820, specs_6=specs_6, delexicalize_body=False)
    cart_v22, cs_v22 = compile_v23_token_cartridge(
        sidecar, act_tok, "codefs_v22_token", specs_6["codefs"], [se.episode for se in tr_v22],
        sft_steps=180, max_ctx=960, max_act=640, mb=5,
    )
    print(f"Recompiled codefs v2.3={cs_v23} | v2.2={cs_v22}", flush=True)

    sidecar.cpu(); cart_v23.cpu(); cart_v22.cpu()
    __import__("gc").collect(); torch.cuda.empty_cache()

    cfg_path = (V23_DIR / "basalt_v23_config.json").resolve()
    env_basalt = build_wsl2_basalt_env()
    log_f = (V23_DIR / "basalt_suite2_rerun.log").resolve().open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(BASALT_BIN), "serve", "--config", str(cfg_path)],
        cwd=str(BASALT_DIR), env=env_basalt, stdout=log_f, stderr=subprocess.STDOUT,
    )
    tmp_root = Path(tempfile.mkdtemp(prefix="v23_s2_"))
    for d in ("codefs", "codefs_raw", "codefs_v22"):
        (tmp_root / d).mkdir(parents=True, exist_ok=True)
    clients: dict[str, MCPStdioClient] = {}

    try:
        loaded = False
        for _ in range(180):
            try:
                h = basalt_http_json("GET", "/health", timeout=3.0)
                if h.get("loaded") is True or h.get("status") == "ok":
                    if basalt_http_json("GET", "/v1/models", timeout=3.0).get("data"):
                        r_t, _, _, _ = basalt_chat([{"role": "user", "content": "Reply OK."}], max_tokens=6)
                        if r_t:
                            loaded = True; break
            except Exception:
                pass
            time.sleep(1.5)
        if not loaded:
            raise TimeoutError("Basalt load timeout")

        sidecar.cuda(); cart_v23.cuda(); cart_v22.cuda()
        clients = {
            "codefs": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.codefs_mcp", "--dir", str(tmp_root / "codefs")], timeout=20.0),
            "codefs_raw": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.codefs_mcp", "--dir", str(tmp_root / "codefs_raw")], timeout=20.0),
            "codefs_v22": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.codefs_mcp", "--dir", str(tmp_root / "codefs_v22")], timeout=20.0),
        }
        for c in clients.values():
            c.start()

        # Verify 15/15 Suite-1 holdouts still pass 100%!
        te_sp = build_v23_codefs_episodes(n=15, seed=1999, specs_6=specs_6, delexicalize_body=False)
        tb = collate_episodes(act_tok, [s.episode for s in te_sp], max_ctx=1408, max_spec=128, max_act=64)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ro_h = sidecar.route_and_emit_intent(tb["ctx_ids"], tb["ctx_mask"], tb["spec_ids"], tb["spec_pad"], h_ext=None)
            ph, _ = decode_v23_hybrid_greedy(sidecar, act_tok, ro_h["h_tok_ctx"], tb["ctx_ids"], tb["ctx_mask"], ro_h["z_intent"], cart_v23, raw_ctx_texts=[s.episode.user_text for s in te_sp], max_new=88)
        hold_ok = 0
        for ps, se in zip(ph, te_sp):
            pr = _parse_json_tool_call(ps)
            if pr is not None:
                rw = clients["codefs"].call_tool(pr[0], pr[1])
                rt = clients["codefs"].call_tool("run_module_test", {"path": se.episode.expected_entities[0], "assertion_code": f"res = {se.episode.expected_entities[1]}([1.0, 2.0, 3.0]); assert res['count'] == 3.0"})
                hold_ok += int((not rw.is_error) and (not rt.is_error))
        print(f"Suite-1 codefs holdout parity check: {hold_ok}/15", flush=True)

        std_tasks = [
            (
                lcid,
                rel_p,
                efn,
                re.sub(r"\(\d+-\d+ lignes[^)]*\)", "(45-70 lignes propres avec docstring et fonction helper, sans code superflu)", aprm),
                tass,
            )
            for (lcid, rel_p, efn, aprm, tass) in LONG_CODE_12_TASKS
        ]
        res_std = _run_code_tier(
            "STD-12",
            std_tasks,
            max_gen_toks=1600,
            max_ctx_toks=1800,
            sys_md_msg="Tu es un ingénieur Python senior. Réponds UNIQUEMENT par un bloc ```python ... ``` complet, syntaxiquement valide et concis (45-70 lignes).",
            sidecar=sidecar,
            act_tok=act_tok,
            mounted_6=mounted_6,
            cart_v23=cart_v23,
            cart_v22=cart_v22,
            clients=clients,
        )

        res_xl = _run_code_tier(
            "XL-6",
            XL_STRESS_6_TASKS,
            max_gen_toks=2600,
            max_ctx_toks=2600,
            sys_md_msg="Tu es un ingénieur Python senior. Réponds UNIQUEMENT par un bloc ```python ... ``` complet, modulaire et richement documenté (135-185 lignes).",
            sidecar=sidecar,
            act_tok=act_tok,
            mounted_6=mounted_6,
            cart_v23=cart_v23,
            cart_v22=cart_v22,
            clients=clients,
        )

        rep = json.loads(REPORT_V23.read_text(encoding="utf-8"))
        rep["compile_stats"]["codefs_v23_span"] = cs_v23
        rep["suite2_long_code_span_ablation_12"] = res_std
        rep["suite2b_xl_long_code_crossover_6"] = res_xl
        REPORT_V23.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"=== SUITE 2 COMPLETE | STD-12: ser={res_std['v23_lossless_toolcall_serialization']} e2e={res_std['v23_hybrid_token_plus_span_pass']} "
            f"(Brain={res_std['brain_35b_standalone_code_valid']}, v2.2={res_std['v22_token_pointer_only_pass']}, RawJSON={res_std['raw_35b_direct_json_toolcall_pass']}) | "
            f"XL-6: ser={res_xl['v23_lossless_toolcall_serialization']} e2e={res_xl['v23_hybrid_token_plus_span_pass']} "
            f"(Brain={res_xl['brain_35b_standalone_code_valid']}, v2.2={res_xl['v22_token_pointer_only_pass']}, RawJSON={res_xl['raw_35b_direct_json_toolcall_pass']}) ===",
            flush=True,
        )
    finally:
        for c in clients.values():
            c.close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
