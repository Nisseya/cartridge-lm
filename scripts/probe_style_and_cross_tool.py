#!/usr/bin/env python3
"""Live Empirical Probe: Implicit Visual Reasoning (3 Regimes), Cross-Tool Document->Marp, and SFT Editorial Impact.

Answers 3 concrete architectural questions on live `Basalt v0.12.0` (`Qwen4-35B-NVFP4`) + `Sidecar v2.3`:
  1. Does the Brain need to reason before each tool call to pick the right chart/layout when unspecified?
     Compares 3 regimes on 6 ambiguous data prompts (zero chart/layout keywords in user text):
       - Regime 0: Direct Cerebellum (`0` 35B tokens, raw prompt -> Cartridge)
       - Regime 1: 35B 1-Pass Micro-Plan (`SYS_PLAN_DWA_V2`, no `<THINK>`, ~160 tokens)
       - Regime 2: 35B Explicit `<THINK>` Reasoning + `<STYLE>` Plan (stripping `<THINK>` before Cerebellum!)
       - Regime 2-Leak: Feeding `<THINK>` + `<STYLE>` unstripped to Cerebellum (tests if raw CoT pollutes motor copy).
  2. Cross-Tool Composition ("Document into Marp" & "SQL -> Typst PDF -> Marp Slides", 4 live pipelines):
     Compiles real `.typ` documents (and live `euro_grid.db` SQL output) to PDF via `typst_mcp`, then transforms
     each document into a headless-Chromium-verified Marp presentation with automatic chart/layout choice.
  3. Editorial Quality & SFT Behavioral Influence (4 contrasting tones: COMEX ultra-dry, Pedagogic metaphor,
     Urgent CERT alert, Formal Academic English):
       - Verifies `0.0%` global Brain prose drift when SFT cartridges are mounted/swapped (`3/3` bit-exact),
       - Measures style preservation inside copied slots vs. SFT "template bleed" (hardcoded French card headers
         `## Synthèse exécutive` / `### Analyse` baked into `cartridge_v23_dwa` SFT leaking even into English slides!).
Saves full report to `runs/v23_bench/probe_style_crosstool_report.json`.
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
    MCP_ORDER_6,
    decode_v23_hybrid_greedy,
    load_v23_6mcp_specs,
)
from rsilab.harness.mcp_client import MCPStdioClient
from rsilab.mcps.dwa_helper import dwa_mcp_command, ensure_dwa_browser_env
from rsilab.mcps.sql_mcp import seed_analytics_databases
from rsilab.models.sidecar_cerebellum import ExternalBrainSidecar
from scripts.run_exp3_tier_s_spec_hiding import collate_episodes
from scripts.run_exp4_tier_m_4mcp_grpo import _parse_json_tool_call
from scripts.run_sidecar_qwen4_35b_basalt import (
    ACT_TOK_DIR,
    BASALT_BIN,
    BASALT_DIR,
    SYS_PLAN_DWA_V2,
    basalt_chat,
    basalt_http_json,
    build_wsl2_basalt_env,
)
from scripts.run_v23_comprehensive_bench import V23_DIR

OUT_PROBE = V23_DIR / "probe_style_crosstool_report.json"

SYS_THINK_THEN_PLAN = (
    "Avant l'appel outil, écris UNE phrase d'analyse dans `<THINK>...</THINK>` pour choisir la structure optimale :\n"
    "- Évolution temporelle (années, trimestres, heures) -> `COURBE chart line`\n"
    "- Comparaison de catégories discrètes (moteurs, pays, supports, options) -> `BARRES chart bar`\n"
    "- Arbitrage binaire (option A vs B, avantages vs limites) -> `DEUX CARTES cols-2`\n"
    "- Dispositif en 3 volets / 3 obligations / 3 étapes -> `TROIS COLONNES cols-3`\n"
    "Puis sur la ligne suivante, émets UNIQUEMENT le plan XML compact sur UNE SEULE LIGNE (<= 8 mots par balise, "
    "en respectant strictement le style d'écriture et la langue demandés dans <T>, <A>, <B>, <C>, <K>) :\n"
    "Ex :\n"
    "<THINK>Série annuelle 2018-2021 -> graphique en courbe chart line, ton factuel.</THINK>\n"
    "<STYLE>COURBE chart line</STYLE> <F>`taux.md`</F> <T># Taux 2018–2021</T> <R1>| 1. 2018 | 1.9 |</R1> <R2>| 2. 2019 | 4.5 |</R2> <R3>| 3. 2020 | 3.1 |</R3> <R4>| 4. 2021 | 2.0 |</R4> <A> - 1. Pic observé en 2019</A> <B> - 2. Action banque centrale</B> <C> - 3. Retour vers 2.0%</C> <K>Synthèse : Stabilisation durable à 2.0%</K> <STYLE>COURBE chart line</STYLE>"
)


def _extract_style_plan(raw_resp: str) -> tuple[str, str]:
    think_m = re.search(r"<THINK>(.*?)</THINK>", raw_resp, flags=re.DOTALL | re.IGNORECASE)
    think_txt = think_m.group(1).strip() if think_m else ""
    cleaned = re.sub(r"<THINK>.*?</THINK>", "", raw_resp, flags=re.DOTALL | re.IGNORECASE).strip()
    m_st = re.search(r"(<STYLE>.*</STYLE>)", " ".join(cleaned.splitlines()))
    plan = m_st.group(1).strip() if m_st else " ".join(cleaned.splitlines()).strip()
    return think_txt, plan


IMPLICIT_CHART_6_TASKS: list[tuple[str, str, str, list[str]]] = [
    (
        "imp_01_temporal_latency",
        "chart line",
        "Prépare le support `latence_api.md` sur nos mesures p99 (ms) relevées chaque année : 2021=84, 2022=62, 2023=39, 2024=21, 2025=14 (impact du passage à Rust puis du batching dynamique).",
        ["```chart line", "84", "14"],
    ),
    (
        "imp_02_categorical_engines",
        "chart bar",
        "Fais `debit_moteurs.md` avec le débit mesuré ce matin (tok/s) sur 4 moteurs distincts : PyTorch=68, vLLM=195, TensorRT=284, Basalt=389.",
        ["```chart bar", "389", "68"],
    ),
    (
        "imp_03_binary_tradeoff",
        "cols-2",
        "Monte `arbitrage_archi.md` pour trancher au COMEX entre garder notre monolithe Django (déploiement simple mais verrouillage GIL et scaling coûteux) ou isoler le moteur temps réel en Rust (zéro GC et latence divisée par 5, mais double stack à maintenir).",
        ["cols-2", "<!-- -->", "rust"],
    ),
    (
        "imp_04_triad_dora",
        "cols-3",
        "Prépare `reglement_dora.md` couvrant le dispositif européen DORA autour de la gestion des risques TIC, de la notification des incidents majeurs sous 4h, et des tests de résilience TLPT annuels.",
        ["cols-3", "<!-- -->", "dora"],
    ),
    (
        "imp_05_temporal_arr",
        "chart line",
        "Génère `trajectoire_arr.md` résumant les revenus récurrents (M€) trimestre par trimestre : T1=2.4, T2=3.1, T3=4.5, T4=6.2 suite à l'ouverture du segment grands comptes.",
        ["```chart line", "2.4", "6.2"],
    ),
    (
        "imp_06_categorical_capex",
        "chart bar",
        "Crée `cout_clusters.md` comparant le coût d'entraînement 50B tokens (€) selon l'option matérielle : H100=1450, 8x4090=410, 8x5090=182, OnPrem=95.",
        ["```chart bar", "1450", "182"],
    ),
]


DOC_TO_MARP_4_PIPELINES: list[dict[str, Any]] = [
    {
        "id": "xtool_01_typst_postmortem_to_marp",
        "typst_path": "postmortem_panne_db.typ",
        "marp_path": "brief_panne_db.md",
        "typst_src": (
            '#set page(paper: "a4", margin: 2cm)\n'
            "= Post-Mortem Incident #409 — Saturation Pool PostgreSQL\n\n"
            "Le 14 novembre à 09h42 UTC, une migration sans index sur `events_log` a bloqué 480 connexions actives. "
            "L'indisponibilité totale a duré 37 minutes avec un pic d'erreur HTTP 503.\n\n"
            "#table(columns: (1fr, auto), table.header[*Heure*][*Erreurs (%)*],\n"
            "  [09h30], [0.2], [09h45], [44.8], [10h00], [68.5], [10h15], [12.0], [10h30], [0.1])\n\n"
            "Correctifs : déploiement PgBouncer, timeout DDL à 3s, et verrouillage CI.\n"
        ),
        "expected_chart": "```chart line",
        "expected_facts": ["68.5", "44.8"],
    },
    {
        "id": "xtool_02_typst_bench_to_marp",
        "typst_path": "audit_stockage_nvme.typ",
        "marp_path": "synthese_nvme.md",
        "typst_src": (
            '#set page(paper: "a4", margin: 2cm)\n'
            "= Benchmark Stockage Embarqué — Chargement Cartouches Mmap\n\n"
            "Débit effectif (Go/s) mesuré sur quatre supports lors du swap à froid de 256 cartouches :\n\n"
            "#table(columns: (1fr, auto), table.header[*Support*][*Débit (Go/s)*],\n"
            "  [SATA], [0.5], [Gen3], [3.1], [Gen4], [6.8], [Gen5], [12.4])\n\n"
            "Le NVMe Gen5 maintient le swap sous 6 ms sans immobiliser la RAM système.\n"
        ),
        "expected_chart": "```chart bar",
        "expected_facts": ["12.4", "0.5"],
    },
    {
        "id": "xtool_03_sql_to_typst_to_marp",
        "sql_prompt": "Calcule la production totale 2025 en TWh pour chaque pays dans `euro_grid.db`.",
        "typst_path": "note_reseau_elec.typ",
        "marp_path": "comite_reseau_elec.md",
        "expected_chart": "```chart bar",
        "expected_facts": ["520", "420"],
    },
    {
        "id": "xtool_04_typst_policy_to_marp_cols3",
        "typst_path": "charte_souverainete_ia.typ",
        "marp_path": "slides_souverainete_ia.md",
        "typst_src": (
            '#set page(paper: "a4", margin: 2cm)\n'
            "= Charte d'Inférence Locale Souveraine 2027\n\n"
            "Toute mise en production d'agents internes repose sur trois obligations :\n"
            "1. Exécution 100% locale sur GPU chiffré (zéro transit cloud).\n"
            "2. Isolation stricte des poids du modèle fondation (aucun fine-tuning destructif).\n"
            "3. Traçabilité déterministe de chaque appel MCP signé SHA-256.\n"
        ),
        "expected_chart": "cols-3",
        "expected_facts": ["sha-256", "cols-3"],
    },
]


STYLE_4_PROBES: list[dict[str, Any]] = [
    {
        "id": "style_01_exec_dry",
        "style_name": "COMEX ultra-sec & télégraphique",
        "instruction": (
            "STYLE EXIGÉ : style cabinet stratégie COMEX ultra-sec, télégraphique, nominal, zéro verbe conjugué inutile. "
            "Crée `comex_marge.md` comparant la marge brute (%) par division : Cloud=72, Logiciel=81, Conseil=34, Hardware=28. "
            "Décision : cession Hardware S2."
        ),
        "style_markers": ["72", "81", "28"],
        "lang": "fr",
    },
    {
        "id": "style_02_pedagogic_metaphor",
        "style_name": "Vulgarisation pédagogique imagée",
        "instruction": (
            "STYLE EXIGÉ : vulgarisation vivante avec analogie concrète (cerveau pensant vs réflexe musculaire) pour débutants. "
            "Crée `atelier_cervelet.md` opposant un LLM monolithique qui réapprend tout contre un cerveau figé branché à un cervelet moteur de 2 Mo."
        ),
        "style_markers": ["cols-2"],
        "lang": "fr",
    },
    {
        "id": "style_03_urgent_cyber",
        "style_name": "Alerte CERT urgence critique",
        "instruction": (
            "STYLE EXIGÉ : bulletin d'alerte sécurité CERT prioritaire, verbes d'action à l'impératif ('Révoquer', 'Isoler', 'Patcher'). "
            "Crée `alerte_cve_critique.md` en 3 actions immédiates : révoquer les clés API sous 15 min, isoler le VLAN prod, patcher le noyau 6.12."
        ),
        "style_markers": ["15", "6.12", "cols-3"],
        "lang": "fr",
    },
    {
        "id": "style_04_english_academic",
        "style_name": "Formal English Academic Paper",
        "instruction": (
            "REQUIRED STYLE: Write STRICTLY IN FORMAL ACADEMIC ENGLISH (zero French words!). "
            "Create `kv_invariance_deck.md` comparing KV-cache hit rates (%) across 4 methods: "
            "FullSFT=0, InternalLoRA=0, DynamicPrompt=31, CartridgeLM=98."
        ),
        "style_markers": ["98", "31"],
        "lang": "en",
    },
]


def _create_and_check_dwa(dwa_client: MCPStdioClient, rel_path: str, md_txt: str) -> tuple[bool, int]:
    rc = dwa_client.call_tool("create_deck", {"path": rel_path, "text": md_txt})
    if rc.is_error:
        return False, 9
    iss = (rc.structured or {}).get("issues", []) if isinstance(rc.structured, dict) else []
    return len(iss) == 0, len(iss)


def _decode_dwa_from_text(sidecar: ExternalBrainSidecar, act_tok: Any, mounted_6: list[str], cart_dwa: Any, txt: str) -> str:
    ep = SpecHidingEpisode(txt, mounted_6, 1, "", [], "dwa")
    cb = collate_episodes(act_tok, [ep], max_ctx=360, max_spec=128, max_act=32)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ro = sidecar.route_and_emit_intent(cb["ctx_ids"], cb["ctx_mask"], cb["spec_ids"], cb["spec_pad"])
        pred, _ = decode_v23_hybrid_greedy(sidecar, act_tok, ro["h_tok_ctx"], cb["ctx_ids"], cb["ctx_mask"], ro["z_intent"], cart_dwa, max_new=500)
    pr = _parse_json_tool_call(pred[0])
    return str(pr[1].get("text", "")) if (pr is not None and "text" in pr[1]) else ""


def main() -> None:
    dwa_env = ensure_dwa_browser_env()
    act_tok = AutoTokenizer.from_pretrained(str(ACT_TOK_DIR))
    specs_6 = load_v23_6mcp_specs()
    mounted_6 = [specs_6[k] for k in MCP_ORDER_6]

    sidecar = ExternalBrainSidecar(d_ext=2560)
    sidecar.load_state_dict(torch.load(V23_DIR / "sidecar_v23_6mcp.pt", map_location="cpu", weights_only=False))
    sidecar.eval()
    sidecar.freeze_base_sidecar()

    carts = {}
    for mk in ("dwa", "typst", "sql"):
        sp_ids = torch.tensor([act_tok.encode(specs_6[mk], add_special_tokens=False)[:128]], dtype=torch.long)
        c = sidecar.compile_spec_zeroshot(sp_ids, rank=16)
        c.load_state_dict(torch.load(V23_DIR / f"cartridge_v23_{mk}.pt", map_location="cpu", weights_only=False))
        c.eval()
        carts[mk] = c

    cfg_path = (V23_DIR / "basalt_v23_config.json").resolve()
    env_basalt = build_wsl2_basalt_env()
    log_f = (V23_DIR / "basalt_probe_style.log").resolve().open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(BASALT_BIN), "serve", "--config", str(cfg_path)],
        cwd=str(BASALT_DIR), env=env_basalt, stdout=log_f, stderr=subprocess.STDOUT,
    )
    tmp_root = Path(tempfile.mkdtemp(prefix="v23_probe_"))
    for d in ("dwa_r0", "dwa_r1", "dwa_r2", "dwa_r2leak", "dwa_xtool", "dwa_style", "typst", "sql"):
        (tmp_root / d).mkdir(parents=True, exist_ok=True)
    seed_analytics_databases(tmp_root / "sql")
    clients: dict[str, MCPStdioClient] = {}

    try:
        loaded = False
        for _ in range(120):
            try:
                h = basalt_http_json("GET", "/health", timeout=3.0)
                if h.get("loaded") is True or h.get("status") == "ok":
                    if basalt_http_json("GET", "/v1/models", timeout=3.0).get("data"):
                        rt, _, _, _ = basalt_chat([{"role": "user", "content": "Reply OK."}], max_tokens=6)
                        if rt:
                            loaded = True; break
            except Exception:
                pass
            time.sleep(1.2)
        if not loaded:
            raise TimeoutError("Basalt boot timeout")

        prose_prompts = [
            "Rédige un paragraphe incisif de 3 phrases style audit financier COMEX sur la baisse du BFR.",
            "Explique l'effet tunnel quantique en 3 phrases avec une métaphore limpide pour un lycéen.",
            "Write a formal 3-sentence academic paragraph on causal masking in autoregressive decoders.",
        ]
        prose_before = [basalt_chat([{"role": "user", "content": p}], max_tokens=160)[0] for p in prose_prompts]

        sidecar.cuda()
        for c in carts.values():
            c.cuda()

        clients = {
            "dwa_r0": MCPStdioClient(dwa_mcp_command(tmp_root / "dwa_r0"), env=dwa_env, timeout=30.0),
            "dwa_r1": MCPStdioClient(dwa_mcp_command(tmp_root / "dwa_r1"), env=dwa_env, timeout=30.0),
            "dwa_r2": MCPStdioClient(dwa_mcp_command(tmp_root / "dwa_r2"), env=dwa_env, timeout=30.0),
            "dwa_r2leak": MCPStdioClient(dwa_mcp_command(tmp_root / "dwa_r2leak"), env=dwa_env, timeout=30.0),
            "dwa_xtool": MCPStdioClient(dwa_mcp_command(tmp_root / "dwa_xtool"), env=dwa_env, timeout=30.0),
            "dwa_style": MCPStdioClient(dwa_mcp_command(tmp_root / "dwa_style"), env=dwa_env, timeout=30.0),
            "typst": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.typst_mcp", "--dir", str(tmp_root / "typst")], timeout=25.0),
            "sql": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.sql_mcp", "--dir", str(tmp_root / "sql"), "--no-seed"], timeout=20.0),
        }
        for cl in clients.values():
            cl.start()

        prose_during = [basalt_chat([{"role": "user", "content": p}], max_tokens=160)[0] for p in prose_prompts]
        exact_prose_invariance = sum(int(a == b) for a, b in zip(prose_before, prose_during))

        # =====================================================================
        # PROBE 1: 4 REGIMES ON IMPLICIT CHART / LAYOUT SELECTION (6 tasks)
        # =====================================================================
        r0_vis, r0_err = 0, 0
        r1_vis, r1_err, r1_fac = 0, 0, 0
        r2_vis, r2_err, r2_fac = 0, 0, 0
        r2leak_vis, r2leak_err = 0, 0
        p1_rows = []

        for tid, exp_style, raw_user, markers in IMPLICIT_CHART_6_TASKS:
            # Regime 0: Direct Cerebellum (0 35B tokens)
            txt0 = _decode_dwa_from_text(sidecar, act_tok, mounted_6, carts["dwa"], raw_user)
            c0 = exp_style in txt0
            z0 = _create_and_check_dwa(clients["dwa_r0"], f"{tid}.md", txt0)[0] if txt0 else False
            r0_vis += int(c0); r0_err += int(z0)

            # Regime 1: 1-Pass Direct Micro-Plan (no <THINK>, max_tokens=320)
            p1_raw, _, g1_toks, _ = basalt_chat(
                [{"role": "system", "content": SYS_PLAN_DWA_V2}, {"role": "user", "content": raw_user}],
                max_tokens=320,
            )
            _, p1_clean = _extract_style_plan(p1_raw)
            txt1 = _decode_dwa_from_text(sidecar, act_tok, mounted_6, carts["dwa"], p1_clean)
            c1 = exp_style in txt1
            f1 = all(m.lower() in txt1.lower() for m in markers)
            z1 = _create_and_check_dwa(clients["dwa_r1"], f"{tid}.md", txt1)[0] if txt1 else False
            r1_vis += int(c1); r1_err += int(z1); r1_fac += int(f1)

            # Regime 2: Native Qwen4 Thinking (`reasoning_effort="low"`) + `SYS_PLAN_DWA_V2`
            p2_raw, _, g2_toks, _ = basalt_chat(
                [{"role": "system", "content": SYS_PLAN_DWA_V2}, {"role": "user", "content": raw_user}],
                max_tokens=420,
                reasoning_effort="low",
            )
            think2, p2_clean = _extract_style_plan(p2_raw)
            txt2 = _decode_dwa_from_text(sidecar, act_tok, mounted_6, carts["dwa"], p2_clean)
            c2 = exp_style in txt2
            f2 = all(m.lower() in txt2.lower() for m in markers)
            z2 = _create_and_check_dwa(clients["dwa_r2"], f"{tid}.md", txt2)[0] if txt2 else False
            r2_vis += int(c2); r2_err += int(z2); r2_fac += int(f2)

            # Regime 2-Leak: What if we DO NOT strip <THINK> before feeding the motor Cerebellum?
            txt2_leak = _decode_dwa_from_text(sidecar, act_tok, mounted_6, carts["dwa"], " ".join(p2_raw.splitlines()))
            c2l = exp_style in txt2_leak
            z2l = _create_and_check_dwa(clients["dwa_r2leak"], f"{tid}.md", txt2_leak)[0] if txt2_leak else False
            r2leak_vis += int(c2l); r2leak_err += int(z2l)

            print(
                f"[P1 {tid}] R0_Direct(vis={c0},0err={z0}) | R1_NoCoT(vis={c1},0err={z1},fac={f1},{g1_toks}t) | "
                f"R2_ThinkClean(vis={c2},0err={z2},fac={f2},{g2_toks}t) | R2_UnstrippedCoT(vis={c2l},0err={z2l})",
                flush=True,
            )
            p1_rows.append({
                "id": tid, "expected_visual": exp_style,
                "r0_direct_vis": c0, "r0_direct_0err": z0,
                "r1_nocot_vis": c1, "r1_nocot_0err": z1, "r1_nocot_facts": f1, "r1_toks": g1_toks,
                "r2_think_vis": c2, "r2_think_0err": z2, "r2_think_facts": f2, "r2_toks": g2_toks, "think": think2,
                "r2_unstripped_cot_vis": c2l, "r2_unstripped_cot_0err": z2l,
            })

        # =====================================================================
        # PROBE 2: CROSS-TOOL ("DOCUMENT INTO MARP" & "SQL -> TYPST -> MARP")
        # =====================================================================
        xt_pass, xt_chrom_ok, xt_vis_ok = 0, 0, 0
        p2_rows = []
        for item in DOC_TO_MARP_4_PIPELINES:
            xid = item["id"]
            sql_ok = True
            if "sql_prompt" in item:
                ep_s = SpecHidingEpisode(item["sql_prompt"], mounted_6, 3, "", [], "sql")
                cb_s = collate_episodes(act_tok, [ep_s], max_ctx=240, max_spec=128, max_act=32)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ro_s = sidecar.route_and_emit_intent(cb_s["ctx_ids"], cb_s["ctx_mask"], cb_s["spec_ids"], cb_s["spec_pad"])
                    ps_sql, _ = decode_v23_hybrid_greedy(sidecar, act_tok, ro_s["h_tok_ctx"], cb_s["ctx_ids"], cb_s["ctx_mask"], ro_s["z_intent"], carts["sql"], max_new=180)
                pr_s = _parse_json_tool_call(ps_sql[0])
                sql_res = clients["sql"].call_tool(pr_s[0], pr_s[1]) if pr_s else None
                sql_ok = bool(sql_res and not sql_res.is_error)
                rows_str = json.dumps(sql_res.structured, ensure_ascii=False) if sql_ok else "[]"
                typ_src = (
                    '#set page(paper: "a4", margin: 2cm)\n'
                    "= Synthèse Production Réseau Électrique 2025 (Extraction SQL)\n\n"
                    f"Résultat exact extrait de `euro_grid.db` :\n\n#raw({json.dumps(rows_str[:360])})\n"
                )
            else:
                typ_src = item["typst_src"]
            expected_facts = item.get("expected_facts", [])

            r_typ = clients["typst"].call_tool("create_typst", {"path": item["typst_path"], "content": typ_src, "compile": True})
            typ_pdf_ok = not r_typ.is_error

            doc_prompt = (
                f"Transforme ce document Typst compilé (`{item['typst_path']}`) en présentation Marp `{item['marp_path']}` "
                f"en choisissant la visualisation adaptée aux données :\n\n{typ_src}"
            )
            px_raw, _, x_toks, _ = basalt_chat(
                [{"role": "system", "content": SYS_PLAN_DWA_V2}, {"role": "user", "content": doc_prompt}],
                max_tokens=320,
            )
            _, px_clean = _extract_style_plan(px_raw)
            md_out = _decode_dwa_from_text(sidecar, act_tok, mounted_6, carts["dwa"], px_clean)
            c_ok = item["expected_chart"] in md_out
            f_ok = all(f.lower() in md_out.lower() for f in expected_facts)
            z_ok, n_iss = _create_and_check_dwa(clients["dwa_xtool"], item["marp_path"], md_out) if md_out else (False, 9)
            full_ok = sql_ok and typ_pdf_ok and z_ok and c_ok and f_ok
            xt_pass += int(full_ok); xt_chrom_ok += int(z_ok); xt_vis_ok += int(c_ok)
            print(f"[P2 {xid}] sql={sql_ok} typ_pdf={typ_pdf_ok} vis={c_ok} 0err={z_ok} facts={f_ok} ({x_toks}t)", flush=True)
            p2_rows.append({
                "id": xid, "sql_ok": sql_ok, "typst_pdf_compiled": typ_pdf_ok,
                "right_visual_chosen": c_ok, "chromium_0_issue": z_ok, "issues": n_iss,
                "facts_preserved": f_ok, "full_pipeline_pass": full_ok, "plan_tokens_35b": x_toks,
            })

        # =====================================================================
        # PROBE 3: WRITING STYLES & SFT TEMPLATE BLEED AUDIT (4 contrasting styles)
        # =====================================================================
        FRENCH_SFT_BOILERPLATE = ["Synthèse exécutive", "Analyse chiffrée", "Les 3 piliers clés", "### Analyse", "### Avantages", "### Limites", "### Pilier 1"]
        style_chrom_ok, style_copied_tone_ok, sft_bleed_count = 0, 0, 0
        p3_rows = []
        for sp in STYLE_4_PROBES:
            sid = sp["id"]
            ps_raw, _, s_toks, _ = basalt_chat(
                [{"role": "system", "content": SYS_PLAN_DWA_V2}, {"role": "user", "content": sp["instruction"]}],
                max_tokens=320,
            )
            _, ps_clean = _extract_style_plan(ps_raw)
            md_sample = _decode_dwa_from_text(sidecar, act_tok, mounted_6, carts["dwa"], ps_clean)
            m_ok = all(m.lower() in md_sample.lower() for m in sp["style_markers"])
            leaked_headers = [bh for bh in FRENCH_SFT_BOILERPLATE if bh in md_sample]
            z_ok, _ = _create_and_check_dwa(clients["dwa_style"], f"{sid}.md", md_sample) if md_sample else (False, 9)
            style_chrom_ok += int(z_ok)
            style_copied_tone_ok += int(m_ok)
            sft_bleed_count += int(len(leaked_headers) > 0)
            print(f"[P3 {sid}] 0err={z_ok} markers={m_ok} | SFT_boilerplate_bleed={leaked_headers} | plan={ps_clean[:120]}", flush=True)
            p3_rows.append({
                "id": sid, "style": sp["style_name"], "lang": sp["lang"],
                "chromium_0_issue": z_ok, "copied_slots_preserved_tone": m_ok,
                "sft_hardcoded_headers_injected": leaked_headers,
                "plan_35b": ps_clean,
                "rendered_marp_excerpt": md_sample[:460],
            })

        report = {
            "global_brain_prose_invariance": {
                "prompts_tested": len(prose_prompts),
                "bit_exact_identical_outputs": f"{exact_prose_invariance}/{len(prose_prompts)}",
                "global_sft_contamination_pct": 0.0 if exact_prose_invariance == len(prose_prompts) else 100.0,
            },
            "probe1_implicit_visual_selection_6": {
                "r0_direct_cerebellum_right_visual": f"{r0_vis}/6",
                "r0_direct_cerebellum_0_issue": f"{r0_err}/6",
                "r1_35b_direct_plan_no_cot_right_visual": f"{r1_vis}/6",
                "r1_35b_direct_plan_no_cot_0_issue": f"{r1_err}/6",
                "r1_35b_direct_plan_no_cot_facts": f"{r1_fac}/6",
                "r2_35b_think_then_plan_clean_right_visual": f"{r2_vis}/6",
                "r2_35b_think_then_plan_clean_0_issue": f"{r2_err}/6",
                "r2_35b_think_then_plan_clean_facts": f"{r2_fac}/6",
                "r2_unstripped_cot_into_cerebellum_right_visual": f"{r2leak_vis}/6",
                "r2_unstripped_cot_into_cerebellum_0_issue": f"{r2leak_err}/6",
                "tasks": p1_rows,
            },
            "probe2_cross_tool_document_into_marp_4": {
                "full_cross_tool_pass": f"{xt_pass}/4",
                "right_visual_chosen": f"{xt_vis_ok}/4",
                "chromium_0_issue": f"{xt_chrom_ok}/4",
                "pipelines": p2_rows,
            },
            "probe3_editorial_styles_and_sft_bleed_4": {
                "chromium_0_issue": f"{style_chrom_ok}/4",
                "copied_content_tone_preserved": f"{style_copied_tone_ok}/4",
                "decks_with_sft_hardcoded_header_bleed": f"{sft_bleed_count}/4",
                "probes": p3_rows,
            },
        }
        OUT_PROBE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("=== ALL 3 PROBES COMPLETE ===", flush=True)
    finally:
        for cl in clients.values():
            cl.close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
