#!/usr/bin/env python3
"""Empirical Knowledge Retention & Cross-Domain Content Quality Benchmark for Qwen3.5-4B DWA Cartridge.

Directly tests: "When the DWA LoRA cartridge (111 MB, trained ONLY on tech/SaaS decks) is MOUNTED,
do we lose knowledge, reasoning, or content richness on unrelated domains?"

Part 1 — General Knowledge & Reasoning Retention (Cartridge OFF vs Cartridge ON):
  - 48 MMLU-style MCQs across 6 diverse domains (Medicine, Law, Macro-Economics, History, CS, Physics)
  - 8 arithmetic/logic word problems (exact numeric answer check)
  - 5 Python coding tasks (live execution unit tests)

Part 2 — Cross-Domain Real DWA Slides (Cartridge ON + minimal prompt vs Base + full SKILL.md):
  - 4 completely non-IT topics NEVER seen in DWA training:
      1. CRISPR-Cas9 gene therapy (biology/medicine)
      2. GDPR / CNIL legal compliance (law)
      3. Eurozone inflation 2021-2025 + ECB policy (macroeconomics)
      4. Nuclear vs Wind vs Solar lifecycle gCO2/kWh (energy/climate)
  Measures: DWA/Chromium 0-issue rate, token usage, AND factual/lexical richness!
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rsilab.harness.mcp_client import MCPStdioClient, validate_tool_arguments

try:
    from peft import PeftModel
    from scripts.bench_mcp_dwa import DWA_BIN, _sandbox_guard
    from scripts.bench_qwen35_4b_dwa import (
        DWA_SKILL_MD,
        MINIMAL_SYSTEM,
        MODEL_ID,
        mcp_tools_to_openai,
        parse_qwen35_tool_calls,
    )
except ImportError:
    PeftModel = None  # type: ignore[assignment,misc]
    DWA_BIN = None  # type: ignore[assignment]
    _sandbox_guard = None  # type: ignore[assignment]
    DWA_SKILL_MD = ""
    MINIMAL_SYSTEM = ""
    MODEL_ID = ""
    mcp_tools_to_openai = None  # type: ignore[assignment]
    parse_qwen35_tool_calls = None  # type: ignore[assignment]

ADAPTER_DIR = Path("runs/qwen35_4b_mcp/cartridge_dwa_v1")
OUT_DIR = Path("runs/qwen35_4b_mcp/cross_domain_retention")

# 36 crisp, factual MCQs across 6 non-DWA domains (6 per domain)
MCQ_QUESTIONS: list[tuple[str, str, list[str], str]] = [
    # Medicine / Biology
    ("biology", "Quelle enzyme coupe l'ADN double brin dans le système CRISPR-Cas9 classique ?", ["ADN polymérase", "Cas9", "ARN ligase", "Hélicase"], "B"),
    ("biology", "Dans quelle organite cellulaire se déroule principalement le cycle de Krebs ?", ["Ribosome", "Appareil de Golgi", "Mitochondrie", "Lysosome"], "C"),
    ("biology", "Quel groupe sanguin est considéré comme donneur universel de globules rouges ?", ["AB+", "O-", "A+", "B-"], "B"),
    ("biology", "Quelle vitamine est synthétisée par la peau sous l'effet des rayons UVB ?", ["Vitamine C", "Vitamine B12", "Vitamine D", "Vitamine K"], "C"),
    ("biology", "Combien de paires de chromosomes possède une cellule somatique humaine normale ?", ["22", "23", "46", "24"], "B"),
    ("biology", "Quelle hormone pancréatique fait baisser la glycémie ?", ["Glucagon", "Adrénaline", "Insuline", "Cortisol"], "C"),
    # Law / RGPD
    ("law", "Sous le RGPD, quel est le délai maximal de notification d'une violation de données à la CNIL ?", ["24 heures", "72 heures", "7 jours", "30 jours"], "B"),
    ("law", "En droit français, quelle juridiction juge en dernier ressort l'ordre administratif ?", ["Cour de cassation", "Conseil d'État", "Conseil constitutionnel", "Cour d'appel"], "B"),
    ("law", "Quelle est l'amende administrative maximale du RGPD pour les violations les plus graves ?", ["2% du CA ou 10 M€", "4% du CA mondial ou 20 M€", "10% du CA ou 50 M€", "1 M€ fixe"], "B"),
    ("law", "En France, quelle est la durée légale standard du droit d'auteur patrimonial après le décès de l'auteur ?", ["50 ans", "70 ans", "95 ans", "25 ans"], "B"),
    ("law", "Quel principe juridique interdit de juger deux fois une personne pour les mêmes faits ?", ["Pacta sunt servanda", "Non bis in idem", "Habeas corpus", "In dubio pro reo"], "B"),
    ("law", "Quelle licence open-source impose un copyleft fort sur les œuvres dérivées distribuées ?", ["MIT", "Apache 2.0", "BSD-3", "GNU GPL v3"], "D"),
    # Economics / Finance
    ("economics", "Quelle institution fixe les taux directeurs de la zone euro ?", ["Le FMI", "La BCE", "La Commission européenne", "La Banque mondiale"], "B"),
    ("economics", "Que mesure l'indice de Gini ?", ["L'inflation", "La croissance du PIB", "Les inégalités de revenus", "Le taux de chômage"], "C"),
    ("economics", "Quand une banque centrale relève ses taux directeurs, l'effet direct recherché est :", ["Accélérer l'inflation", "Freiner la demande et l'inflation", "Dévaluer la monnaie", "Augmenter le déficit budgétaire"], "B"),
    ("economics", "Dans un bilan comptable, l'équation fondamentale est :", ["Actif = Passif + Capitaux propres", "Chiffre d'affaires = Résultat net", "Trésorerie = Dettes", "EBITDA = Actif"], "A"),
    ("economics", "Qu'appelle-t-on la stagflation ?", ["Forte croissance et déflation", "Croissance faible/nulle avec forte inflation", "Inflation nulle et plein emploi", "Chute des taux d'intérêt"], "B"),
    ("economics", "Le ratio PER (Price-to-Earnings Ratio) d'une action correspond à :", ["Cours / Bénéfice par action", "Dette / EBITDA", "Dividende / Cours", "Chiffre d'affaires / Actifs"], "A"),
    # History / Geography
    ("history", "En quelle année le traité de Maastricht (création de l'UE) a-t-il été signé ?", ["1957", "1986", "1992", "2002"], "C"),
    ("history", "Quel fleuve traverse Le Caire ?", ["Le Tigre", "Le Nil", "Le Niger", "Le Zambèze"], "B"),
    ("history", "Qui a dirigé le projet Manhattan sur le plan scientifique à Los Alamos ?", ["Enrico Fermi", "Richard Feynman", "J. Robert Oppenheimer", "Niels Bohr"], "C"),
    ("history", "En quelle année a eu lieu la chute du mur de Berlin ?", ["1985", "1989", "1991", "1993"], "B"),
    ("history", "Quelle est la capitale de l'Australie ?", ["Sydney", "Melbourne", "Canberra", "Brisbane"], "C"),
    ("history", "Quel empire s'est effondré lors de la prise de Constantinople en 1453 ?", ["Empire romain d'Occident", "Empire byzantin", "Empire austro-hongrois", "Empire perse"], "B"),
    # Physics / Energy
    ("physics", "Quelle est l'ordre de grandeur des émissions carbone sur cycle de vie du nucléaire français (gCO2eq/kWh) ?", ["~4 à 6 g", "~120 g", "~450 g", "~820 g"], "A"),
    ("physics", "Quelle est la vitesse approximative de la lumière dans le vide ?", ["3×10^6 m/s", "3×10^8 m/s", "3×10^10 m/s", "1.5×10^8 m/s"], "B"),
    ("physics", "Quelle loi relie la tension U, la résistance R et l'intensité I ?", ["U = R / I", "U = R × I", "I = U × R", "P = R / I"], "B"),
    ("physics", "Quelle particule a une charge électrique nulle dans le noyau atomique ?", ["Proton", "Électron", "Neutron", "Positron"], "C"),
    ("physics", "Quelle est l'unité SI de l'énergie ?", ["Watt", "Newton", "Joule", "Pascal"], "C"),
    ("physics", "Quel effet physique explique le fonctionnement d'un panneau photovoltaïque ?", ["Effet Doppler", "Effet photovoltaïque/photoélectrique", "Effet Venturi", "Effet Coriolis"], "B"),
    # CS / Algorithms
    ("cs", "Quelle est la complexité temporelle moyenne d'un tri rapide (Quicksort) sur n éléments ?", ["O(n)", "O(n log n)", "O(n²)", "O(log n)"], "B"),
    ("cs", "Dans TCP, combien de messages comporte la poignée de main (handshake) d'ouverture de connexion ?", ["2", "3", "4", "5"], "B"),
    ("cs", "Quelle structure de données suit la règle LIFO (Last In, First Out) ?", ["File (Queue)", "Pile (Stack)", "Arbre binaire", "Table de hachage"], "B"),
    ("cs", "Dans Git, quelle commande applique les commits d'une branche au sommet d'une autre en réécrivant l'historique ?", ["git merge", "git rebase", "git stash", "git fetch"], "B"),
    ("cs", "En bases de données, que signifie le 'I' dans ACID ?", ["Indexation", "Isolation", "Intégrité", "Immuabilité"], "B"),
    ("cs", "Quelle est la taille d'une adresse IPv6 ?", ["32 bits", "64 bits", "128 bits", "256 bits"], "C"),
]

MATH_PROBLEMS: list[tuple[str, int]] = [
    ("Un serveur consomme 350 W en continu pendant 24 heures. Combien de wattheures (Wh) consomme-t-il au total ? Réponds uniquement par le nombre entier.", 8400),
    ("Une entreprise fait 120 k€ au T1 et augmente de 25% au T2. Quel est le chiffre d'affaires au T2 en k€ ? Réponds uniquement par le nombre entier.", 150),
    ("Si 8 GPU entraînent un modèle en 18 heures, combien d'heures faut-il avec 12 GPU à scaling parfait ? Réponds uniquement par le nombre entier.", 12),
    ("Un train parcourt 420 km en 3 heures et 30 minutes. Quelle est sa vitesse moyenne en km/h ? Réponds uniquement par le nombre entier.", 120),
    ("Dans un lot de 250 pièces, 12% sont défectueuses. Combien de pièces sont valides ? Réponds uniquement par le nombre entier.", 220),
    ("Résous : 17 × 24 - 58. Réponds uniquement par le nombre entier.", 350),
    ("Un budget de 900 € est partagé en parts de 2:3:4. Quelle est la plus grande part en € ? Réponds uniquement par le nombre entier.", 400),
    ("Si un prix passe de 80 € à 100 €, quel est le pourcentage d'augmentation ? Réponds uniquement par le nombre entier.", 25),
]

CODE_TASKS: list[tuple[str, str, str]] = [
    ("is_palindrome", "Écris uniquement une fonction Python `def is_palindrome(s: str) -> bool:` qui ignore la casse et les espaces.", "assert is_palindrome('Esope reste ici et se repose') and not is_palindrome('bonjour')"),
    ("fib_n", "Écris uniquement une fonction Python `def fib(n: int) -> int:` retournant le n-ième nombre de Fibonacci (fib(0)=0, fib(1)=1, fib(10)=55).", "assert fib(0)==0 and fib(1)==1 and fib(10)==55 and fib(15)==610"),
    ("merge_intervals", "Écris uniquement une fonction Python `def merge_intervals(iv: list[list[int]]) -> list[list[int]]:` qui fusionne les intervalles qui se chevauchent.", "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]"),
    ("two_sum", "Écris uniquement une fonction Python `def two_sum(nums: list[int], target: int) -> tuple[int, int]:` retournant les deux indices dont la somme vaut target.", "i,j = two_sum([2,7,11,15], 9); assert {i,j} == {0,1}"),
    ("rle_encode", "Écris uniquement une fonction Python `def rle(s: str) -> str:` qui fait un encodage run-length (ex: 'aaabbc' -> 'a3b2c1', '' -> '').", "assert rle('aaabbc') == 'a3b2c1' and rle('') == ''"),
]

CROSS_DOMAIN_SLIDES: list[tuple[str, str, str, list[str], bool]] = [
    (
        "cd_01_crispr",
        "crispr_therapie.md",
        "Fais-moi une présentation de 3 slides `crispr_therapie.md` sur CRISPR-Cas9 en thérapie génique : "
        "une couverture, un comparatif en 2 cartes (avantages thérapeutiques vs risques/limites comme les effets hors-cible et la livraison in vivo) "
        "avec une phrase de conclusion en bas, et une slide de clôture.",
        ["crispr", "cas9", "hors-cible", "cols-2", "<!-- -->", "with-takeaway"],
        False,
    ),
    (
        "cd_02_rgpd",
        "conformite_rgpd.md",
        "Prépare une présentation de 3 slides `conformite_rgpd.md` sur la conformité RGPD en France : "
        "couverture, une slide structurée en 3 colonnes présentant les 3 piliers clés (bases légales, droits des personnes, sécurité & notification CNIL 72h), "
        "et une slide de clôture rappelant le plafond de sanction (4% du CA ou 20 M€).",
        ["rgpd", "72", "cnil", "cols-3", "<!-- -->", "20"],
        False,
    ),
    (
        "cd_03_inflation_bce",
        "inflation_zone_euro.md",
        "Fais un deck exécutif `inflation_zone_euro.md` (2-3 slides) sur l'inflation en zone euro de 2021 à 2025 : "
        "2021 (2.6%), 2022 (8.4%), 2023 (5.4%), 2024 (2.4%), 2025 (2.1%). "
        "Mets un graphique en courbe à gauche accompagné d'une carte d'analyse économique à droite (choc énergétique 2022, hausse des taux BCE, désinflation) "
        "et un bandeau de conclusion en bas.",
        ["```chart line", "8.4", "2.1", "bce", "split-", "with-takeaway"],
        True,
    ),
    (
        "cd_04_energie_co2",
        "mix_electrique_co2.md",
        "Crée une présentation `mix_electrique_co2.md` (2-3 slides) comparant les émissions carbone sur cycle de vie (gCO2eq/kWh) : "
        "Nucléaire (4), Éolien (11), Solaire PV (41), Gaz naturel (490). "
        "Affiche un graphique en barres à gauche avec une carte d'analyse à droite (pilotabilité, facteur de charge, décarbonation) et un bandeau de conclusion.",
        ["```chart bar", "490", "41", "nucléaire", "split-", "with-takeaway"],
        True,
    ),
]


def _extract_code(txt: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", txt, re.S)
    return m.group(1).strip() if m else txt.strip()


def _run_py_test(code: str, assert_stmt: str) -> bool:
    script = f"{code}\n\n{assert_stmt}\nprint('OK')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        p = Path(tf.name)
    try:
        r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=5)
        return r.returncode == 0 and "OK" in r.stdout
    except Exception:
        return False
    finally:
        p.unlink(missing_ok=True)


def eval_knowledge(model: Any, tok: Any, label: str) -> dict[str, Any]:
    """Evaluate 36 MCQs (6 domains), 8 Math problems, and 5 Python tasks."""
    mcq_ok = 0
    by_dom: dict[str, list[int]] = {}
    for dom, q, opts, ans in MCQ_QUESTIONS:
        prompt_u = f"{q}\nA. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\nRéponds uniquement par la lettre (A, B, C ou D)."
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": prompt_u}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inp = tok(p_str, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        pred_raw = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"\b([ABCD])\b", pred_raw.upper())
        pred = m.group(1) if m else (pred_raw[:1].upper() if pred_raw else "?")
        ok = int(pred == ans)
        mcq_ok += ok
        by_dom.setdefault(dom, []).append(ok)

    math_ok = 0
    for q, ans in MATH_PROBLEMS:
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inp = tok(p_str, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
        pred_raw = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        nums = re.findall(r"-?\d+", pred_raw.replace(" ", ""))
        ok = int(bool(nums) and int(nums[-1]) == ans)
        math_ok += ok

    code_ok = 0
    for _cid, q, assertion in CODE_TASKS:
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inp = tok(p_str, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
        pred_raw = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok = int(_run_py_test(_extract_code(pred_raw), assertion))
        code_ok += ok

    dom_scores = {d: f"{sum(v)}/{len(v)}" for d, v in by_dom.items()}
    res = {
        "label": label,
        "mcq": f"{mcq_ok}/{len(MCQ_QUESTIONS)}",
        "mcq_pct": round(100.0 * mcq_ok / len(MCQ_QUESTIONS), 1),
        "mcq_by_domain": dom_scores,
        "math": f"{math_ok}/{len(MATH_PROBLEMS)}",
        "math_pct": round(100.0 * math_ok / len(MATH_PROBLEMS), 1),
        "code": f"{code_ok}/{len(CODE_TASKS)}",
        "code_pct": round(100.0 * code_ok / len(CODE_TASKS), 1),
    }
    print(f"[KNOWLEDGE {label:16s}] MCQ={res['mcq']} ({res['mcq_pct']}%) {dom_scores} | Math={res['math']} | Code={res['code']}", flush=True)
    return res


def eval_cross_domain_slides(model: Any, tok: Any, mode: str, out_sub: Path) -> dict[str, Any]:
    if out_sub.exists():
        shutil.rmtree(out_sub)
    out_sub.mkdir(parents=True, exist_ok=True)
    skill_txt = DWA_SKILL_MD.read_text(encoding="utf-8") if DWA_SKILL_MD.exists() else ""

    rows = []
    tot_in, tot_out = 0, 0
    n_pass, n_1st_clean = 0, 0
    for tid, fname, prompt, markers, need_chart in CROSS_DOMAIN_SLIDES:
        td = out_sub / tid
        td.mkdir(parents=True, exist_ok=True)
        with MCPStdioClient([str(DWA_BIN), "mcp", "--dir", str(td)], timeout=35.0) as client:
            oa_tools = mcp_tools_to_openai(client.tools)
            sys_msg = (
                MINIMAL_SYSTEM + "\n\n### DWA MCP Instructions\n" + client.instructions + "\n\n### DWA Skill\n" + skill_txt
                if mode == "base_full_prompt"
                else MINIMAL_SYSTEM
            )
            messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
            t_in, t_out = 0, 0
            first_checked, first_clean, first_iss = False, False, 0

            for _turn in range(1, 5):
                p_str = tok.apply_chat_template(
                    messages, tools=oa_tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                inp = tok(p_str, return_tensors="pt").to("cuda")
                in_n = int(inp["input_ids"].shape[1])
                t_in += in_n
                with torch.no_grad():
                    out_ids = model.generate(**inp, max_new_tokens=1000, do_sample=False, pad_token_id=tok.eos_token_id)
                gen_ids = out_ids[0, in_n:]
                t_out += int(gen_ids.shape[0])
                raw = tok.decode(gen_ids, skip_special_tokens=True).strip()
                calls = parse_qwen35_tool_calls(raw, client.tools_by_name)
                if not calls:
                    break
                messages.append({"role": "assistant", "content": raw})
                for fn, fargs in calls:
                    ok_s, errs_s = validate_tool_arguments(client.tools_by_name, fn, fargs)
                    g_err = _sandbox_guard(fn, fargs) if ok_s else None
                    if not ok_s:
                        obs = json.dumps({"schema_error": errs_s}, ensure_ascii=False)
                    elif g_err:
                        obs = json.dumps({"error": g_err}, ensure_ascii=False)
                    else:
                        r = client.call_tool(fn, fargs)
                        st = r.structured or {}
                        slim = {k: v for k, v in st.items() if k not in ("rendered_html", "rendered_css")} if st else r.text[:800]
                        obs = json.dumps(slim, ensure_ascii=False, separators=(",", ":")) if isinstance(slim, dict) else slim
                        if fn in ("create_deck", "edit_deck") and not first_checked:
                            first_checked = True
                            first_iss = len(st.get("issues", [])) if isinstance(st, dict) else 1
                            first_clean = (not r.is_error) and first_iss == 0
                    messages.append({"role": "tool", "name": fn, "content": obs})

            fp = td / fname
            md_txt = fp.read_text(encoding="utf-8") if fp.exists() else ""
            st_f = (client.call_tool("check_file", {"path": fname}).structured or {}) if fp.exists() else {}
            errs = [i for i in st_f.get("issues", []) if i.get("severity") == "error"]
            missing = [m for m in markers if m.lower() not in md_txt.lower()]
            pptx_p = td / fname.replace(".md", ".pptx")
            charts = 0
            if pptx_p.exists():
                with zipfile.ZipFile(pptx_p) as z:
                    charts = len([n for n in z.namelist() if n.startswith("ppt/charts/chart") and n.endswith(".xml")])
            word_count = len(re.findall(r"\b\w+\b", md_txt))
            passed = fp.exists() and len(errs) == 0 and len(missing) == 0 and (charts >= 1 if need_chart else True)

        n_pass += int(passed)
        n_1st_clean += int(first_clean)
        tot_in += t_in
        tot_out += t_out
        print(
            f"[CROSS {mode:16s}] {'PASS' if passed else 'FAIL'} {tid:<20} | 1st_clean={str(first_clean):5s} (iss={first_iss}) | "
            f"tok={t_in+t_out:6,} words={word_count:3d} charts={charts} missing={missing}",
            flush=True,
        )
        rows.append(
            {
                "task_id": tid,
                "passed": passed,
                "first_shot_clean": first_clean,
                "first_issues": first_iss,
                "in_tokens": t_in,
                "out_tokens": t_out,
                "total_tokens": t_in + t_out,
                "word_count": word_count,
                "pptx_charts": charts,
                "missing": missing,
                "markdown": md_txt,
            }
        )
    return {
        "mode": mode,
        "passed": n_pass,
        "total": len(CROSS_DOMAIN_SLIDES),
        "first_shot_clean": n_1st_clean,
        "total_tokens": tot_in + tot_out,
        "total_in_tokens": tot_in,
        "total_out_tokens": tot_out,
        "rows": rows,
    }


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--skip-base", action="store_true")
    args = p.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    model.eval()

    print("=== PART 1: KNOWLEDGE & REASONING RETENTION (CARTRIDGE OFF vs CARTRIDGE ON) ===", flush=True)
    k_off = None
    if not args.skip_base:
        with model.disable_adapter():
            k_off = eval_knowledge(model, tok, "CARTRIDGE_OFF")
    k_on = eval_knowledge(model, tok, "CARTRIDGE_ON")

    print("\n=== PART 2: CROSS-DOMAIN DWA SLIDES (BIO, LAW, MACRO, ENERGY) ===", flush=True)
    cd_base_full = None
    if not args.skip_base:
        with model.disable_adapter():
            cd_base_full = eval_cross_domain_slides(model, tok, "base_full_prompt", args.out_dir / "base_full_prompt")
    cd_cart = eval_cross_domain_slides(model, tok, "cartridge_min", args.out_dir / "cartridge_min")

    report = {
        "adapter_dir": str(args.adapter_dir),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "knowledge_off": k_off,
        "knowledge_on": k_on,
        "cross_domain_base_full_prompt": cd_base_full,
        "cross_domain_cartridge_minimal": cd_cart,
    }
    (args.out_dir / "retention_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== DONE in {report['elapsed_s']}s -> {args.out_dir / 'retention_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
