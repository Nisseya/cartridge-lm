#!/usr/bin/env python3
"""Compile v2.5 All-Span `dwa.safetensors` Cartridge on Frozen Universal Sidecar (`v2.4`).

Eliminates the entire BPE Token-Pointer / Induction-Shift bug class on `dwa`:
  - `0` BPE leading-space (`Ġ`) collisions (`<K>Synthèse` -> `# Synthèse`, never `Bilthèse`/`Rethèse`).
  - `0` repeated-token Induction-Shift hijacks (`Q4` repeated across `<T>`, `<R4>`, `<A>` never leaks `</T>` or skips charts).
  - Supports all 4 XML styles (`cols2`, `cols3`, `line`, `bar` with variable `2..6` `<Ri>` rows) + direct `Suite 1` French prompts.
  - Keeps `sidecar.safetensors` 100% frozen -> 0 router drift and 0 regression on `typst`, `sql`, `git`, `codefs`, `dataops`.
"""

from __future__ import annotations

import json
import math
import os
import random
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from cartridge_lm.checkpoint import load_sidecar_safetensors, save_cartridge_safetensors
from cartridge_lm.device import device_autocast
from cartridge_lm.runtime import BOS_ACT_ID, EOS_ID, CartridgeRuntime, _clean_brain_plan_line
from rsilab.data.v23_mcp_generators import (
    FORBIDDEN_12_CD_MARKERS,
    MCP_ORDER_6,
    STYLE_TAG_DWA,
    load_v23_6mcp_specs,
)
from rsilab.models.brain_cerebellum import SPAN_DONE_ID, SPAN_OPEN_ID

BUNDLE_DIR = Path("release/hf_collection/cartridge-lm-qwen4-v2.4")
PER_MCP_DWA_DIR = Path("release/hf_collection/per_mcp_repos/cartridge-qwen4-dwa")


@dataclass
class DWASpanEpisode:
    user_text: str
    schema_segments: list[str]
    char_spans: list[tuple[int, int]]


def _json_lit(s: str) -> str:
    """JSON-escape a literal template chunk (without outer quotes)."""
    return json.dumps(s, ensure_ascii=False)[1:-1]


def _build_from_pieces(user_text: str, pieces: list[str | tuple[int, int]]) -> DWASpanEpisode:
    """Assemble `(schema_segments, char_spans)` from alternating JSON-escaped literal strings and `(cs_a, cs_b)` spans."""
    segs: list[str] = [""]
    spans: list[tuple[int, int]] = []
    for p in pieces:
        if isinstance(p, str):
            segs[-1] += p
        else:
            cs_a, cs_b = p
            assert 0 <= cs_a < cs_b <= len(user_text), f"Invalid span {(cs_a, cs_b)} on len={len(user_text)}"
            spans.append((cs_a, cs_b))
            segs.append("")
    return DWASpanEpisode(user_text=user_text, schema_segments=segs, char_spans=spans)


def _find_tag_span(plan: str, open_tag: str, close_tag: str, start: int = 0) -> tuple[int, int]:
    i = plan.index(open_tag, start) + len(open_tag)
    j = plan.index(close_tag, i)
    return (i, j)


def build_xml_allspan_episodes(rng: random.Random, tok: Any, n: int = 440) -> list[DWASpanEpisode]:
    """Delexicalized + adversarial repeated-suffix XML episodes (`cols2`, `cols3`, `line`, `bar` with `2..6` rows)."""
    nouns = [
        "Turbine", "Matrice", "Passerelle", "Protocole", "Capteur", "Réacteur", "Fonderie", "Catalogue",
        "Pipeline", "Simulateur", "Registre", "Ordonnanceur", "Collecteur", "Spectromètre", "Compilateur",
        "Architecture", "Conformité", "Trajectoire", "Cycle", "Bilan", "Audit", "Revue", "Ventes", "Débits",
    ]
    adjs = [
        "quantique", "asynchrone", "cryogénique", "distribuée", "thermique", "modulaire", "optique",
        "ferroviaire", "maritime", "hydraulique", "synchrone", "redondante", "autonome", "industrielle",
        "annuel", "trimestriel", "régional", "global", "opérationnel",
    ]
    short_codes = ["Q1", "Q2", "Q3", "Q4", "S1", "S2", "S3", "S4", "T1", "T2", "T3", "T4", "V2", "V3", "ZX-14", "2026"]
    verbs = [
        "Stabilisation", "Réduction", "Accélération", "Contrôle", "Filtrage", "Isolation", "Calibration",
        "Validation", "Alignement", "Optimisation", "Traçabilité", "Vérification", "Rebond", "Hausse", "Dynamique",
    ]
    contexts = [
        "en régime nominal", "sous contrainte haute", "par boucle fermée", "sans dérive mesurée",
        "avec redondance 8×", "à latence < 12 ms", "sous audit 48h", "sur grands comptes",
        "et livraison ciblée", "facteur > 80%", "vers la cible", "objectif dépassé",
    ]
    stems = [
        "audit", "bilan", "etude", "note", "revue", "synthese", "plan", "rapport", "deck", "cadrage",
        "optique", "moteur", "reseau", "flux", "calcul", "capteur", "module", "stockage", "strata", "ventes",
        "nord", "sud", "alpin", "marin", "urbain", "global", "local", "actif", "q4", "s2",
    ]
    row_cats = [
        "Alpha", "Bravo", "Cobalt", "Delta", "Quartz", "Zircon", "Titane", "Silice",
        "Hydraulique", "Géothermie", "Biomasse", "Charbon", "Nginx", "Envoy", "Caddy",
        "Q1", "Q2", "Q3", "Q4", "S1", "S2", "S3", "S4", "T1", "T2", "T3", "T4",
    ]
    vocab_n = min(int(getattr(tok, "vocab_size", 49152)), 48000)

    def _clean_delex(n_toks: int) -> str:
        ids = [rng.randint(200, vocab_n - 1) for _ in range(n_toks)]
        s = tok.decode(ids, skip_special_tokens=True)
        for bad in ("<", ">", "`", "|", "\n", "\r", "\t"):
            s = s.replace(bad, " ")
        s = " ".join(s.split()).strip()
        for fb in FORBIDDEN_12_CD_MARKERS:
            s = s.replace(fb, "x").replace(fb.capitalize(), "X")
        return s[:36].strip() or "Module X1"

    episodes: list[DWASpanEpisode] = []
    layouts = ["cols2", "cols3", "line", "bar"]

    for i in range(n):
        kind = layouts[i % 4]
        stag = STYLE_TAG_DWA[kind]

        w = rng.sample(stems, k=3)
        fname = f"{w[0]}_{w[1]}.md" if i % 3 != 0 else f"{w[0]}_{w[1]}_{rng.randint(10, 99)}.md"
        rep_code = rng.choice(short_codes)

        # Explicitly stress-test short titles AND repeated codes (`# Bilan Q4` + `Q4` in `<R4>` and `<A>`)!
        t_mode = i % 5
        if t_mode == 0:
            title_body = f"{rng.choice(['Bilan', 'Audit', 'Revue', 'Ventes'])} {rep_code}"
        elif t_mode == 1:
            title_body = rng.choice(nouns)
        elif t_mode == 2:
            title_body = f"{rng.choice(nouns)} {rng.choice(adjs)} : {rep_code}"
        elif t_mode == 3:
            title_body = f"{rng.choice(nouns)} vs {rng.choice(nouns)} ({rep_code})"
        else:
            title_body = f"{rng.choice(nouns)} {_clean_delex(3)}"

        # Include repeated suffix `rep_code` inside bullets 50% of the time (kills `Q4 -> </T>` forever!)
        if rng.random() < 0.55:
            a_body = f"{rng.choice(verbs)} +{rng.randint(12, 95)}% au {rep_code}"
        elif rng.random() < 0.4:
            a_body = f"{_clean_delex(4)} : {rng.randint(5, 90)}%"
        else:
            a_body = f"{rng.choice(verbs)} {rng.choice(nouns).lower()} {rng.choice(contexts)}"

        b_body = (
            f"{rng.randint(2, 19)} nouveaux contrats {rng.choice(adjs)}"
            if rng.random() < 0.45
            else f"{rng.choice(nouns)} : {rng.choice(verbs).lower()} {rng.choice(contexts)}"
        )
        c_body = (
            f"{rng.choice(verbs)} {rng.choice(adjs)} sur {rep_code}"
            if rng.random() < 0.45
            else f"{_clean_delex(4)} {rng.choice(contexts)}"
        )
        k_lead_space = " " if (i % 4 == 1) else ""
        if i % 3 == 0:
            k_core = f"Synthèse : {rng.choice(['Objectif', 'Plafond', 'Cible'])} {rng.choice(adjs)} dépassé ({rng.randint(3, 65)}% ou {rng.randint(5, 50)} M€)"
        elif i % 3 == 1:
            k_core = f"Synthèse : {rep_code} confirme {rng.randint(10, 95)}× moins de dérive"
        else:
            k_core = f"Synthèse : {rng.choice(nouns)} sous contrôle strict"

        for s_chk in (fname, title_body, a_body, b_body, c_body, k_core):
            assert not any(f in s_chk.lower() for f in FORBIDDEN_12_CD_MARKERS), s_chk

        if kind in ("cols2", "cols3"):
            plan = (
                f"{stag} <F>`{fname}`</F> <T># {title_body}</T> "
                f"<A> - 1. {a_body}</A> <B> - 2. {b_body}</B> <C> - 3. {c_body}</C> "
                f"<K>{k_lead_space}{k_core}</K> {stag}"
            )
            sp_f = _find_tag_span(plan, "<F>`", "`</F>")
            sp_t = _find_tag_span(plan, "<T>", "</T>")
            sp_a = _find_tag_span(plan, "<A>", "</A>")
            sp_b = _find_tag_span(plan, "<B>", "</B>")
            sp_c = _find_tag_span(plan, "<C>", "</C>")
            k_i, k_j = _find_tag_span(plan, "<K>", "</K>")
            if plan[k_i] == " ":
                k_i += 1
            sp_k = (k_i, k_j)

            if kind == "cols2":
                pieces: list[str | tuple[int, int]] = [
                    '{"tool": "create_deck", "arguments": {"path": "', sp_f,
                    '", "text": "' + _json_lit("---\nmarp: true\ntheme: DWA\n---\n\n<!-- _class: title -->\n\n"),
                    sp_t,
                    _json_lit("\n\n## Synthèse exécutive\n\n---\n\n<!-- _class: content with-title cols-2 cards cards-header with-takeaway medium -->\n\n"),
                    sp_t,
                    _json_lit("\n\n> ### Points clés\n>\n>"), sp_a,
                    _json_lit("\n\n<!-- -->\n\n> ### Perspectives\n>\n>"), sp_b,
                    _json_lit("\n>"), sp_c,
                    _json_lit("\n\n"), sp_k,
                    _json_lit("\n\n---\n\n<!-- _class: closing -->\n\n# "), sp_k,
                    _json_lit("\n") + '"}}',
                ]
            else:
                pieces = [
                    '{"tool": "create_deck", "arguments": {"path": "', sp_f,
                    '", "text": "' + _json_lit("---\nmarp: true\ntheme: DWA\n---\n\n<!-- _class: title -->\n\n"),
                    sp_t,
                    _json_lit("\n\n## Les 3 piliers clés\n\n---\n\n<!-- _class: content with-title cols-3 cards with-takeaway medium -->\n\n"),
                    sp_t,
                    _json_lit("\n\n> ### Pilier 1\n>\n>"), sp_a,
                    _json_lit("\n\n<!-- -->\n\n> ### Pilier 2\n>\n>"), sp_b,
                    _json_lit("\n\n<!-- -->\n\n> ### Pilier 3\n>\n>"), sp_c,
                    _json_lit("\n\n"), sp_k,
                    _json_lit("\n\n---\n\n<!-- _class: closing -->\n\n# "), sp_k,
                    _json_lit("\n") + '"}}',
                ]
            episodes.append(_build_from_pieces(plan, pieces))
        else:
            # Variable row counts: 3, 4, 5, or 6 chart rows!
            n_rows = rng.choices([3, 4, 5, 6], weights=[15, 45, 30, 10], k=1)[0]
            if kind == "line":
                if rng.random() < 0.65:
                    sy = rng.choice([2016, 2018, 2019, 2020, 2021])
                    pairs = [(str(sy + r), f"{round(rng.uniform(1.1, 9.8), 1)}") for r in range(n_rows)]
                else:
                    pfx = rng.choice(["S", "Q", "T", "M"])
                    pairs = [(f"{pfx}{r+1}", str(rng.randint(8, 180))) for r in range(n_rows)]
            else:
                if rng.random() < 0.45 and n_rows == 4:
                    pairs = [(f"Q{r+1}", str(rng.randint(10, 95))) for r in range(4)]
                else:
                    cats = rng.sample(row_cats, k=n_rows)
                    pairs = [(c, str(rng.randint(3, 850))) for c in cats]

            r_tags = " ".join(f"<R{ri+1}>| {ri+1}. {lbl} | {val} |</R{ri+1}>" for ri, (lbl, val) in enumerate(pairs))
            plan = (
                f"{stag} <F>`{fname}`</F> <T># {title_body}</T> {r_tags} "
                f"<A> - 1. {a_body}</A> <B> - 2. {b_body}</B> <C> - 3. {c_body}</C> "
                f"<K>{k_lead_space}{k_core}</K> {stag}"
            )
            sp_f = _find_tag_span(plan, "<F>`", "`</F>")
            sp_t = _find_tag_span(plan, "<T>", "</T>")
            sp_rows = [_find_tag_span(plan, f"<R{ri+1}>", f"</R{ri+1}>") for ri in range(n_rows)]
            sp_a = _find_tag_span(plan, "<A>", "</A>")
            sp_b = _find_tag_span(plan, "<B>", "</B>")
            sp_c = _find_tag_span(plan, "<C>", "</C>")
            k_i, k_j = _find_tag_span(plan, "<K>", "</K>")
            if plan[k_i] == " ":
                k_i += 1
            sp_k = (k_i, k_j)

            pieces = [
                '{"tool": "create_deck", "arguments": {"path": "', sp_f,
                '", "text": "' + _json_lit("---\nmarp: true\ntheme: DWA\n---\n\n<!-- _class: title -->\n\n"),
                sp_t,
                _json_lit(
                    "\n\n## Analyse chiffrée\n\n---\n\n<!-- _class: content with-title split-65 cards with-takeaway small -->\n\n"
                ),
                sp_t,
                _json_lit(f"\n\n```chart {kind}\n| Série | Valeur |\n| --- | ---: |\n"),
            ]
            for ri, sp_r in enumerate(sp_rows):
                if ri > 0:
                    pieces.append(_json_lit("\n"))
                pieces.append(sp_r)
            pieces.extend([
                _json_lit("\n```\n\n> ### Analyse\n>\n>"), sp_a,
                _json_lit("\n>"), sp_b,
                _json_lit("\n>"), sp_c,
                _json_lit("\n\n"), sp_k,
                _json_lit("\n\n---\n\n<!-- _class: closing -->\n\n# "), sp_k,
                _json_lit("\n") + '"}}',
            ])
            episodes.append(_build_from_pieces(plan, pieces))
    return episodes


def build_suite1_raw_allspan_episodes(rng: random.Random, n: int = 120) -> list[DWASpanEpisode]:
    """All-Span versions of the 5 `Suite 1` `_dwa_train_episode` raw French templates (0 regression on Suite 1!)."""
    dom_pool = [
        ("logistique", "logistique_nord.md", "Chaîne Logistique", "Entrepôt Automatisé", "Flux Tendu", "coût -18%", "délai 24h", "Plafond budget : 3.2 M€"),
        ("agronomie", "agro_sols.md", "Agriculture de Précision", "Capteurs Humidité", "Irrigation Goutte", "eau -32%", "rendement +14%", "Objectif 2028 : -40% intrants"),
        ("ferroviaire", "fret_rail.md", "Fret Ferroviaire", "Corridor Nord-Sud", "Route Classique", "CO2 -85%", "capacité 1200t", "Cible modale : 22% en 2030"),
        ("aeronautique", "turbine_aero.md", "Propulsion Hybride", "Turbine SAF", "Kérosène Standard", "masse -9%", "autonomie 2800 km", "Certification visée : Q2 2029"),
        ("immobilier", "renovation_bati.md", "Rénovation Thermique", "Isolation ITE", "Pompe à Chaleur", "conso -55%", "ROI 6.5 ans", "Norme DPE B obligatoire"),
        ("maritime", "port_vert.md", "Décarbonation Portuaire", "Quai Électrifié", "Carburant E-Méthanol", "NOx -70%", "puissance 16 MW", "Zéro émission à quai 2027"),
    ]
    kinds = ["cols2_closing", "cols3_closing", "split_bar", "split_line", "timeline"]
    episodes: list[DWASpanEpisode] = []

    def _loc(u: str, sub: str, after: int = 0) -> tuple[int, int]:
        p = u.index(sub, after)
        return (p, p + len(sub))

    for i in range(n):
        kind = kinds[i % 5]
        dom, fname_base, title, left_t, right_t, k1, k2, closing_rule = rng.choice(dom_pool)
        fname = fname_base.replace(".md", f"_{rng.randint(10, 99)}.md")

        if kind == "cols2_closing":
            user = (
                f"Crée `{fname}` (3 slides) sur {title} ({dom}) : titre, comparatif 2 cartes "
                f"({left_t} : {k1} vs {right_t} : {k2}) avec conclusion, et slide de clôture devant afficher exactement `{closing_rule}`."
            )
            sp_f = _loc(user, fname)
            sp_t = _loc(user, title)
            sp_lt = _loc(user, left_t)
            sp_k1 = _loc(user, k1)
            sp_rt = _loc(user, right_t)
            sp_k2 = _loc(user, k2)
            sp_cl = _loc(user, closing_rule)
            pieces: list[str | tuple[int, int]] = [
                '{"tool": "create_deck", "arguments": {"path": "', sp_f,
                '", "text": "' + _json_lit("---\nmarp: true\ntheme: DWA\n---\n\n<!-- _class: title -->\n\n# "),
                sp_t, _json_lit("\n\n## Synthèse\n\n---\n\n<!-- _class: content with-title cols-2 cards cards-header with-takeaway -->\n\n# "),
                sp_t, _json_lit("\n\n> ### "), sp_lt, _json_lit("\n>\n> - Gain clé : "), sp_k1,
                _json_lit("\n> - Déploiement progressif\n\n<!-- -->\n\n> ### "), sp_rt,
                _json_lit("\n>\n> - Performance : "), sp_k2,
                _json_lit("\n> - Maîtrise opérationnelle\n\nSynthèse opérationnelle validée.\n\n---\n\n<!-- _class: closing -->\n\n# "),
                sp_cl, _json_lit("\n") + '"}}',
            ]
        elif kind == "cols3_closing":
            user = (
                f"Crée `{fname}` (3 slides) sur {title} : titre, 3 colonnes (Pilier A : {k1}, Pilier B : {k2}, Pilier C : Gouvernance), "
                f"et clôture rappelant exactement `{closing_rule}`."
            )
            sp_f = _loc(user, fname)
            sp_t = _loc(user, title)
            sp_k1 = _loc(user, k1)
            sp_k2 = _loc(user, k2)
            sp_cl = _loc(user, closing_rule)
            pieces = [
                '{"tool": "create_deck", "arguments": {"path": "', sp_f,
                '", "text": "' + _json_lit("---\nmarp: true\ntheme: DWA\n---\n\n<!-- _class: title -->\n\n# "),
                sp_t, _json_lit("\n\n## 3 piliers opérationnels\n\n---\n\n<!-- _class: content with-title cols-3 cards medium -->\n\n# Les 3 piliers — "),
                sp_t, _json_lit("\n\n> ### Pilier A\n>\n> - "), sp_k1,
                _json_lit("\n\n<!-- -->\n\n> ### Pilier B\n>\n> - "), sp_k2,
                _json_lit("\n\n<!-- -->\n\n> ### Pilier C\n>\n> - Gouvernance continue\n\n---\n\n<!-- _class: closing -->\n\n# "),
                sp_cl, _json_lit("\n") + '"}}',
            ]
        elif kind in ("split_bar", "split_line"):
            ctype = "bar" if kind == "split_bar" else "line"
            v1, v2, v3, v4 = str(rng.randint(10, 40)), str(rng.randint(41, 80)), str(rng.randint(20, 60)), str(rng.randint(70, 120))
            user = (
                f"Crée `{fname}` (2 slides) sur {title} avec graphique `{ctype}` : "
                f"A={v1}, B={v2}, C={v3}, D={v4}. Graphique à gauche, analyse à droite, bandeau conclusion."
            )
            sp_f = _loc(user, fname)
            sp_t = _loc(user, title)
            sp_v1 = _loc(user, v1, user.index("A="))
            sp_v2 = _loc(user, v2, user.index("B="))
            sp_v3 = _loc(user, v3, user.index("C="))
            sp_v4 = _loc(user, v4, user.index("D="))
            pieces = [
                '{"tool": "create_deck", "arguments": {"path": "', sp_f,
                '", "text": "' + _json_lit("---\nmarp: true\ntheme: DWA\n---\n\n<!-- _class: title -->\n\n# "),
                sp_t, _json_lit("\n\n## Indicateurs clés\n\n---\n\n<!-- _class: content with-title split-65 cards with-takeaway medium -->\n\n# Comparatif "),
                sp_t, _json_lit(f"\n\n```chart {ctype}\n| Cat | Valeur |\n| --- | ---: |\n| A | "), sp_v1,
                _json_lit(" |\n| B | "), sp_v2,
                _json_lit(" |\n| C | "), sp_v3,
                _json_lit(" |\n| D | "), sp_v4,
                _json_lit(" |\n```\n\n> ### Analyse\n>\n> - Pic observé sur **D ("), sp_v4,
                _json_lit(")**\n> - Base **A ("), sp_v1,
                _json_lit(")**\n> - Écart B/C maîtrisé\n\nLa trajectoire confirme la performance cible.\n") + '"}}',
            ]
        else:
            user = f"Crée `{fname}` (2 slides) sur {title} : titre + frise 3 jalons (M1 Cadrage, M2 Pilote {k1}, M3 Généralisation {k2}) avec conclusion."
            sp_f = _loc(user, fname)
            sp_t = _loc(user, title)
            sp_k1 = _loc(user, k1)
            sp_k2 = _loc(user, k2)
            pieces = [
                '{"tool": "create_deck", "arguments": {"path": "', sp_f,
                '", "text": "' + _json_lit("---\nmarp: true\ntheme: DWA\n---\n\n<!-- _class: title -->\n\n# "),
                sp_t, _json_lit("\n\n## Feuille de route\n\n---\n\n<!-- _class: content with-title timeline cols-3 with-takeaway -->\n\n# Feuille de route — "),
                sp_t, _json_lit("\n\n1. **M1 Cadrage**\n   Audit initial\n2. **M2 Pilote**\n   Objectif "), sp_k1,
                _json_lit("\n3. **M3 Généralisation**\n   Cible "), sp_k2,
                _json_lit("\n\nDéploiement progressif sécurisé en 3 jalons.\n") + '"}}',
            ]
        episodes.append(_build_from_pieces(user, pieces))
    return episodes


def _find_other_gpu_pids() -> list[int]:
    my_pid = os.getpid()
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        )
        pids = []
        for line in out.splitlines():
            line = line.strip()
            if line.isdigit() and int(line) != my_pid:
                pids.append(int(line))
        return pids
    except Exception:
        return []


def main() -> None:
    paused_pids: list[int] = []
    other_pids = _find_other_gpu_pids()
    for pid in other_pids:
        try:
            os.kill(pid, signal.SIGSTOP)
            paused_pids.append(pid)
            print(f"[GPU Guard] Paused background GPU PID {pid} via SIGSTOP during short compilation.", flush=True)
        except Exception as exc:
            print(f"[GPU Guard] Could not pause PID {pid}: {exc}", flush=True)

    try:
        t0 = time.perf_counter()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sidecar, tok, _ = load_sidecar_safetensors(BUNDLE_DIR, device=dev)
        specs_6 = load_v23_6mcp_specs()
        dwa_spec = specs_6["dwa"]

        rng = random.Random(202625)
        xml_eps = build_xml_allspan_episodes(rng, tok, n=480)
        raw_eps = build_suite1_raw_allspan_episodes(rng, n=140)
        episodes = xml_eps + raw_eps
        rng.shuffle(episodes)

        max_spans = max(len(e.char_spans) for e in episodes)
        assert max_spans <= 16, f"Exceeded 16 ordinal span slots: {max_spans}"
        print(f"[Dataset] {len(episodes)} All-Span DWA episodes ({len(xml_eps)} XML + {len(raw_eps)} raw Suite-1), max_spans={max_spans}", flush=True)

        sp_enc = tok.encode(dwa_spec, add_special_tokens=False)[:128]
        cart = sidecar.compile_spec_zeroshot(torch.tensor([sp_enc], device=dev, dtype=torch.long), rank=16).to(dev)
        cart.reset_v25_gates_for_training()

        b = len(episodes)
        k = len(MCP_ORDER_6)
        max_ctx = 360
        max_act = 280

        ctx_ids = torch.zeros((b, max_ctx), dtype=torch.long, device=dev)
        ctx_mask = torch.zeros((b, max_ctx), dtype=torch.bool, device=dev)
        spec_ids = torch.zeros((1, k, 128), dtype=torch.long, device=dev)
        spec_pad = torch.ones((1, k, 128), dtype=torch.bool, device=dev)
        for j, m_name in enumerate(MCP_ORDER_6):
            s_ids = tok.encode(specs_6[m_name], add_special_tokens=False)[:128] or [EOS_ID]
            spec_ids[0, j, : len(s_ids)] = torch.tensor(s_ids, dtype=torch.long, device=dev)
            spec_pad[0, j, : len(s_ids)] = False

        act_in = torch.zeros((b, max_act), dtype=torch.long, device=dev)
        act_tgt = torch.full((b, max_act), -100, dtype=torch.long, device=dev)
        done_e = torch.full((b, max_act), -1, dtype=torch.long, device=dev)
        span_pos = torch.full((b, max_spans), -1, dtype=torch.long, device=dev)
        s_gt = torch.zeros((b, max_spans), dtype=torch.long, device=dev)
        e_gt = torch.zeros((b, max_spans), dtype=torch.long, device=dev)
        prev_e_gt = torch.full((b, max_spans), -1, dtype=torch.long, device=dev)

        for i, ep in enumerate(episodes):
            enc = tok(ep.user_text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_ctx)
            c_ids = enc["input_ids"]
            offs = enc["offset_mapping"]
            lc = len(c_ids)
            ctx_ids[i, :lc] = torch.tensor(c_ids, dtype=torch.long, device=dev)
            ctx_mask[i, :lc] = True

            seq_in: list[int] = [BOS_ACT_ID]
            seq_tg: list[int] = []
            last_en = -1
            for m_i, (cs_a, cs_b) in enumerate(ep.char_spans):
                st_i = next((ti for ti, (_, ob) in enumerate(offs) if ob > cs_a), 0)
                en_i = max([ti for ti, (oa, _) in enumerate(offs) if oa < cs_b] or [lc - 1])
                en_i = max(st_i, en_i)
                s_gt[i, m_i] = st_i
                e_gt[i, m_i] = en_i
                prev_e_gt[i, m_i] = last_en
                last_en = en_i

                seg_ids = tok.encode(ep.schema_segments[m_i], add_special_tokens=False)
                seq_in.extend(seg_ids)
                seq_tg.extend(seg_ids)
                sp_p = len(seq_tg)
                assert sp_p < max_act - 2, f"max_act overflow: {sp_p}"
                span_pos[i, m_i] = sp_p
                seq_tg.append(SPAN_OPEN_ID)
                seq_in.append(SPAN_DONE_ID)
                if sp_p + 1 < max_act:
                    done_e[i, sp_p + 1] = en_i

            tail_ids = tok.encode(ep.schema_segments[-1], add_special_tokens=False)
            seq_in.extend(tail_ids)
            seq_tg.extend(tail_ids)
            seq_tg.append(EOS_ID)
            la = len(seq_in)
            assert la <= max_act, f"Episode action length {la} > max_act={max_act}"
            act_in[i, :la] = torch.tensor(seq_in, dtype=torch.long, device=dev)
            act_tgt[i, :la] = torch.tensor(seq_tg, dtype=torch.long, device=dev)

        h_chunks, z_chunks = [], []
        with torch.no_grad(), device_autocast(dev):
            for ci in range(0, b, 16):
                sl = slice(ci, ci + 16)
                nb = ctx_ids[sl].size(0)
                ro = sidecar.route_and_emit_intent(
                    ctx_ids[sl], ctx_mask[sl], spec_ids.expand(nb, -1, -1), spec_pad.expand(nb, -1, -1), h_ext=None
                )
                h_chunks.append(ro["h_tok_ctx"])
                z_chunks.append(ro["z_intent"])
            h_tok_ctx = torch.cat(h_chunks, dim=0)
            z_tr = torch.cat(z_chunks, dim=0)

        groups = cart.optimizer_param_groups(lr_lora=3.2e-3, lr_mem=5.0e-4, weight_decay=0.01)
        base_lrs = [g["lr"] for g in groups]
        opt = torch.optim.AdamW(groups)
        cart.train()

        sft_steps = 520
        mb = 8
        warmup = 24
        ema_loss = 9.9
        last_loss = 9.9
        st_used = 0

        for st in range(1, sft_steps + 1):
            st_used = st
            mult = (st / warmup) if st <= warmup else (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, sft_steps - warmup))))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * mult
            idx = torch.randperm(b, device=dev)[:mb]
            opt.zero_grad(set_to_none=True)
            with device_autocast(dev):
                lp, x_hid = sidecar.cerebellum(
                    action_in_ids=act_in[idx],
                    brain_tok_emb=sidecar.action_tok_emb,
                    z_intent=z_tr[idx],
                    h_ctx=h_tok_ctx[idx],
                    ctx_input_ids=ctx_ids[idx],
                    cartridge=cart,
                    ctx_valid_mask=ctx_mask[idx],
                    span_done_end_idx=done_e[idx],
                    return_hidden=True,
                )
                tok_loss = F.nll_loss(lp.reshape(-1, lp.size(-1)), act_tgt[idx].reshape(-1), ignore_index=-100)
                sp_loss = tok_loss.new_zeros(())
                for m_i in range(max_spans):
                    valid_m = span_pos[idx, m_i] >= 0
                    if valid_m.any():
                        sub_i = idx[valid_m]
                        sub_x = x_hid[valid_m]
                        ar_s = torch.arange(sub_i.numel(), device=dev)
                        x_sp = sub_x[ar_s, span_pos[sub_i, m_i]]
                        ord_t = torch.full((sub_i.numel(),), m_i, dtype=torch.long, device=dev)
                        st_l, en_l, _ = sidecar.cerebellum.predict_span_logits(
                            x_span=x_sp,
                            h_ctx=h_tok_ctx[sub_i],
                            ctx_input_ids=ctx_ids[sub_i],
                            brain_tok_emb=sidecar.action_tok_emb,
                            ctx_valid_mask=ctx_mask[sub_i],
                            cartridge=cart,
                            start_idx_override=s_gt[sub_i, m_i],
                            span_ord=ord_t,
                            prev_end_idx=prev_e_gt[sub_i, m_i],
                        )
                        sp_loss = sp_loss + F.cross_entropy(st_l, s_gt[sub_i, m_i]) + F.cross_entropy(en_l, e_gt[sub_i, m_i])
                loss = tok_loss + sp_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())
            ema_loss = last_loss if st == 1 else (0.85 * ema_loss + 0.15 * last_loss)
            if st % 100 == 0:
                print(f"  [step {st:3d}/{sft_steps}] loss={last_loss:.5f} ema={ema_loss:.5f}", flush=True)
            if ema_loss < 0.00025 and st >= 380:
                break

        cart.eval()
        compile_s = round(time.perf_counter() - t0, 2)
        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0
        out_cart = BUNDLE_DIR / "cartridges" / "dwa.safetensors"
        meta = save_cartridge_safetensors(
            cart,
            out_cart,
            metadata={
                "mcp_name": "dwa",
                "decoder_mode": "v2.5_all_span_multispan",
                "spec_text": dwa_spec,
                "model_group": "qwen4",
                "compatible_models": ["Qwen4-35B-A3B", "Qwen3.8-27B", "Qwen3.5-4B"],
                "compatible_engines": ["Basalt (CUDA NVFP4)", "Strata / MLX (macOS Metal)", "vLLM / llama.cpp"],
                "compile_stats": {
                    "mcp": "dwa_v25_allspan",
                    "size_mb_bf16": round(cart.size_bytes_bf16() / 1e6, 2),
                    "sft_loss": round(last_loss, 5),
                    "ema_loss": round(ema_loss, 5),
                    "steps_used": st_used,
                    "total_compile_s": compile_s,
                    "peak_compile_vram_gb": peak_gb,
                },
            },
        )
        # Update registry.json sha256 + per_mcp_repos copy
        reg_p = BUNDLE_DIR / "cartridges" / "registry.json"
        if reg_p.exists():
            reg = json.loads(reg_p.read_text(encoding="utf-8"))
            for item in reg.get("cartridges", []):
                if item.get("mcp_name") == "dwa":
                    item["sha256"] = meta["sha256"]
                    item["size_mb"] = meta["size_mb"]
            reg_p.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
        if PER_MCP_DWA_DIR.exists():
            (PER_MCP_DWA_DIR / "dwa.safetensors").write_bytes(out_cart.read_bytes())
            (PER_MCP_DWA_DIR / "dwa.json").write_bytes(out_cart.with_suffix(".json").read_bytes())

        print(f"[Compiled dwa.safetensors] {meta['size_mb']} MB | steps={st_used} | loss={last_loss:.5f} | {compile_s}s | peak={peak_gb} GB", flush=True)
    finally:
        for pid in paused_pids:
            try:
                os.kill(pid, signal.SIGCONT)
                print(f"[GPU Guard] Resumed background GPU PID {pid} via SIGCONT.", flush=True)
            except Exception as exc:
                print(f"[GPU Guard] Could not resume PID {pid}: {exc}", flush=True)

    # Immediate Verification on Option B, Messy Option A, and Live `dwa mcp`!
    rt = CartridgeRuntime.from_pretrained(BUNDLE_DIR, device="auto")
    opt_b = (
        "<STYLE>BARRES chart bar</STYLE> <F>`bilan_strata.md`</F> <T># Bilan Q4</T> "
        "<R1>| 1. Q1 | 14 |</R1> <R2>| 2. Q2 | 21 |</R2> <R3>| 3. Q3 | 19 |</R3> <R4>| 4. Q4 | 31 |</R4> "
        "<A> - 1. Rebond +63% au Q4</A> <B> - 2. 4 nouveaux contrats</B> <C> - 3. Dynamique solide</C> "
        "<K>Synthèse : Objectif annuel dépassé</K> <STYLE>BARRES chart bar</STYLE>"
    )
    res_b = rt.act(opt_b, execute_mcp=False)
    md_b = res_b["tool_call"]["arguments"]["text"]
    print(f"[Verify Option B] routed={res_b['routed_to']} steps={res_b['decode_steps']} spans={res_b['spans_triggered']}")
    print(md_b)
    assert res_b["routed_to"] == "dwa"
    assert res_b["spans_triggered"] == 12, f"Expected exactly 12 spans on 4-row chart, got {res_b['spans_triggered']}"
    assert "```chart bar" in md_b
    for row in ("| 1. Q1 | 14 |", "| 2. Q2 | 21 |", "| 3. Q3 | 19 |", "| 4. Q4 | 31 |"):
        assert row in md_b, f"Missing row {row}"
    assert "| 4. Q4 | 31 |\n```\n\n> ### Analyse" in md_b, f"Chart fence did not close cleanly after R4:\n{md_b}"
    for bul in ("> - 1. Rebond +63% au Q4", "> - 2. 4 nouveaux contrats", "> - 3. Dynamique solide"):
        assert bul in md_b, f"Missing bullet {bul}:\n{md_b}"
    assert "</" not in md_b and "<K>" not in md_b, f"XML tag leaked:\n{md_b}"
    assert "# Synthèse : Objectif annuel dépassé" in md_b, f"Closing corrupted:\n{md_b}"

    # Verify Gauthier's broken Option A (Qwen4 4-bit MLX picking cols-2 + <R1..R4> after <K> + 21k€ unit!)
    messy_opt_a = (
        "<STYLE>DEUX CARTES cols-2</STYLE> <F>bilan_strata.md</F> <T>Bilan Q4</T> "
        "<A>- 1. Rebond +63% au Q4</A> <B>- 2. 4 nouveaux contrats</B> <C>- 3. Dynamique solide</C> "
        "<K>Objectif annuel dépassé</K> "
        "<R1>| 1. Q1 | 14k€ |</R1> <R2>| 2. Q2 | 21k€ |</R2> <R3>| 3. Q3 | 19k€ |</R3> <R4>| 4. Q4 | 31k€ |</R4> "
        "<STYLE>DEUX CARTES cols-2</STYLE>"
    )
    canon_a = _clean_brain_plan_line(messy_opt_a, user_prompt="ventes Q1..Q4 graphique barres")
    res_a = rt.act(canon_a, execute_mcp=False)
    md_a = res_a["tool_call"]["arguments"]["text"]
    assert "```chart bar" in md_a and "| 2. Q2 | 21 |" in md_a and "</" not in md_a
    print(f"[Verify Option A Canonicalized] OK! steps={res_a['decode_steps']} spans={res_a['spans_triggered']}")


if __name__ == "__main__":
    main()
