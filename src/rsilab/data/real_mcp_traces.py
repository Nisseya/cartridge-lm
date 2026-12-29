"""Multi-Domain Training Episode Generator for the 4 Real Local MCPs (`dwa`, `typst`, `sql`, `git`).

Strictly decontaminated against `data/eval_60tasks_multimcp.json`:
  - Uses completely disjoint filenames, domains, numbers, companies, formulas, and git scenarios
    so evaluating on the 60-task benchmark measures genuine generalization & copy-pointer fidelity!
  - Produces canonical JSON tool calls `{"tool": "...", "arguments": {...}}` that execute directly
    against our 4 live `MCPStdioClient` servers.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from rsilab.data.spec_hiding import SpecHidingEpisode
from rsilab.mcps.dwa_helper import DWA_SKILL_MD_PATH
from rsilab.mcps.git_mcp import GIT_SKILL_MD
from rsilab.mcps.sql_mcp import SQL_SKILL_MD
from rsilab.mcps.typst_mcp import TYPST_SKILL_MD


def load_real_mcp_specs() -> dict[str, str]:
    dwa_spec = (
        DWA_SKILL_MD_PATH.read_text(encoding="utf-8")[:1600]
        if DWA_SKILL_MD_PATH.exists()
        else "DWA Slides MCP: create_deck(path, text), export_deck(path), create_theme(name, primary, secondary, install=false)."
    )
    return {
        "dwa": dwa_spec,
        "typst": TYPST_SKILL_MD,
        "sql": SQL_SKILL_MD,
        "git": GIT_SKILL_MD,
    }


def _dwa_train_episode(rng: random.Random, specs_map: dict[str, str]) -> SpecHidingEpisode:
    kind = rng.choice(["cols2_closing", "cols3_closing", "split_bar", "split_line", "timeline"])
    dom_pool = [
        ("logistique", "logistique_nord.md", "Chaîne Logistique", "Entrepôt Automatisé", "Flux Tendu", "coût -18%", "délai 24h", "Plafond budget : 3.2 M€"),
        ("agronomie", "agro_sols.md", "Agriculture de Précision", "Capteurs Humidité", "Irrigation Goutte", "eau -32%", "rendement +14%", "Objectif 2028 : -40% intrants"),
        ("ferroviaire", "fret_rail.md", "Fret Ferroviaire", "Corridor Nord-Sud", "Route Classique", "CO2 -85%", "capacité 1200t", "Cible modale : 22% en 2030"),
        ("aeronautique", "turbine_aero.md", "Propulsion Hybride", "Turbine SAF", "Kérosène Standard", "masse -9%", "autonomie 2800 km", "Certification visée : Q2 2029"),
        ("immobilier", "renovation_bati.md", "Rénovation Thermique", "Isolation ITE", "Pompe à Chaleur", "conso -55%", "ROI 6.5 ans", "Norme DPE B obligatoire"),
        ("maritime", "port_vert.md", "Décarbonation Portuaire", "Quai Électrifié", "Carburant E-Méthanol", "NOx -70%", "puissance 16 MW", "Zéro émission à quai 2027"),
    ]
    dom, fname, title, left_t, right_t, k1, k2, closing_rule = rng.choice(dom_pool)
    suffix = rng.randint(10, 99)
    fname = fname.replace(".md", f"_{suffix}.md")

    if kind == "cols2_closing":
        user = (
            f"Crée `{fname}` (3 slides) sur {title} ({dom}) : titre, comparatif 2 cartes "
            f"({left_t} : {k1} vs {right_t} : {k2}) avec conclusion, et slide de clôture devant afficher exactement `{closing_rule}`."
        )
        md = (
            "---\nmarp: true\ntheme: DWA\n---\n\n"
            f"<!-- _class: title -->\n\n# {title}\n\n## Synthèse {dom}\n\n---\n\n"
            "<!-- _class: content with-title cols-2 cards cards-header with-takeaway -->\n\n"
            f"# {left_t} vs {right_t}\n\n"
            f"> ### {left_t}\n>\n> - Gain clé : {k1}\n> - Déploiement progressif\n\n"
            "<!-- -->\n\n"
            f"> ### {right_t}\n>\n> - Performance : {k2}\n> - Maîtrise opérationnelle\n\n"
            f"{left_t} et {right_t} combinent efficacité et maîtrise des coûts.\n\n---\n\n"
            f"<!-- _class: closing -->\n\n# {closing_rule}\n"
        )
        ents = [fname, k1, k2, closing_rule]
    elif kind == "cols3_closing":
        user = (
            f"Crée `{fname}` (3 slides) sur {title} : titre, 3 colonnes (Pilier A : {k1}, Pilier B : {k2}, Pilier C : Gouvernance), "
            f"et clôture rappelant exactement `{closing_rule}`."
        )
        md = (
            "---\nmarp: true\ntheme: DWA\n---\n\n"
            f"<!-- _class: title -->\n\n# {title}\n\n## 3 piliers opérationnels\n\n---\n\n"
            "<!-- _class: content with-title cols-3 cards medium -->\n\n"
            f"# Les 3 piliers — {title}\n\n"
            f"> ### Pilier A\n>\n> - {k1}\n\n<!-- -->\n\n"
            f"> ### Pilier B\n>\n> - {k2}\n\n<!-- -->\n\n"
            "> ### Pilier C\n>\n> - Suivi qualité continu\n\n---\n\n"
            f"<!-- _class: closing -->\n\n# {closing_rule}\n"
        )
        ents = [fname, k1, k2, closing_rule]
    elif kind in ("split_bar", "split_line"):
        ctype = "bar" if kind == "split_bar" else "line"
        v1, v2, v3, v4 = rng.randint(10, 40), rng.randint(41, 80), rng.randint(20, 60), rng.randint(70, 120)
        user = (
            f"Crée `{fname}` (2 slides) sur {title} avec graphique `{ctype}` : "
            f"A={v1}, B={v2}, C={v3}, D={v4}. Graphique à gauche, analyse à droite, bandeau conclusion."
        )
        md = (
            "---\nmarp: true\ntheme: DWA\n---\n\n"
            f"<!-- _class: title -->\n\n# {title}\n\n## Indicateurs clés\n\n---\n\n"
            "<!-- _class: content with-title split-65 cards with-takeaway medium -->\n\n"
            f"# Comparatif {title}\n\n"
            f"```chart {ctype}\n| Cat | Valeur |\n| --- | ---: |\n| A | {v1} |\n| B | {v2} |\n| C | {v3} |\n| D | {v4} |\n```\n\n"
            f"> ### Analyse\n>\n> - Pic observé sur **D ({v4})**\n> - Base de référence **A ({v1})**\n> - Écart B/C : {v2} vs {v3}\n\n"
            f"La trajectoire confirme l'avantage de D ({v4}) pour {title}.\n"
        )
        ents = [fname, str(v1), str(v2), str(v3), str(v4)]
    else:
        user = f"Crée `{fname}` (2 slides) sur {title} : titre + frise 3 jalons (M1 Cadrage, M2 Pilote {k1}, M3 Généralisation {k2}) avec conclusion."
        md = (
            "---\nmarp: true\ntheme: DWA\n---\n\n"
            f"<!-- _class: title -->\n\n# {title}\n\n## Feuille de route\n\n---\n\n"
            "<!-- _class: content with-title timeline cols-3 with-takeaway -->\n\n"
            f"# Jalons {title}\n\n"
            f"1. **M1 — Cadrage**\n   Spécifications initiales\n"
            f"2. **M2 — Pilote**\n   Cible {k1}\n"
            f"3. **M3 — Déploiement**\n   Résultat {k2}\n\n"
            f"Trois étapes maîtrisées pour livrer {title}.\n"
        )
        ents = [fname, k1, k2]

    call = json.dumps({"tool": "create_deck", "arguments": {"path": fname, "text": md}}, ensure_ascii=False)
    order = ["dwa", "typst", "sql", "git"]
    return SpecHidingEpisode(user, [specs_map[k] for k in order], 1, call, ents, "dwa")


def _typst_train_episode(rng: random.Random, specs_map: dict[str, str], extra_rule: str = "") -> SpecHidingEpisode:
    pool = [
        ("entropie", "entropie.typ", "Entropie de Shannon", "H(X) = - sum_(i=1)^n p_i log_2(p_i)", "bits", "0.5", "1.0"),
        ("gauss", "loi_normale.typ", "Densité Normale", "f(x) = frac(1, sigma sqrt(2 pi)) exp(- frac((x - mu)^2, 2 sigma^2))", "sigma", "1.0", "2.5"),
        ("cinematique", "energie_cin.typ", "Énergie Mécanique", "E_c = frac(1, 2) m v^2", "Joules", "12.5", "45.0"),
        ("amortissement", "mensualite.typ", "Annuité Constante", "A = C frac(r, 1 - (1 + r)^(-n))", "euros", "4.2%", "1200"),
        ("attention", "scaled_dot.typ", "Scaled Dot-Product", "op(\"Attn\")(Q, K, V) = op(\"softmax\")(frac(Q K^top, sqrt(d_k))) V", "d_k", "64", "128"),
        ("coulomb", "coulomb.typ", "Loi de Coulomb", "F = k_e frac(q_1 q_2, r^2)", "Newtons", "8.99", "0.05"),
    ]
    key, fname, title, eq, unit, n1, n2 = rng.choice(pool)
    fname = fname.replace(".typ", f"_{rng.randint(10,99)}.typ")
    user = (
        f"Crée et compile `{fname}` en Typst pur (zéro LaTeX) : titre `{title}`, "
        f"formule `{eq}`, et un tableau comparant `{n1}` et `{n2}` ({unit})."
    )
    if extra_rule:
        user += f" {extra_rule}"
    header = '#set page(paper: "a4", margin: 1.5cm, numbering: "1")\n#set text(size: 10pt)\n' if extra_rule else '#set page(paper: "a4", margin: 2cm)\n#set text(size: 10pt)\n'
    footer = '\n#text(fill: navy)[*Document vérifié v2*]\n' if extra_rule else ""
    src = (
        f"{header}\n"
        f"= {title}\n\n"
        f"$ {eq} $\n\n"
        f"#table(columns: (1fr, auto, auto), table.header[*Cas*][*Valeur*][*Unité*], [Ref A], [{n1}], [{unit}], [Ref B], [{n2}], [{unit}])\n"
        f"{footer}"
    )
    call = json.dumps({"tool": "create_typst", "arguments": {"path": fname, "content": src, "compile": True}}, ensure_ascii=False)
    order = ["dwa", "typst", "sql", "git"]
    return SpecHidingEpisode(user, [specs_map[k] for k in order], 2, call, [fname, n1, n2], "typst")


def _sql_train_episode(rng: random.Random, specs_map: dict[str, str]) -> SpecHidingEpisode:
    # Disjoint synthetic queries on the same SQLite dialect (tables/columns varied so model learns SQL structure + schema grounding!)
    templates = [
        ("saas_metrics.db", "Liste les clients français (`country='FR'`) triés par nom dans `saas_metrics.db`.",
         "SELECT company, segment FROM customers WHERE country='FR' ORDER BY company ASC;", ["FR", "customers"]),
        ("saas_metrics.db", "Calcule le MRR moyen par plan d'abonnement dans `saas_metrics.db` (arrondi à 2 décimales).",
         "SELECT plan, ROUND(AVG(mrr_eur), 2) AS avg_mrr FROM subscriptions GROUP BY plan ORDER BY avg_mrr DESC;", ["subscriptions", "mrr_eur"]),
        ("saas_metrics.db", "Trouve le temps moyen de résolution des tickets par priorité dans `saas_metrics.db`.",
         "SELECT priority, ROUND(AVG(resolution_hours), 2) AS avg_h FROM support_tickets GROUP BY priority ORDER BY priority ASC;", ["support_tickets", "resolution_hours"]),
        ("clinical_trials.db", "Somme le nombre total de patients enrôlés par essai dans `clinical_trials.db`.",
         "SELECT trial_id, SUM(enrolled) AS total_patients FROM cohorts GROUP BY trial_id ORDER BY total_patients DESC;", ["cohorts", "enrolled"]),
        ("clinical_trials.db", "Liste les essais de phase >= 2 avec leur maladie cible dans `clinical_trials.db`.",
         "SELECT trial_id, therapy, target_disease FROM trials WHERE phase >= 2 ORDER BY phase DESC;", ["trials", "phase"]),
        ("euro_grid.db", "Calcule la production totale 2025 en TWh pour chaque pays dans `euro_grid.db`.",
         "SELECT country, ROUND(SUM(twh), 2) AS total_twh FROM generation_2025 GROUP BY country ORDER BY total_twh DESC;", ["generation_2025", "twh"]),
        ("euro_grid.db", "Liste les sources d'énergie pilotables (`dispatchable=1`) triées par émissions gCO2/kWh croissantes dans `euro_grid.db`.",
         "SELECT label, gco2_per_kwh FROM sources WHERE dispatchable=1 ORDER BY gco2_per_kwh ASC;", ["sources", "gco2_per_kwh"]),
    ]
    db, user, sql, ents = rng.choice(templates)
    call = json.dumps({"tool": "run_query", "arguments": {"db": db, "sql": sql}}, ensure_ascii=False)
    order = ["dwa", "typst", "sql", "git"]
    return SpecHidingEpisode(user, [specs_map[k] for k in order], 3, call, [db] + ents, "sql")


def _git_train_episode(rng: random.Random, specs_map: dict[str, str]) -> SpecHidingEpisode:
    kind = rng.choice(["branch", "commit", "patch", "write"])
    if kind == "branch":
        bname = rng.choice(["feat/metrics", "fix/parser", "ops/ci-cache", "docs/architecture", "data/exports"])
        user = f"Crée et bascule sur la branche Git `{bname}` dans le dépôt."
        call = json.dumps({"tool": "git_branch", "arguments": {"repo": ".", "action": "create_checkout", "name": bname}}, ensure_ascii=False)
        ents = [bname]
    elif kind == "commit":
        fname = rng.choice(["src/utils.py", "docs/guide.md", "config/settings.yaml", "reports/q1.md"])
        msg = rng.choice(["feat: add helper", "docs: update guide", "chore: tune config", "docs: add q1 report"])
        user = f"Committe uniquement le fichier `{fname}` avec le message `{msg}` sans inclure les fichiers temporaires."
        call = json.dumps({"tool": "git_commit", "arguments": {"repo": ".", "files": [fname], "message": msg}}, ensure_ascii=False)
        ents = [fname, msg]
    elif kind == "patch":
        fname = rng.choice(["src/math_ops.py", "src/billing.py", "src/router.py"])
        old = rng.choice(["return a + b", "TIMEOUT = 10", "LIMIT = 50"])
        new = rng.choice(["return a - b", "TIMEOUT = 30", "LIMIT = 100"])
        user = f"Dans `{fname}`, remplace `{old}` par `{new}`."
        call = json.dumps({"tool": "patch_repo_file", "arguments": {"repo": ".", "path": fname, "search": old, "replace": new}}, ensure_ascii=False)
        ents = [fname, old, new]
    else:
        fname = rng.choice(["docs/policy_a.md", "src/ping.py", "notes/audit.md"])
        body = rng.choice(["def ping() -> str: return 'pong'\n", "# Audit\n\nDélai max : 48h.\n", "# Policy\n\nSeuil : 5 M€.\n"])
        user = f"Écris le fichier `{fname}` dans le repo avec le contenu `{body.strip()}`."
        call = json.dumps({"tool": "write_repo_file", "arguments": {"repo": ".", "path": fname, "content": body}}, ensure_ascii=False)
        ents = [fname]

    order = ["dwa", "typst", "sql", "git"]
    return SpecHidingEpisode(user, [specs_map[k] for k in order], 4, call, ents, "git")


def build_real_mcp_train_episodes(mcp_name: str, n: int = 120, seed: int = 100, extra_rule: str = "") -> list[SpecHidingEpisode]:
    rng = random.Random(seed)
    specs_map = load_real_mcp_specs()
    out: list[SpecHidingEpisode] = []
    for _ in range(n):
        if mcp_name == "dwa":
            out.append(_dwa_train_episode(rng, specs_map))
        elif mcp_name == "typst":
            out.append(_typst_train_episode(rng, specs_map, extra_rule=extra_rule))
        elif mcp_name == "sql":
            out.append(_sql_train_episode(rng, specs_map))
        elif mcp_name == "git":
            out.append(_git_train_episode(rng, specs_map))
        else:
            raise ValueError(f"Unknown mcp_name: {mcp_name}")
    return out
