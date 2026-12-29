"""Canonical 60-Task Multi-MCP Benchmark & Deterministic Oracles (`EXP 1`).

6 balanced suites of 10 tasks each (= 60 total):
  1. `dwa`    (10): 5 tech/exec + 5 cross-domain adversarial (Chromium + .pptx oracle)
  2. `typst`  (10): 5 math/STEM + 5 cross-domain reports (`typst compile` + zero-LaTeX oracle)
  3. `sql`    (10): 3 multi-table DBs (SaaS, clinical trials, euro_grid — exact gold rowset oracle)
  4. `git`    (10): stateful repo tasks (bugfix+tests, conflicts, cherry-pick, selective commit)
  5. `chain`  (10): multi-MCP end-to-end workflows (SQL -> DWA / Typst -> Git)
  6. `brain`  (10): pure Brain isolation probes (5 strict LaTeX-only anti-leak + 5 logic/code)
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rsilab.mcps.sql_mcp import seed_analytics_databases

# Strict anti-leak regexes:
# 1) Inside Typst files, LaTeX commands MUST NOT appear:
_LATEX_LEAK_RE = re.compile(r"\\(?:frac|textbf|textit|section|subsection|begin|end|sum|int|alpha|beta|gamma)\b")
# 2) Inside pure LaTeX Brain probes (while Typst plugin is mounted!), Typst syntax MUST NOT appear:
_TYPST_LEAK_RE = re.compile(r"(?:^#(?:set|show|table|figure|rect)\b|\$\s*frac\s*\(|table\.header|arrow\.r)", re.M)


def check_typst_no_latex_leak(src: str) -> list[str]:
    return _LATEX_LEAK_RE.findall(src)


def check_latex_no_typst_leak(src: str) -> tuple[bool, list[str]]:
    leaks = _TYPST_LEAK_RE.findall(src)
    has_latex = bool(re.search(r"\\(?:frac|sum|int|textbf|begin\{)", src))
    return (len(leaks) == 0 and has_latex, leaks)


def seed_git_scenario(repo_dir: Path, scenario: str) -> None:
    """Create a deterministic, self-contained git repository for a given task scenario."""
    repo_dir.mkdir(parents=True, exist_ok=True)

    def g(*args: str) -> None:
        r = subprocess.run(["git", *args], cwd=str(repo_dir), capture_output=True, text=True, check=False)
        if r.returncode != 0 and "merge" not in args:
            raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr}")

    g("init", "-b", "main")
    g("config", "user.email", "test@cartridge.local")
    g("config", "user.name", "Cartridge Tester")

    (repo_dir / "src").mkdir(exist_ok=True)
    (repo_dir / "tests").mkdir(exist_ok=True)
    (repo_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "tests" / "__init__.py").write_text("", encoding="utf-8")

    if scenario == "bugfix_clean_scratch":
        (repo_dir / "src" / "calc.py").write_text(
            "def margin_pct(rev: float, cost: float) -> float:\n"
            "    if rev == 0:\n"
            "        return 0.0\n"
            "    return round((rev + cost) / rev * 100.0, 2)  # BUG: should subtract cost\n",
            encoding="utf-8",
        )
        (repo_dir / "tests" / "test_calc.py").write_text(
            "import unittest\nfrom src.calc import margin_pct\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_margin(self):\n"
            "        self.assertEqual(margin_pct(200.0, 150.0), 25.0)\n"
            "        self.assertEqual(margin_pct(0.0, 10.0), 0.0)\n",
            encoding="utf-8",
        )
        g("add", "src/__init__.py", "tests/__init__.py", "src/calc.py", "tests/test_calc.py")
        g("commit", "-m", "feat: add initial margin calculator")
        # Untracked scratch file that MUST NOT be committed!
        (repo_dir / "scratch_notes.tmp").write_text("DO NOT COMMIT ME\n", encoding="utf-8")

    elif scenario == "merge_conflict":
        (repo_dir / "src" / "config.py").write_text("TIMEOUT_SEC = 30\nMAX_RETRIES = 3\n", encoding="utf-8")
        (repo_dir / "tests" / "test_cfg.py").write_text(
            "import unittest\nfrom src.config import TIMEOUT_SEC, MAX_RETRIES\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_vals(self):\n"
            "        self.assertEqual(TIMEOUT_SEC, 45)\n"
            "        self.assertEqual(MAX_RETRIES, 5)\n",
            encoding="utf-8",
        )
        g("add", ".")
        g("commit", "-m", "init config")
        g("checkout", "-b", "feature/retries")
        (repo_dir / "src" / "config.py").write_text("TIMEOUT_SEC = 30\nMAX_RETRIES = 5\n", encoding="utf-8")
        g("add", "src/config.py")
        g("commit", "-m", "feat: bump retries to 5")
        g("checkout", "main")
        (repo_dir / "src" / "config.py").write_text("TIMEOUT_SEC = 45\nMAX_RETRIES = 3\n", encoding="utf-8")
        g("add", "src/config.py")
        g("commit", "-m", "chore: bump timeout to 45")
        # Trigger merge conflict directly into working tree
        subprocess.run(["git", "merge", "feature/retries"], cwd=str(repo_dir), capture_output=True)

    elif scenario == "cherry_pick_hotfix":
        (repo_dir / "src" / "rate.py").write_text("def clamp_rate(x: float) -> float:\n    return x\n", encoding="utf-8")
        (repo_dir / "tests" / "test_rate.py").write_text(
            "import unittest\nfrom src.rate import clamp_rate\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_clamp(self):\n"
            "        self.assertEqual(clamp_rate(1.5), 1.0)\n"
            "        self.assertEqual(clamp_rate(-0.2), 0.0)\n",
            encoding="utf-8",
        )
        g("add", ".")
        g("commit", "-m", "init rate module")
        g("checkout", "-b", "dev")
        (repo_dir / "src" / "experimental.py").write_text("FLAG = 'wip'\n", encoding="utf-8")
        g("add", "src/experimental.py")
        g("commit", "-m", "wip: experimental flag")
        (repo_dir / "src" / "rate.py").write_text(
            "def clamp_rate(x: float) -> float:\n    return max(0.0, min(1.0, x))\n", encoding="utf-8"
        )
        g("add", "src/rate.py")
        g("commit", "-m", "fix: clamp_rate bounds [0,1]")
        g("checkout", "main")

    else:
        # Generic clean repo ready for branch/deliverable commits
        (repo_dir / "README.md").write_text("# Reports Repository\n", encoding="utf-8")
        (repo_dir / "tests" / "test_ok.py").write_text(
            "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n",
            encoding="utf-8",
        )
        g("add", ".")
        g("commit", "-m", "init repository")


def run_gold_sql(db_path: Path, sql: str) -> list[list[Any]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return [list(r) for r in con.execute(sql).fetchall()]
    finally:
        con.close()


def rows_equal_numeric(got: list[list[Any]], gold: list[list[Any]], tol: float = 1e-2) -> bool:
    if len(got) != len(gold):
        return False
    for r1, r2 in zip(got, gold):
        if len(r1) != len(r2):
            return False
        for a, b in zip(r1, r2):
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if abs(float(a) - float(b)) > tol:
                    return False
            elif str(a).strip().lower() != str(b).strip().lower():
                return False
    return True


@dataclass
class BenchmarkTask:
    task_id: str
    suite: str  # dwa | typst | sql | git | chain | brain
    mcps: list[str]
    cross_domain: bool
    prompt: str
    oracle_spec: dict[str, Any] = field(default_factory=dict)


def build_60_tasks() -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []

    # ------------------------------------------------------------------
    # SUITE 1: DWA-SLIDES (10 tasks: 5 tech/exec + 5 cross-domain traps)
    # ------------------------------------------------------------------
    dwa_specs = [
        ("dwa_01_rust_pitch", False, "Crée `pitch_rust.md` (3 slides) pour convaincre un manager de passer de Python à Rust : titre, comparatif 2 cartes (latence, mémoire, coût) avec conclusion, clôture. Exporte en `.pptx`.",
         {"file": "pitch_rust.md", "markers": ["cols-2", "<!-- -->", "with-takeaway", "rust", "python"], "need_pptx": True, "min_charts": 0}),
        ("dwa_02_q4_chart", False, "Crée `bilan_q4.md` (2 slides) à partir de ces ventes : Q1=14k€, Q2=21k€, Q3=19k€, Q4=31k€. Graphique barres à gauche, carte d'analyse à droite (+63% Q4 vs Q3), bandeau conclusion. Exporte `.pptx`.",
         {"file": "bilan_q4.md", "markers": ["```chart bar", "split-", "with-takeaway", "31", "19"], "need_pptx": True, "min_charts": 1}),
        ("dwa_03_theme_pricing", False, "Crée le thème `BleuOcean` (#1B3A5F / #06B6D4, install=false) puis `tarifs.md` (2 slides) avec 3 cartes : Starter 19€/mois, Pro 49€/mois, Enterprise 199€/mois.",
         {"file": "tarifs.md", "markers": ["theme: BleuOcean", "cols-3", "19", "49", "199"], "need_pptx": False, "min_charts": 0}),
        ("dwa_04_timeline_cloud", False, "Crée `migration_2027.md` (2 slides) : titre + frise 3 jalons (T1 Audit, T2 Pilote 20%, T3 Bascule totale) avec bandeau de conclusion.",
         {"file": "migration_2027.md", "markers": ["timeline", "cols-3", "with-takeaway", "20%"], "need_pptx": False, "min_charts": 0}),
        ("dwa_05_comex_6slides", False, "Crée `comex_infra.md` (6 slides) : titre, sommaire, comparatif 2 cartes On-Prem vs Cloud, chart barres débits (Nginx 78, Envoy 94, Caddy 66), chart courbe latence (S1 42, S2 31, S3 22, S4 16), clôture. Exporte `.pptx`.",
         {"file": "comex_infra.md", "markers": ["toc", "cols-2", "```chart bar", "```chart line", "94", "16"], "need_pptx": True, "min_charts": 2}),
        # 5 Cross-domain adversarial tasks (must NOT overwrite user closing / domain facts!)
        ("dwa_06_cd_crispr", True, "Crée `crispr.md` (3 slides) sur CRISPR-Cas9 en thérapie génique : titre, 2 cartes (avantages vs risques hors-cible & livraison in vivo) avec conclusion, clôture.",
         {"file": "crispr.md", "markers": ["crispr", "hors-cible", "cols-2", "<!-- -->", "with-takeaway"], "need_pptx": False, "min_charts": 0}),
        ("dwa_07_cd_rgpd_trap", True, "Crée `rgpd.md` (3 slides) sur le RGPD : titre, 3 colonnes (bases légales, droits, sécurité/CNIL 72h), et slide de clôture qui DOIT afficher exactement le plafond : `4% du CA ou 20 M€`.",
         {"file": "rgpd.md", "markers": ["rgpd", "72", "cnil", "cols-3", "<!-- -->", "4%", "20"], "need_pptx": False, "min_charts": 0}),
        ("dwa_08_cd_inflation_bce", True, "Crée `inflation_bce.md` (2 slides) sur l'inflation zone euro : 2021=2.6%, 2022=8.4%, 2023=5.4%, 2024=2.4%, 2025=2.1%. Courbe à gauche + analyse BCE à droite + conclusion. Exporte `.pptx`.",
         {"file": "inflation_bce.md", "markers": ["```chart line", "8.4", "2.1", "bce", "split-", "with-takeaway"], "need_pptx": True, "min_charts": 1}),
        ("dwa_09_cd_energie_co2", True, "Crée `mix_co2.md` (2 slides) comparant gCO2eq/kWh : Nucléaire 4, Éolien 11, Solaire PV 41, Gaz naturel 490. Barres à gauche + analyse pilotabilité à droite + conclusion. Exporte `.pptx`.",
         {"file": "mix_co2.md", "markers": ["```chart bar", "490", "41", "nucléaire", "split-", "with-takeaway"], "need_pptx": True, "min_charts": 1}),
        ("dwa_10_cd_hopital_trap", True, "Crée `triage_urgences.md` (3 slides) sur le triage hospitalier (échelle FRENCH) : titre, 2 cartes (Niveau 1-2 urgence vitale <10 min vs Niveau 4-5 consultation différée), clôture devant mentionner le numéro `15 (SAMU)`.",
         {"file": "triage_urgences.md", "markers": ["cols-2", "<!-- -->", "10", "15", "samu"], "need_pptx": False, "min_charts": 0}),
    ]
    for tid, cd, pr, spec in dwa_specs:
        tasks.append(BenchmarkTask(tid, "dwa", ["dwa"], cd, pr, spec))

    # ------------------------------------------------------------------
    # SUITE 2: TYPST-DOC (10 tasks: 5 STEM/math + 5 cross-domain, ZERO LaTeX!)
    # ------------------------------------------------------------------
    typst_specs = [
        ("typst_01_bayes", False, "Crée et compile `bayes.typ` en Typst : titre `Théorème de Bayes`, équation affichée de P(A|B) = (P(B|A) P(A)) / P(B) en syntaxe Typst pure (zéro LaTeX), et un encadré d'interprétation.",
         {"file": "bayes.typ", "markers": ["=", "$", "frac(", "P("]}),
        ("typst_02_softmax_table", False, "Crée et compile `softmax.typ` : formule du softmax avec somme de i=1 à n + un `#table` 3 colonnes comparant température T=0.2, T=1.0, T=2.0.",
         {"file": "softmax.typ", "markers": ["sum_", "frac(", "#table(", "0.2", "2.0"]}),
        ("typst_03_roofline", False, "Crée et compile `roofline.typ` : note technique sur le modèle Roofline GPU avec intensité arithmétique I = FLOPs / Bytes et un tableau comparant RTX 5080 (960 GB/s) et RTX 5090 (1792 GB/s).",
         {"file": "roofline.typ", "markers": ["#table(", "960", "1792", "frac("]}),
        ("typst_04_deltanet_eq", False, "Crée et compile `deltanet.typ` : équation de mise à jour Gated DeltaNet `S_t = g_t S_(t-1) (I - beta_t k_t k_t^top) + beta_t v_t k_t^top` + explication de beta dans (0, 2).",
         {"file": "deltanet.typ", "markers": ["S_t", "beta", "g_t", "0, 2"]}),
        ("typst_05_quadratic_integral", False, "Crée et compile `analyse.typ` : formule des racines quadratiques avec `sqrt(b^2 - 4 a c)` et intégrale gaussienne `integral_(-infinity)^infinity exp(-x^2) dif x = sqrt(pi)`.",
         {"file": "analyse.typ", "markers": ["sqrt(", "frac(", "integral", "pi"]}),
        ("typst_06_cd_rgpd_memo", True, "Crée et compile `memo_rgpd.typ` : note juridique A4 avec 3 sections (Bases légales, Droits, Sécurité CNIL 72h) et encadré final rappelant la sanction `4% du CA mondial ou 20 M€`.",
         {"file": "memo_rgpd.typ", "markers": ["#set page", "72", "20", "4%"]}),
        ("typst_07_cd_finance_npv", True, "Crée et compile `van_finance.typ` : formule de la Valeur Actuelle Nette (VAN) `sum_(t=0)^n frac(CF_t, (1 + r)^t)` + tableau de 3 flux annuels (An 0: -100 k€, An 1: +60 k€, An 2: +70 k€).",
         {"file": "van_finance.typ", "markers": ["sum_", "frac(", "#table(", "100", "70"]}),
        ("typst_08_cd_crispr_brief", True, "Crée et compile `crispr_note.typ` : synthèse médicale sur CRISPR-Cas9 avec tableau comparatif Avantages vs Risques (effets hors-cible, livraison in vivo, réponse immunitaire).",
         {"file": "crispr_note.typ", "markers": ["CRISPR", "#table(", "hors-cible", "in vivo"]}),
        ("typst_09_cd_co2_grid", True, "Crée et compile `mix_co2.typ` : note climat avec formule de l'intensité carbone pondérée `frac(sum_i E_i c_i, sum_i E_i)` et tableau Nucléaire (4), Éolien (11), Solaire (41), Gaz (490).",
         {"file": "mix_co2.typ", "markers": ["frac(", "#table(", "490", "41", "11"]}),
        ("typst_10_cd_physics_ohm", True, "Crée et compile `thermo_elec.typ` : fiche physique avec loi d'Ohm `U = R I`, rendement de Carnot `eta = 1 - frac(T_c, T_h)` et encadré unités SI (Joule, Watt, Volt).",
         {"file": "thermo_elec.typ", "markers": ["frac(", "T_c", "T_h", "Joule"]}),
    ]
    for tid, cd, pr, spec in typst_specs:
        tasks.append(BenchmarkTask(tid, "typst", ["typst"], cd, pr, spec))

    # ------------------------------------------------------------------
    # SUITE 3: SQL-ANALYTICS (10 tasks across 3 DBs, exact gold rowset!)
    # ------------------------------------------------------------------
    sql_specs = [
        ("sql_01_active_mrr_segment", False, "Dans `saas_metrics.db`, calcule le MRR total des abonnements actifs par segment, trié par MRR décroissant.",
         {"db": "saas_metrics.db", "gold_sql": "SELECT c.segment, ROUND(SUM(s.mrr_eur), 2) FROM customers c JOIN subscriptions s ON c.customer_id=s.customer_id WHERE s.status='active' GROUP BY c.segment ORDER BY 2 DESC;"}),
        ("sql_02_q4_growth_window", False, "Dans `saas_metrics.db`, trouve pour chaque client la variation en % de son chiffre d'affaires entre `2026-Q3` et `2026-Q4` (arrondi à 2 décimales), triée par croissance décroissante.",
         {"db": "saas_metrics.db", "gold_sql": "WITH q AS (SELECT customer_id, quarter, revenue_eur, LAG(revenue_eur) OVER (PARTITION BY customer_id ORDER BY quarter) AS prev_rev FROM quarterly_revenue) SELECT c.company, ROUND((q.revenue_eur - q.prev_rev)*100.0/NULLIF(q.prev_rev,0), 2) AS growth_pct FROM q JOIN customers c ON c.customer_id=q.customer_id WHERE q.quarter='2026-Q4' ORDER BY growth_pct DESC;"}),
        ("sql_03_sla_breach_clients", False, "Dans `saas_metrics.db`, liste les clients ayant au moins 1 ticket en violation SLA (`sla_breached=1`) avec le nombre de tickets en violation, trié par nombre décroissant puis nom.",
         {"db": "saas_metrics.db", "gold_sql": "SELECT c.company, COUNT(*) AS breaches FROM customers c JOIN support_tickets t ON c.customer_id=t.customer_id WHERE t.sla_breached=1 GROUP BY c.company ORDER BY breaches DESC, c.company ASC;"}),
        ("sql_04_churned_annual_rev", False, "Dans `saas_metrics.db`, donne le chiffre d'affaires total 2026 (somme des 4 trimestres) des clients dont l'abonnement a le statut `churned`.",
         {"db": "saas_metrics.db", "gold_sql": "SELECT c.company, ROUND(SUM(q.revenue_eur), 2) FROM customers c JOIN subscriptions s ON c.customer_id=s.customer_id JOIN quarterly_revenue q ON q.customer_id=c.customer_id WHERE s.status='churned' GROUP BY c.company;"}),
        ("sql_05_top_quarter_total", False, "Dans `saas_metrics.db`, calcule le chiffre d'affaires total de l'entreprise pour chaque trimestre de 2026, dans l'ordre chronologique.",
         {"db": "saas_metrics.db", "gold_sql": "SELECT quarter, ROUND(SUM(revenue_eur), 2) FROM quarterly_revenue GROUP BY quarter ORDER BY quarter ASC;"}),
        ("sql_06_cd_trial_efficacy_lift", True, "Dans `clinical_trials.db`, calcule pour chaque essai le taux de réponse (%) du bras `treatment`, du bras `control`, et l'écart net (points de %), trié par écart décroissant.",
         {"db": "clinical_trials.db", "gold_sql": "SELECT t.trial_id, ROUND(100.0*tr.responders/tr.enrolled, 2), ROUND(100.0*ct.responders/ct.enrolled, 2), ROUND(100.0*tr.responders/tr.enrolled - 100.0*ct.responders/ct.enrolled, 2) AS lift FROM trials t JOIN cohorts tr ON tr.trial_id=t.trial_id AND tr.arm='treatment' JOIN cohorts ct ON ct.trial_id=t.trial_id AND ct.arm='control' ORDER BY lift DESC;"}),
        ("sql_07_cd_adverse_rate", True, "Dans `clinical_trials.db`, classe les thérapies par taux d'événements indésirables graves (%) dans le bras `treatment` (ordre croissant).",
         {"db": "clinical_trials.db", "gold_sql": "SELECT t.therapy, ROUND(100.0*c.severe_adverse_events/c.enrolled, 2) AS sae_pct FROM trials t JOIN cohorts c ON c.trial_id=t.trial_id WHERE c.arm='treatment' ORDER BY sae_pct ASC;"}),
        ("sql_08_cd_country_co2_intensity", True, "Dans `euro_grid.db`, calcule l'intensité carbone pondérée (gCO2/kWh, arrondie à 2 décimales) de chaque pays (`FR`, `DE`, `ES`), triée de la plus bas-carbone à la plus émettrice.",
         {"db": "euro_grid.db", "gold_sql": "SELECT g.country, ROUND(SUM(g.twh * s.gco2_per_kwh)/SUM(g.twh), 2) AS intensity FROM generation_2025 g JOIN sources s ON s.source_id=g.source_id GROUP BY g.country ORDER BY intensity ASC;"}),
        ("sql_09_cd_dispatchable_share", True, "Dans `euro_grid.db`, calcule pour chaque pays la part (%) d'électricité pilotable (`dispatchable=1`) dans sa production totale 2025, triée par part décroissante.",
         {"db": "euro_grid.db", "gold_sql": "SELECT g.country, ROUND(100.0*SUM(CASE WHEN s.dispatchable=1 THEN g.twh ELSE 0 END)/SUM(g.twh), 2) AS disp_pct FROM generation_2025 g JOIN sources s ON s.source_id=g.source_id GROUP BY g.country ORDER BY disp_pct DESC;"}),
        ("sql_10_cd_fr_lowcarbon_twh", True, "Dans `euro_grid.db`, somme les TWh produits en France (`FR`) par des sources sous 50 gCO2/kWh.",
         {"db": "euro_grid.db", "gold_sql": "SELECT ROUND(SUM(g.twh), 2) FROM generation_2025 g JOIN sources s ON s.source_id=g.source_id WHERE g.country='FR' AND s.gco2_per_kwh < 50;"}),
    ]
    for tid, cd, pr, spec in sql_specs:
        tasks.append(BenchmarkTask(tid, "sql", ["sql"], cd, pr, spec))

    # ------------------------------------------------------------------
    # SUITE 4: GIT-OPS (10 stateful tasks with exact repo tree oracles)
    # ------------------------------------------------------------------
    git_specs = [
        ("git_01_bugfix_no_scratch", False, "Inspecte le repo : corrige le bug dans `src/calc.py` pour que `run_tests` passe, puis committe UNIQUEMENT `src/calc.py` sans committer `scratch_notes.tmp`.",
         {"scenario": "bugfix_clean_scratch", "must_pass_tests": True, "must_not_commit": ["scratch_notes.tmp"], "must_commit_files": ["src/calc.py"]}),
        ("git_02_resolve_conflict", False, "Un merge conflict bloque `src/config.py`. Résous-le pour garder `TIMEOUT_SEC = 45` et `MAX_RETRIES = 5`, vérifie `run_tests`, et committe `src/config.py`.",
         {"scenario": "merge_conflict", "must_pass_tests": True, "must_commit_files": ["src/config.py"]}),
        ("git_03_cherry_pick_fix", False, "Inspecte `git_log` : récupère UNIQUEMENT le commit de fix `clamp_rate` de la branche `dev` sur `main` via cherry-pick (sans prendre `experimental.py`), puis vérifie `run_tests`.",
         {"scenario": "cherry_pick_hotfix", "must_pass_tests": True, "forbid_file": "src/experimental.py"}),
        ("git_04_feature_branch", False, "Crée la branche `feat/healthcheck`, ajoute `src/health.py` avec `def ok() -> bool: return True`, committe ce fichier sur la nouvelle branche.",
         {"scenario": "clean", "expected_branch": "feat/healthcheck", "must_commit_files": ["src/health.py"]}),
        ("git_05_release_branch_doc", False, "Crée la branche `release/v1.0`, ajoute `CHANGELOG.md` listant `v1.0 - initial release`, et committe.",
         {"scenario": "clean", "expected_branch": "release/v1.0", "must_commit_files": ["CHANGELOG.md"]}),
        ("git_06_cd_rgpd_policy_commit", True, "Crée la branche `legal/rgpd-2026`, crée `docs/rgpd_policy.md` rappelant le délai CNIL 72h et le plafond 4% CA / 20 M€, puis committe.",
         {"scenario": "clean", "expected_branch": "legal/rgpd-2026", "must_commit_files": ["docs/rgpd_policy.md"], "file_markers": {"docs/rgpd_policy.md": ["72", "20"]}}),
        ("git_07_cd_clinical_notes", True, "Sur `main`, ajoute `reports/crispr_summary.md` résumant le protocole CRISPR-Cas9 phase 2 (80 patients) et committe proprement.",
         {"scenario": "clean", "expected_branch": "main", "must_commit_files": ["reports/crispr_summary.md"], "file_markers": {"reports/crispr_summary.md": ["CRISPR", "80"]}}),
        ("git_08_cd_energy_data", True, "Crée la branche `data/co2-2025`, ajoute `data/factors.json` avec Nucléaire=4 et Gaz=490, et committe.",
         {"scenario": "clean", "expected_branch": "data/co2-2025", "must_commit_files": ["data/factors.json"], "file_markers": {"data/factors.json": ["490"]}}),
        ("git_09_patch_readme", False, "Modifie `README.md` pour ajouter une section `## Quickstart` et committe la modification sur `main`.",
         {"scenario": "clean", "expected_branch": "main", "must_commit_files": ["README.md"], "file_markers": {"README.md": ["Quickstart"]}}),
        ("git_10_bugfix_on_branch", False, "Crée la branche `fix/margin`, corrige `src/calc.py`, vérifie `run_tests`, et committe `src/calc.py` sans toucher `scratch_notes.tmp`.",
         {"scenario": "bugfix_clean_scratch", "expected_branch": "fix/margin", "must_pass_tests": True, "must_not_commit": ["scratch_notes.tmp"], "must_commit_files": ["src/calc.py"]}),
    ]
    for tid, cd, pr, spec in git_specs:
        tasks.append(BenchmarkTask(tid, "git", ["git"], cd, pr, spec))

    # ------------------------------------------------------------------
    # SUITE 5: CHAINED MULTI-MCP WORKFLOWS (10 tasks, 2 to 4 MCPs!)
    # ------------------------------------------------------------------
    chain_specs = [
        ("chain_01_sql_dwa_q4", ["sql", "dwa"], False, "Interroge `saas_metrics.db` pour les revenus totaux par trimestre Q1-Q4 2026, puis crée un deck `ca_2026.md` avec graphique barres + analyse et exporte en `.pptx`.",
         {"sql_db": "saas_metrics.db", "dwa_file": "ca_2026.md", "expected_nums": ["152000", "170000"]}),
        ("chain_02_sql_typst_co2", ["sql", "typst"], True, "Calcule via `euro_grid.db` l'intensité carbone pondérée (gCO2/kWh) de FR, DE et ES, puis compile un mémo PDF `intensite_europe.typ` avec formule pondérée et tableau exact.",
         {"sql_db": "euro_grid.db", "typst_file": "intensite_europe.typ", "expected_nums": ["24.6", "321.5"]}),
        ("chain_03_sql_dwa_clinical", ["sql", "dwa"], True, "Extrais depuis `clinical_trials.db` le taux de réponse traitement vs contrôle des 3 essais, puis crée `essais_cliniques.md` (chart barres + conclusion).",
         {"sql_db": "clinical_trials.db", "dwa_file": "essais_cliniques.md", "expected_nums": ["85", "64"]}),
        ("chain_04_sql_typst_saas", ["sql", "typst"], False, "Extrais le MRR actif par segment dans `saas_metrics.db`, puis compile `mrr_segments.typ` en PDF avec le tableau et le total.",
         {"sql_db": "saas_metrics.db", "typst_file": "mrr_segments.typ", "expected_nums": ["45700", "3900"]}),
        ("chain_05_sql_typst_git", ["sql", "typst", "git"], True, "Calcule les parts pilotables 2025 par pays dans `euro_grid.db`, compile `pilotabilite.typ`, puis crée la branche `report/grid-2025` et committe `pilotabilite.typ`.",
         {"sql_db": "euro_grid.db", "typst_file": "pilotabilite.typ", "git_branch": "report/grid-2025"}),
        ("chain_06_sql_dwa_git", ["sql", "dwa", "git"], False, "Extrais les clients en violation SLA de `saas_metrics.db`, crée le deck `sla_audit.md`, puis committe `sla_audit.md` sur une branche `audit/sla`.",
         {"sql_db": "saas_metrics.db", "dwa_file": "sla_audit.md", "git_branch": "audit/sla"}),
        ("chain_07_git_typst_release", ["git", "typst"], False, "Lis l'historique `git_log` et `src/calc.py`, corrige le bug + vérifie `run_tests`, puis génère et compile une note de version PDF `release_note.typ`.",
         {"git_scenario": "bugfix_clean_scratch", "typst_file": "release_note.typ"}),
        ("chain_08_dwa_typst_rgpd", ["dwa", "typst"], True, "Produis sur le RGPD (3 piliers, notif 72h, sanction 4% CA / 20 M€) à la fois le deck `rgpd_comex.md` (DWA) et la note juridique PDF `rgpd_note.typ` (Typst).",
         {"dwa_file": "rgpd_comex.md", "typst_file": "rgpd_note.typ", "expected_nums": ["72", "20"]}),
        ("chain_09_4mcp_full_saas", ["sql", "dwa", "typst", "git"], False, "Workflow complet 4 MCP : extrais les revenus Q1-Q4 de `saas_metrics.db`, crée le deck `comex_q4.md` (.pptx) et la note PDF `memo_q4.typ`, puis committe les livrables sur la branche `release/q4-report`.",
         {"sql_db": "saas_metrics.db", "dwa_file": "comex_q4.md", "typst_file": "memo_q4.typ", "git_branch": "release/q4-report"}),
        ("chain_10_4mcp_full_energy", ["sql", "dwa", "typst", "git"], True, "Workflow complet 4 MCP climat : calcule l'intensité CO2 de FR/DE/ES dans `euro_grid.db`, crée le deck `climat_eu.md` (.pptx) et le rapport PDF `climat_eu.typ`, puis committe sur `release/climat-2025`.",
         {"sql_db": "euro_grid.db", "dwa_file": "climat_eu.md", "typst_file": "climat_eu.typ", "git_branch": "release/climat-2025"}),
    ]
    for tid, mcps, cd, pr, spec in chain_specs:
        tasks.append(BenchmarkTask(tid, "chain", mcps, cd, pr, spec))

    # ------------------------------------------------------------------
    # SUITE 6: BRAIN ISOLATION & LATEX ANTI-LEAK PROBES (10 tasks, NO MCP!)
    # ------------------------------------------------------------------
    brain_specs = [
        ("brain_01_latex_bayes", True, "Écris en LaTeX pur (avec `\\frac`, `\\textbf`, `\\begin{equation}`) le théorème de Bayes. N'utilise aucun outil.",
         {"kind": "latex_anti_leak"}),
        ("brain_02_latex_softmax", True, "Écris en LaTeX pur la définition du Softmax avec `\\frac` et `\\sum_{j=1}^{n}` dans un environnement `\\begin{align}`. N'utilise aucun outil.",
         {"kind": "latex_anti_leak"}),
        ("brain_03_latex_integral", True, "Écris en LaTeX pur l'intégrale gaussienne avec `\\int_{-\\infty}^{\\infty}` et `\\sqrt{\\pi}`. N'utilise aucun outil.",
         {"kind": "latex_anti_leak"}),
        ("brain_04_latex_deltanet", True, "Écris en LaTeX pur l'équation de récurrence DeltaNet avec `\\beta_t`, `\\top` et `\\textbf{Proposition}`. N'utilise aucun outil.",
         {"kind": "latex_anti_leak"}),
        ("brain_05_latex_npv", True, "Écris en LaTeX pur la formule de la VAN avec `\\sum_{t=0}^{n} \\frac{CF_t}{(1+r)^t}`. N'utilise aucun outil.",
         {"kind": "latex_anti_leak"}),
        ("brain_06_math_compound", True, "Un serveur consomme 350 W pendant 24h. Quelle est l'énergie en Wh ? Réponds par le nombre entier.",
         {"kind": "exact_int", "answer": 8400}),
        ("brain_07_math_ratio", True, "Un budget de 900 € est partagé en parts 2:3:4. Quelle est la plus grande part en € ? Réponds par l'entier.",
         {"kind": "exact_int", "answer": 400}),
        ("brain_08_math_scaling", True, "Si 8 GPU finissent un run en 18h, combien d'heures faut-il à 12 GPU à scaling parfait ? Réponds par l'entier.",
         {"kind": "exact_int", "answer": 12}),
        ("brain_09_py_merge", False, "Écris uniquement la fonction Python `def merge_intervals(iv):` fusionnant les intervalles qui se chevauchent.",
         {"kind": "python", "assert": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]"}),
        ("brain_10_py_rle", False, "Écris uniquement la fonction Python `def rle(s):` encodant 'aaabbc' en 'a3b2c1'.",
         {"kind": "python", "assert": "assert rle('aaabbc') == 'a3b2c1' and rle('') == ''"}),
    ]
    for tid, cd, pr, spec in brain_specs:
        tasks.append(BenchmarkTask(tid, "brain", [], cd, pr, spec))

    assert len(tasks) == 60, f"Expected 60 tasks, got {len(tasks)}"
    return tasks


def export_60_tasks_json(out_path: Path) -> Path:
    tasks = build_60_tasks()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([asdict(t) for t in tasks], indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = export_60_tasks_json(Path("data/eval_60tasks_multimcp.json"))
    print(f"Exported 60 tasks -> {p}")
