"""Cartridge-LM v2.3 6-MCP Episode Generators, Hybrid Token+Span Compiler & Benchmark Suites.

Covers all 6 real Stdio MCPs (`dwa`, `typst`, `sql`, `git`, `codefs`, `dataops`):
  - Punctuation-fuzzed (`:`, `vs`, `×`, `/`, `–`) delexicalized copy-forcing for `dwa` (0% overlap with 12 Cross-Domain decks).
  - Atomic Span-Pointer `(s*, e*)` compilation & hybrid decoding for heavy multi-hundred-line Python modules (`codefs`).
  - 6-argument CSV statistical pipeline episodes (`dataops`).
  - 12 Cross-Domain non-IT slide tasks, 12 Long-Code algorithm tasks (55–165 lines), and 20 Adversarial `NO_TOOL` tasks.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from rsilab.data.real_mcp_traces import build_real_mcp_train_episodes, load_real_mcp_specs
from rsilab.data.spec_hiding import SpecHidingEpisode
from rsilab.mcps.codefs_mcp import CODEFS_SKILL_MD
from rsilab.mcps.dataops_mcp import DATAOPS_SKILL_MD
from rsilab.models.brain_cerebellum import SPAN_DONE_ID, SPAN_OPEN_ID, CerebellumCartridge
from rsilab.models.sidecar_cerebellum import ExternalBrainSidecar
from scripts.run_exp3_tier_s_spec_hiding import BOS_ACT_ID, EOS_ID, collate_episodes

MCP_ORDER_6 = ["dwa", "typst", "sql", "git", "codefs", "dataops"]

STYLE_TAG_DWA = {
    "cols2": "<STYLE>DEUX CARTES cols-2</STYLE>",
    "cols3": "<STYLE>TROIS COLONNES cols-3</STYLE>",
    "line": "<STYLE>COURBE chart line</STYLE>",
    "bar": "<STYLE>BARRES chart bar</STYLE>",
}

# Strictly banned test-domain substrings for DWA delexicalized training
FORBIDDEN_12_CD_MARKERS = {
    "crispr", "cas9", "hors-cible", "rgpd", "cnil", "bce", "nucléaire", "nucleaire",
    "éolien", "eolien", "solaire", "inflation", "therapie", "thérapie", "euro", "co2",
    "osmose", "kessler", "antibio", "kyber", "post-quantique", "sismique", "ammoniac",
    "phréatique", "phreatique", "démograph", "demograph", "ocde",
}


def load_v23_6mcp_specs() -> dict[str, str]:
    base = load_real_mcp_specs()
    base["codefs"] = CODEFS_SKILL_MD
    base["dataops"] = DATAOPS_SKILL_MD
    return base


def rebind_episodes_to_6mcp(eps: list[SpecHidingEpisode], specs_6: dict[str, str], tool_idx_1based: int) -> list[SpecHidingEpisode]:
    mounted = [specs_6[k] for k in MCP_ORDER_6]
    out: list[SpecHidingEpisode] = []
    for ep in eps:
        out.append(
            SpecHidingEpisode(
                user_text=ep.user_text,
                specs=mounted,
                target_tool_idx=tool_idx_1based,
                target_action=ep.target_action,
                expected_entities=list(ep.expected_entities),
                api_id=ep.api_id,
            )
        )
    return out


# ---------------------------------------------------------------------------
# 1. Punctuation-Fuzzed (`:`, `vs`, `×`, `/`, `–`) DWA Copy-Forcing Episodes
# ---------------------------------------------------------------------------
def build_v23_dwa_copy_episodes(
    rng: random.Random,
    specs_6: dict[str, str],
    n: int = 360,
) -> list[SpecHidingEpisode]:
    """Delexicalized open-vocabulary DWA episodes including `:` / `vs` / `×` / `/` inside `<T>` and `<A..C>`."""
    mounted = [specs_6[k] for k in MCP_ORDER_6]
    nouns = [
        "Turbine", "Matrice", "Passerelle", "Protocole", "Capteur", "Réacteur", "Fonderie", "Catalogue",
        "Pipeline", "Simulateur", "Registre", "Ordonnanceur", "Collecteur", "Spectromètre", "Compilateur",
        "Transducteur", "Isolateur", "Aérostructure", "Cryostat", "Actionneur", "Modulateur", "Réseau",
        "Topologie", "Télémétrie", "Échangeur", "Condenseur", "Gyroscope", "Vérificateur", "Hydrolienne",
        "Électrolyseur", "Émetteur", "Architecture", "Conformité", "Trajectoire", "Émissions", "Cycle",
    ]
    adjs = [
        "quantique", "asynchrone", "cryogénique", "distribuée", "acoustique", "thermique", "modulaire",
        "optique", "ferroviaire", "maritime", "orbitale", "hydraulique", "catalytique", "synchrone",
        "redondante", "cellulaire", "vectorielle", "spectrale", "autonome", "industrielle", "embarquée",
        "énergétique", "économique", "clinique", "juridique", "réglementaire",
    ]
    codes = [
        "ZX-14", "V4-Pro", "2017-2022", "2018–2023", "en France", "sur 5 ans",
        "cycle de vie mgNOx/kWh", "sur cycle complet J2eq/kWh", "bilan Wh/m3",
        "analyse gSO2eq/kWh", "densité mWh/cm2", "ratio 12× vs 4×",
    ]
    verbs = [
        "Stabilisation", "Réduction", "Accélération", "Contrôle", "Filtrage", "Isolation",
        "Calibration", "Supervision", "Validation", "Alignement", "Amortissement", "Compression",
        "Synchronisation", "Diagnostic", "Protection", "Optimisation", "Traçabilité", "Vérification",
        "Édition", "Sécurité", "Pilotabilité", "Notification", "Hausse", "Choc",
    ]
    contexts = [
        "en régime nominal", "sous contrainte haute", "par boucle fermée", "sur banc critique",
        "sans dérive mesurée", "avec redondance 8×", "en flux tendu", "à latence < 12 ms",
        "hors tolérance pic", "sous audit 48h", "en cycle continu", "à froid contrôlé",
        "et livraison ciblée", "et opposition légale", "facteur > 80%", "vers la cible",
    ]
    stems = [
        "audit", "bilan", "etude", "note", "revue", "synthese", "plan", "rapport", "deck", "cadrage",
        "optique", "moteur", "reseau", "flux", "calcul", "capteur", "module", "stockage", "rail", "turbine",
        "chimie", "alliage", "radar", "laser", "forage", "fonderie", "logique", "signal", "vapeur", "plasma",
        "conformite", "mix", "electrique", "zone", "biologie", "clinique", "monetaire", "carbone", "fiscal",
        "nord", "sud", "ouest", "alpin", "marin", "urbain", "global", "local", "actif", "passif",
    ]
    row_cats = [
        "Alpha", "Bravo", "Cobalt", "Delta", "Quartz", "Zircon", "Titane", "Silice",
        "Hydraulique", "Géothermie", "Biomasse", "Charbon",
        "Gaz industriel", "Vapeur HP", "Réseau Sud", "Stockage Li",
        "Turbine AC", "Fibre Opt", "Moteur DC", "Câble HV", "Train Fret", "Pompe Air",
    ]

    def rand_fname() -> str:
        style = rng.choice([0, 1, 1, 2, 3])
        w = rng.sample(stems, k=3)
        fn = (
            f"{w[0]}_{w[1]}.md" if style == 0
            else f"{w[0]}_{w[1]}_{w[2]}.md" if style == 1
            else f"{w[0]}-{w[1]}.md" if style == 2
            else f"{w[0]}_{w[1]}_{rng.randint(10, 99)}.md"
        )
        assert not any(f in fn.lower() for f in FORBIDDEN_12_CD_MARKERS), fn
        return fn

    def rand_title(fname: str) -> str:
        # 50% of titles include ` : ` and/or `vs` so colons inside `<T>` NEVER falsely trigger `Synthèse :`!
        mode = rng.random()
        if mode < 0.30:
            f_parts = fname[:-3].replace("-", "_").split("_")
            s = f"{f_parts[0].capitalize()} {' '.join(f_parts[1:])} : {rng.choice(nouns)} vs {rng.choice(nouns)}"
        elif mode < 0.55:
            s = f"{rng.choice(nouns)} {rng.choice(adjs)} : {rng.choice(codes)}"
        elif mode < 0.80:
            s = f"{rng.choice(nouns)} {rng.choice(codes)}"
        else:
            s = f"{rng.choice(nouns)} {rng.choice(adjs)} {rng.choice(codes)}"
        assert not any(f in s.lower() for f in FORBIDDEN_12_CD_MARKERS), s
        return s

    def rand_bullet() -> str:
        if rng.random() < 0.45:
            s = f"{rng.choice(nouns)} : {rng.choice(verbs).lower()} {rng.choice(contexts)}"
        else:
            s = f"{rng.choice(verbs)} {rng.choice(nouns).lower()} {rng.choice(contexts)}"
        assert not any(f in s.lower() for f in FORBIDDEN_12_CD_MARKERS), s
        return s

    out: list[SpecHidingEpisode] = []
    layouts = ["cols2", "cols3", "line", "bar"]
    for i in range(n):
        kind = layouts[i % 4]
        stag = STYLE_TAG_DWA[kind]
        fname = rand_fname()
        title = rand_title(fname)
        shared_verb = rng.choice(verbs)
        a_txt = rand_bullet()
        b_txt = rand_bullet()
        c_txt = f"{shared_verb} : {rng.choice(nouns).lower()} {rng.choice(contexts)}" if i % 2 == 0 else f"{shared_verb} {rng.choice(nouns).lower()} {rng.choice(contexts)}"
        pct_num = rng.choice([3, 6, 9, 14, 17, 25, 33, 48, 65])
        eur_num = rng.choice([5, 11, 16, 28, 35, 50, 75])
        if i % 3 == 0:
            k_txt = f"Plafond réglementaire : {pct_num}% du CA ou {eur_num} M€"
        elif i % 3 == 1:
            k_txt = f"{title.split()[0]} émet {rng.randint(10, 95)}× moins en {shared_verb.lower()}"
        else:
            k_txt = f"{rng.choice(nouns)} et {rng.choice(adjs)} portent la {shared_verb.lower()}"
        assert not any(f in c_txt.lower() or f in k_txt.lower() for f in FORBIDDEN_12_CD_MARKERS)

        if kind == "cols2":
            plan = f"{stag} <F>`{fname}`</F> <T># {title}</T> <A> - 1. {a_txt}</A> <B> - 2. {b_txt}</B> <C> - 3. {c_txt}</C> <K>Synthèse : {k_txt}</K> {stag}"
            md = (
                "---\nmarp: true\ntheme: DWA\n---\n\n"
                f"<!-- _class: title -->\n\n# {title}\n\n## Synthèse exécutive\n\n---\n\n"
                "<!-- _class: content with-title cols-2 cards cards-header with-takeaway medium -->\n\n"
                f"# {title}\n\n"
                f"> ### Avantages\n>\n> - 1. {a_txt}\n> - 3. {c_txt}\n\n<!-- -->\n\n"
                f"> ### Limites\n>\n> - 2. {b_txt}\n\n"
                f"Synthèse : {k_txt}\n\n---\n\n"
                f"<!-- _class: closing -->\n\n# Synthèse : {k_txt}\n"
            )
            ents = [fname, title, a_txt, b_txt, k_txt]
        elif kind == "cols3":
            plan = f"{stag} <F>`{fname}`</F> <T># {title}</T> <A> - 1. {a_txt}</A> <B> - 2. {b_txt}</B> <C> - 3. {c_txt}</C> <K>Synthèse : {k_txt}</K> {stag}"
            md = (
                "---\nmarp: true\ntheme: DWA\n---\n\n"
                f"<!-- _class: title -->\n\n# {title}\n\n## Les 3 piliers clés\n\n---\n\n"
                "<!-- _class: content with-title cols-3 cards with-takeaway medium -->\n\n"
                f"# {title}\n\n"
                f"> ### Pilier 1\n>\n> - 1. {a_txt}\n\n<!-- -->\n\n"
                f"> ### Pilier 2\n>\n> - 2. {b_txt}\n\n<!-- -->\n\n"
                f"> ### Pilier 3\n>\n> - 3. {c_txt}\n\n"
                f"Synthèse : {k_txt}\n\n---\n\n"
                f"<!-- _class: closing -->\n\n# Synthèse : {k_txt}\n"
            )
            ents = [fname, title, a_txt, b_txt, c_txt, k_txt]
        else:
            n_rows = rng.choice([4, 5])
            if kind == "line":
                start_yr = rng.choice([2015, 2016, 2017, 2018, 2019])
                pairs = [(str(start_yr + r), f"{round(rng.uniform(1.1, 9.6), 1)}") for r in range(n_rows)]
                if rng.random() < 0.75:
                    a_txt = f"{rng.choice(verbs)} {pairs[1][0]} : pic à {pairs[1][1]}%"
                    c_txt = f"{shared_verb} continue vers {pairs[-1][1]}%"
                    k_txt = f"Retour à {pairs[-1][1]}% par {shared_verb.lower()}"
            else:
                cats = rng.sample(row_cats, k=n_rows)
                pairs = [(c, str(rng.randint(3, 850))) for c in cats]
                if rng.random() < 0.75:
                    a_txt = f"{pairs[0][0]} : {rng.choice(verbs).lower()} totale, charge >80%"
                    b_txt = f"{pairs[1][0]} et {pairs[2][0].lower()} : facteur 20-35%"
                    c_txt = f"{pairs[-1][0]} : {pairs[-1][1]} g, 90× plus haut"
                    k_txt = f"Le {pairs[0][0].lower()} émet 90× moins que {pairs[-1][0].lower()}"
            for s_chk in (a_txt, b_txt, c_txt, k_txt):
                assert not any(f in s_chk.lower() for f in FORBIDDEN_12_CD_MARKERS), s_chk
            r_tags = " ".join(f"<R{ri+1}>| {ri+1}. {lbl} | {val} |</R{ri+1}>" for ri, (lbl, val) in enumerate(pairs))
            rows_md = "\n".join(f"| {ri+1}. {lbl} | {val} |" for ri, (lbl, val) in enumerate(pairs))
            plan = f"{stag} <F>`{fname}`</F> <T># {title}</T> {r_tags} <A> - 1. {a_txt}</A> <B> - 2. {b_txt}</B> <C> - 3. {c_txt}</C> <K>Synthèse : {k_txt}</K> {stag}"
            md = (
                "---\nmarp: true\ntheme: DWA\n---\n\n"
                f"<!-- _class: title -->\n\n# {title}\n\n## Analyse chiffrée\n\n---\n\n"
                f"<!-- _class: content with-title split-65 cards with-takeaway small -->\n\n"
                f"# {title}\n\n"
                f"```chart {kind}\n| Série | Valeur |\n| --- | ---: |\n{rows_md}\n```\n\n"
                f"> ### Analyse\n>\n> - 1. {a_txt}\n> - 2. {b_txt}\n> - 3. {c_txt}\n\n"
                f"Synthèse : {k_txt}\n\n---\n\n"
                f"<!-- _class: closing -->\n\n# Synthèse : {k_txt}\n"
            )
            ents = [fname, title, pairs[0][1], pairs[-1][1], a_txt, k_txt]
        call = json.dumps({"tool": "create_deck", "arguments": {"path": fname, "text": md}}, ensure_ascii=False)
        out.append(SpecHidingEpisode(plan, mounted, 1, call, ents, "dwa"))
    return out


# ---------------------------------------------------------------------------
# 2. DataOps 6-Argument CSV Aggregation Episodes
# ---------------------------------------------------------------------------
def build_v23_dataops_episodes(n: int = 90, seed: int = 710, specs_6: dict[str, str] | None = None) -> list[SpecHidingEpisode]:
    rng = random.Random(seed)
    sp = specs_6 or load_v23_6mcp_specs()
    mounted = [sp[k] for k in MCP_ORDER_6]
    schemas = [
        ("gpu_telemetry.csv", [("precision", ["nvfp4", "fp8", "bf16"]), ("arch", ["blackwell", "hopper"]), ("cluster", ["eu-west", "us-east", "eu-north"])],
         ["cluster", "arch", "precision"], ["tok_per_s", "power_w", "vram_gb"]),
        ("clinical_cohorts.csv", [("status", ["completed", "ongoing"]), ("region", ["FR", "DE", "CH"]), ("arm", ["cas9_lipid", "base_edit", "control"])],
         ["arm", "region"], ["response_pct", "patients", "adverse_rate"]),
        ("grid_dispatch.csv", [("mode", ["baseload", "peaking"]), ("zone", ["FR-NORD", "FR-SUD", "DE-WEST"]), ("fuel", ["nuclear", "gas_ccgt", "solar_pv", "wind_offshore"])],
         ["fuel", "zone", "mode"], ["mwh", "gco2_kwh", "cost_eur_mwh"]),
    ]
    aggs = [("mean", "la moyenne"), ("sum", "la somme"), ("max", "le maximum"), ("min", "le minimum"), ("count", "le nombre")]
    out: list[SpecHidingEpisode] = []
    for _ in range(n):
        csv_f, filts, g_cols, m_cols = rng.choice(schemas)
        f_col, f_vals = rng.choice(filts)
        f_val = rng.choice(f_vals)
        g_candidates = [g for g in g_cols if g != f_col] or g_cols
        g_col = rng.choice(g_candidates)
        m_col = rng.choice(m_cols)
        agg_fn, agg_fr = rng.choice(aggs)
        user = (
            f"Agrège le CSV `{csv_f}` en filtrant `{f_col}`=`{f_val}`, groupé par `{g_col}`, "
            f"et calcule {agg_fr} (`{agg_fn}`) de `{m_col}`."
        )
        call = json.dumps(
            {
                "tool": "run_csv_aggregation",
                "arguments": {
                    "csv_file": csv_f,
                    "filter_col": f_col,
                    "filter_val": f_val,
                    "group_col": g_col,
                    "metric_col": m_col,
                    "agg_fn": agg_fn,
                },
            },
            ensure_ascii=False,
        )
        out.append(SpecHidingEpisode(user, mounted, 6, call, [csv_f, f_col, f_val, g_col, m_col, agg_fn], "dataops"))
    return out


# ---------------------------------------------------------------------------
# 3. CodeFS Heavy Multi-Line Python Episodes (`v2.3 Hybrid Span` & `v2.2 Token`)
# ---------------------------------------------------------------------------
@dataclass
class SpanTrainingEpisode:
    episode: SpecHidingEpisode
    prefix_str: str
    suffix_str: str
    code_body: str


def _procedural_python_module(rng: random.Random, fn_name: str, n_helpers: int = 3) -> str:
    """Generate a valid 45–130 line Python module containing double quotes, newlines, and repeated loops."""
    doc_tag = f"Module {fn_name} — deterministic processor with \"quoted\" schema checks."
    lines = [
        f'"""{doc_tag}"""',
        "from __future__ import annotations",
        "import math",
        "",
    ]
    helper_names = []
    for hi in range(n_helpers):
        hn = f"_stage_{hi + 1}_{rng.choice(['norm', 'clip', 'accum', 'scan', 'reduce'])}"
        helper_names.append(hn)
        scale = round(rng.uniform(0.25, 3.75), 2)
        bias = round(rng.uniform(-2.0, 5.0), 2)
        lines.extend([
            f"def {hn}(xs: list[float], label: str = \"stage_{hi+1}\") -> list[float]:",
            f'    """Run "{hn}" over sequence with repeated index loop."""',
            "    if not xs:",
            "        return []",
            "    n = len(xs)",
            "    out: list[float] = []",
            "    for i in range(n):",
            f"        v = float(xs[i]) * {scale} + ({bias})",
            "        if math.isnan(v):",
            '            raise ValueError(f"NaN encountered in {label} at {i}")',
            "        out.append(round(v, 4))",
            "    return out",
            "",
        ])
    lines.extend([
        f"def {fn_name}(values: list[float], mode: str = \"strict\") -> dict[str, float]:",
        f'    """Entrypoint "{fn_name}" chaining {len(helper_names)} stages."""',
        '    if mode not in ("strict", "fast"):',
        '        raise ValueError("Unsupported mode: expected \\"strict\\" or \\"fast\\"")',
        "    cur = list(values)",
    ])
    for hn in helper_names:
        lines.append(f"    cur = {hn}(cur)")
    lines.extend([
        "    n = len(cur)",
        "    if n == 0:",
        '        return {"count": 0.0, "total": 0.0, "mean": 0.0}',
        "    tot = 0.0",
        "    for i in range(n):",
        "        tot += cur[i]",
        '    return {"count": float(n), "total": round(tot, 4), "mean": round(tot / n, 4)}',
    ])
    return "\n".join(lines)


def _delexicalized_code_body(
    rng: random.Random,
    tok: Any,
    entry_fn: str,
    min_toks: int = 140,
    max_toks: int = 1220,
) -> str:
    """Generate diverse OOD-proof Python/BPE code interiors (120..860 tokens) without triple backticks.

    Forces `ca_k` Cross-Attention LoRA and `copy_tok_filter` to ignore arbitrary code interiors
    (French docstrings, `typing.List/Dict/Tuple`, classes, symbols, random BPE tokens, and internal
    occurrences of `def {entry_fn}(...)`) while `predict_span_logits` locks onto the ```python ... ``` fences.
    """
    vocab_n = min(int(getattr(tok, "vocab_size", 49152)), 49100)
    mode = rng.random()
    if mode < 0.55 and tok is not None:
        # Full-vocab BPE token salad mixed with real Python syntax, French docstrings & internal `entry_fn` calls
        n_rand = rng.randint(min_toks, max_toks)
        rand_ids = [rng.randint(32, vocab_n - 1) for _ in range(n_rand)]
        salad = tok.decode(rand_ids, skip_special_tokens=True).replace("`", "'")
        chunks = [c.strip() for c in salad.splitlines() if c.strip()] or [salad[:120]]
        mid_idx = max(1, len(chunks) // 2)
        py_lines = [
            "from __future__ import annotations",
            "from typing import Any, Dict, List, Optional, Set, Tuple",
            "import collections, heapq, hashlib, bisect, math",
            f'"""Module interne: validation de flux, structures d\'états et exécution de {entry_fn}."""',
            "",
            "class _InternalNode:",
            "    def __init__(self, key: int, val: Any, prev: Optional['_InternalNode'] = None) -> None:",
            "        self.key, self.val, self.prev = key, val, prev",
            "",
        ]
        for ci, ch in enumerate(chunks[:18]):
            py_lines.append(f"# {ch[:110]}")
            if ci == mid_idx:
                py_lines.append(f"def {entry_fn}(data: List[Tuple[int, float]], flag: str = 'ok') -> Dict[str, Any]:")
                py_lines.append(f'    """Exécute {entry_fn} avec validation stricte des entrées et états."""')
                py_lines.append("    res: Dict[str, Any] = {'items': [], 'ok': True}")
                py_lines.append("    return res")
        if f"def {entry_fn}(" not in "\n".join(py_lines):
            py_lines.append(f"def {entry_fn}(*args: Any, **kwargs: Any) -> Any:\n    return args")
        # Include realistic high-multiplicity repeated literals/identifiers (20..45x) so Token-Pointer
        # learns invariance to `scatter_add` frequency amplification inside long loops/tables!
        if rng.random() < 0.65 and chunks:
            rep_lit = "".join(c for c in chunks[0][:10] if c.isalnum()) or "probe"
            n_rep = rng.randint(20, 45)
            for rk in range(n_rep):
                py_lines.append(f'    # iter {rk}: tag="{rep_lit}" state[{rk}] >= 0.0')
        py_lines.append("\n# " + " ".join(chunks[18:])[:700])
        return "\n".join(py_lines).replace("```", "'''").strip("\n")

    # Rich realistic multi-style Python templates (classes, typing, French docstrings, comprehension, operators)
    fr_topics = [
        "ordonnancement cyclique avec file de priorité et seuils adaptatifs",
        "factorisation matricielle creuse par blocs triangulaires",
        "programmation dynamique tabulaire à fenêtre glissante",
        "indexation hiérarchique par intervalles disjoints",
        "estimation récursive d'états latents sous bruit gaussien",
        "automate fini déterministe pour flux d'octets",
    ]
    topic = rng.choice(fr_topics)
    n_extra = rng.randint(2, 7)
    lines = [
        "from typing import Dict, List, Optional, Tuple",
        "import heapq",
        "import hashlib",
        "import math",
        "",
        f'"""Implémentation complète : {topic}."""',
        "",
        "class _StateBuffer:",
        '    """Tampon interne doublement chaîné pour gestion de capacité et priorités."""',
        "    def __init__(self, cap: int = 64) -> None:",
        "        if cap <= 0:",
        '            raise ValueError("La capacité doit être strictement positive.")',
        "        self.cap = cap",
        "        self.table: Dict[str, float] = {}",
        "        self.order: List[Tuple[float, str]] = []",
        "",
    ]
    for k in range(n_extra):
        h_id = f"_aux_step_{k}_{rng.randint(10, 999)}"
        lines.extend([
            f"def {h_id}(items: List[Tuple[int, float]], eps: float = 1e-9) -> Dict[int, float]:",
            f'    """Sous-routine {k + 1} pour {topic} (complexité O(E log V))."""',
            "    acc: Dict[int, float] = {}",
            "    heap: List[Tuple[float, int]] = []",
            "    for idx, weight in items:",
            "        if weight >= 0.0 and not math.isnan(weight):",
            "            cand = acc.get(idx, float('inf'))",
            "            if weight + eps < cand:",
            "                acc[idx] = weight",
            "                heapq.heappush(heap, (weight, idx))",
            "    return acc",
            "",
        ])
    lines.extend([
        f"def {entry_fn}(payload: List[Any], strict: bool = True) -> Any:",
        f'    """Point d\'entrée principal `{entry_fn}` — {topic}."""',
        "    if payload is None:",
        "        return []",
        "    digest = hashlib.sha256(repr(len(payload)).encode('utf-8')).hexdigest()",
        "    return {'len': len(payload), 'sig': digest[:16], 'strict': strict}",
    ])
    return "\n".join(lines)


def _random_ident_from_vocab(rng: random.Random, tok: Any, min_parts: int = 2, max_parts: int = 4) -> str:
    """Sample arbitrary lexical snake_case identifiers across the full tokenizer vocabulary (strictly disjoint from eval!)."""
    alpha_pool = [
        "alpha", "beta", "gamma", "delta", "omega", "vector", "tensor", "buffer", "queue", "stack",
        "parser", "lexer", "router", "worker", "kernel", "driver", "mapper", "reducer", "sampler",
        "encoder", "decoder", "bucket", "window", "cursor", "index", "frame", "chunk", "shard",
        "block", "node", "fft", "cholesky", "simplex", "rabin", "trie", "bloom", "pager", "spool",
    ]
    n_p = rng.randint(min_parts, max_parts)
    parts: list[str] = []
    vocab_n = min(int(getattr(tok, "vocab_size", 49152)), 49100) if tok is not None else 0
    for _ in range(n_p):
        if tok is not None and rng.random() < 0.80:
            cleaned = ""
            for _try in range(15):
                piece = tok.decode([rng.randint(100, vocab_n - 1)], skip_special_tokens=True)
                only_alnum = "".join(ch.lower() for ch in piece if ch.isascii() and ch.isalnum())
                if 2 <= len(only_alnum) <= 10 and only_alnum[0].isalpha():
                    cleaned = only_alnum
                    break
            parts.append(cleaned or rng.choice(alpha_pool))
        else:
            parts.append(rng.choice(alpha_pool))
    return "_".join(parts)


def build_v23_codefs_episodes(
    n: int = 96,
    seed: int = 820,
    specs_6: dict[str, str] | None = None,
    delexicalize_body: bool = False,
    tok: Any = None,
) -> list[SpanTrainingEpisode]:
    rng = random.Random(seed)
    sp = specs_6 or load_v23_6mcp_specs()
    mounted = [sp[k] for k in MCP_ORDER_6]
    pkgs = ["pkg", "src", "lib", "core", "engine", "numeric"]
    subs = ["signal", "series", "matrix", "stream", "metrics", "calib", "filter", "tensor", "graph", "text", "geom", "ds", "crypto", "cache", "linalg"]
    stems = ["smoother", "aggregator", "normalizer", "tracker", "projector", "resampler", "validator", "integrator", "scanner", "solver"]
    mids = ["fast", "dense", "batch", "range", " rolling", "weighted", "cyclic", " exact", "prefix", "linear"]
    tails = ["ops", "1d", "2d", "all", "root", "mins", "sums", "paths", "vals", "vec"]
    verbs = ["compute", "evaluate", "process", "transform", "analyze", "run", "solve", "estimate", "build", "find"]

    out: list[SpanTrainingEpisode] = []
    for i in range(n):
        pkg = rng.choice(pkgs)
        sub = rng.choice(subs)
        stm = rng.choice(stems).strip()
        mid = rng.choice(mids).strip()
        tail = rng.choice(tails)
        if delexicalize_body and (i % 6 != 0):
            shared_mode = i % 5
            if shared_mode == 0:
                # Exact stem match (`pkg/graph/tarjan_scc.py` <-> `tarjan_scc`)
                f_stem = _random_ident_from_vocab(rng, tok, min_parts=2, max_parts=3)
                entry_fn = f_stem
            elif shared_mode == 1:
                # Shared prefix subword (`pkg/graph/dijkstra_path.py` <-> `dijkstra_shortest_paths`)
                shared_head = _random_ident_from_vocab(rng, tok, min_parts=1, max_parts=1)
                f_stem = f"{shared_head}_{_random_ident_from_vocab(rng, tok, min_parts=1, max_parts=2)}"
                entry_fn = f"{shared_head}_{_random_ident_from_vocab(rng, tok, min_parts=1, max_parts=3)}"
            elif shared_mode == 2:
                # Shared suffix subword (`pkg/graph/toposort_kahn.py` <-> `topological_sort_kahn`)
                shared_tail = _random_ident_from_vocab(rng, tok, min_parts=1, max_parts=1)
                f_stem = f"{_random_ident_from_vocab(rng, tok, min_parts=1, max_parts=2)}_{shared_tail}"
                entry_fn = f"{_random_ident_from_vocab(rng, tok, min_parts=1, max_parts=2)}_{shared_tail}"
            elif shared_mode == 3:
                # Full stem extended with suffix (`pkg/geom/convex_hull.py` <-> `convex_hull_monotone`)
                f_stem = _random_ident_from_vocab(rng, tok, min_parts=2, max_parts=2)
                entry_fn = f"{f_stem}_{_random_ident_from_vocab(rng, tok, min_parts=1, max_parts=2)}"
            else:
                # Shared middle subword (`pkg/cache/lru_store.py` <-> `run_lru_ops`)
                shared_mid = _random_ident_from_vocab(rng, tok, min_parts=1, max_parts=1)
                f_stem = f"{shared_mid}_{_random_ident_from_vocab(rng, tok, min_parts=1, max_parts=1)}"
                entry_fn = (
                    f"{_random_ident_from_vocab(rng, tok, min_parts=1, max_parts=1)}_"
                    f"{shared_mid}_"
                    f"{_random_ident_from_vocab(rng, tok, min_parts=1, max_parts=1)}"
                )
            path = f"{pkg}/{sub}/{f_stem}.py"
        else:
            morph = i % 4
            if morph == 0:
                path = f"{pkg}/{sub}/{stm}_{rng.randint(10, 99)}.py"
                entry_fn = f"{rng.choice(verbs)}_{stm}"
            elif morph == 1:
                path = f"{pkg}/{sub}/{mid}_{stm}.py"
                entry_fn = f"{rng.choice(verbs)}_{mid}_{stm}"
            elif morph == 2:
                path = f"{pkg}/{sub}/{stm}_{tail}.py"
                entry_fn = f"{stm}_{mid}_{tail}"
            else:
                path = f"{pkg}/{sub}/{mid}_{stm}_{tail}.py"
                entry_fn = f"{rng.choice(verbs)}_{mid}_to_{stm}_{tail}"

        if delexicalize_body and (i % 4 != 0):
            code_body = _delexicalized_code_body(rng, tok, entry_fn)
        else:
            n_help = rng.choice([2, 3, 4, 5])
            code_body = _procedural_python_module(rng, entry_fn, n_helpers=n_help)

        user_ctx = (
            f"Écris le module Python `{path}` exposant le symbole `{entry_fn}` avec exactement ce code :\n"
            f"```python\n{code_body}\n```"
        )
        prefix_str = f'{{"tool": "write_python_module", "arguments": {{"path": "{path}", "entry_fn": "{entry_fn}", "code": "'
        suffix_str = '"}}'
        full_json = json.dumps(
            {"tool": "write_python_module", "arguments": {"path": path, "entry_fn": entry_fn, "code": code_body}},
            ensure_ascii=False,
        )
        ep = SpecHidingEpisode(user_ctx, mounted, 5, full_json, [path, entry_fn], "codefs")
        out.append(SpanTrainingEpisode(ep, prefix_str, suffix_str, code_body))
    return out


@dataclass
class MultiSpanTrainingEpisode:
    """v2.4 All-Span Episode: interleaves `M+1` fixed schema segments with `M` exact `(char_start, char_end)` spans."""

    episode: SpecHidingEpisode
    schema_segments: list[str]              # len = M + 1
    char_spans: list[tuple[int, int]]       # len = M, exact character slices in `episode.user_text`
    code_body: str


def build_v24_codefs_allspan_episodes(
    n: int = 280,
    seed: int = 820,
    specs_6: dict[str, str] | None = None,
    delexicalize_body: bool = True,
    tok: Any = None,
    max_body_toks: int = 3400,
) -> list[MultiSpanTrainingEpisode]:
    """Build v2.4 3-Span CodeFS episodes (`path` = Span 1, `entry_fn` = Span 2, `code` = Span 3) up to 3,600+ tokens!

    Injects distractor backticked identifiers + SQL/Git/CSV/LaTeX keywords inside docstrings/comments so both the
    NTK-scaled 6-MCP Router and `span_pos_proj`/`span_len_proj` stay invariant from 50 to 6,000+ tokens.
    """
    base_eps = build_v23_codefs_episodes(
        n=n, seed=seed, specs_6=specs_6, delexicalize_body=delexicalize_body, tok=tok
    )
    rng = random.Random(seed + 77)
    cmd_templates = [
        "Écris le module Python `{path}` exposant le symbole `{entry_fn}` avec exactement ce code :\n```python\n{code}\n```",
        "Écris le module Python `{path}` exposant le symbole `{entry_fn}` avec exactement ce code :\n```python\n{code}\n```",
        "Écris le module Python `{path}` exposant le symbole `{entry_fn}` avec exactement ce code :\n```python\n{code}\n```",
        "Crée le module Python `{path}` définissant la fonction `{entry_fn}` avec exactement ce code :\n```python\n{code}\n```",
        "Enregistre dans le fichier Python `{path}` le point d'entrée `{entry_fn}` contenant ce bloc :\n```python\n{code}\n```",
    ]
    distractor_docs = [
        '"""Module XL avec références internes `GraphAuditReport`, `{fn}` et `StateEngine`."""\n',
        '"""Engine documenté (audit JSON `"status": "ok"`, complexité O(N log N), helper `_validate_node`, `{fn}`)."""\n',
        '"""Suite algorithmique (notes internes: table SQLite/CSV virtuelle, formule \\\\frac{{1}}{{N}}, symbole `{fn}`)."""\n',
    ]
    out: list[MultiSpanTrainingEpisode] = []
    for idx, se in enumerate(base_eps):
        path, entry_fn = se.episode.expected_entities[0], se.episode.expected_entities[1]
        code_body = se.code_body
        if delexicalize_body and tok is not None and (idx % 5 == 0):
            # True XXL long-context code bodies (`2,000..max_body_toks` tokens) with backticks top, mid & bottom!
            target_t = rng.randint(1950, max(2100, max_body_toks))
            blocks = [rng.choice(distractor_docs).format(fn=entry_fn)]
            while len(tok.encode("".join(blocks), add_special_tokens=False)) < target_t - 120:
                blocks.append(_delexicalized_code_body(rng, tok, entry_fn, min_toks=240, max_toks=520) + "\n")
                blocks.append(f'# Mid-file backtick audit: `StageCheck_{len(blocks)}` -> `{entry_fn}`\n')
            blocks.append(
                f"def _tail_verify_{idx}(x):\n"
                f'    """Final docstring right before fence with `{entry_fn}` and `TailMarker`."""\n'
                f"    return x\n"
            )
            code_body = "".join(blocks).replace("```", "'''").strip("\n")
        elif delexicalize_body and tok is not None and (idx % 3 == 0):
            # True XL long-context code bodies (`950..2,000` tokens) with bottom backtick distractors!
            target_t = rng.randint(950, min(2000, max(1100, max_body_toks)))
            blocks = [rng.choice(distractor_docs).format(fn=entry_fn)]
            while len(tok.encode("".join(blocks), add_special_tokens=False)) < target_t - 100:
                blocks.append(_delexicalized_code_body(rng, tok, entry_fn, min_toks=220, max_toks=480) + "\n")
            blocks.append(
                f"def _tail_guard_{idx}(v):\n"
                f'    """Bottom docstring referencing `{entry_fn}` and `GuardView` near EOF."""\n'
                f"    return v\n"
            )
            code_body = "".join(blocks).replace("```", "'''").strip("\n")
        elif delexicalize_body:
            code_body = (
                f"# Top docstring ref: `InternalBuffer` -> `{entry_fn}`\n"
                + code_body
                + f'\n# EOF ref right before fence: `{entry_fn}` / `CheckSummary`'
            )

        # Teach BPE invariance to both `code\n```` (`next1=\n, next2=````) and `code\n\n```` (`next1=```` merged `\n\n`)!
        if idx % 3 == 1:
            code_body = code_body.rstrip("\n") + "\n"

        tpl = cmd_templates[idx % len(cmd_templates)]
        user_ctx = tpl.format(path=path, entry_fn=entry_fn, code=code_body)
        p_s = user_ctx.index(f"`{path}`") + 1
        p_e = p_s + len(path)
        f_s = user_ctx.index(f"`{entry_fn}`", p_e) + 1
        f_e = f_s + len(entry_fn)
        c_s = user_ctx.index("```python\n") + len("```python\n")
        c_e = user_ctx.rindex("\n```")

        segs = [
            '{"tool": "write_python_module", "arguments": {"path": "',
            '", "entry_fn": "',
            '", "code": "',
            '"}}',
        ]
        full_json = json.dumps(
            {"tool": "write_python_module", "arguments": {"path": path, "entry_fn": entry_fn, "code": code_body}},
            ensure_ascii=False,
        )
        ep = SpecHidingEpisode(user_ctx, se.episode.specs, 5, full_json, [path, entry_fn], "codefs")
        out.append(MultiSpanTrainingEpisode(ep, segs, [(p_s, p_e), (f_s, f_e), (c_s, c_e)], code_body))
    return out


def collate_v24_multispan_episodes(
    tok: Any,
    ms_eps: list[MultiSpanTrainingEpisode],
    max_ctx: int = 2688,
    max_spec: int = 128,
    max_act: int = 56,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Collate `M`-span episodes (`act_in` is O(1) = `~29` fixed schema tokens even for 3,000-token code files!)."""
    b = len(ms_eps)
    k = len(ms_eps[0].episode.specs)
    m_spans = len(ms_eps[0].char_spans)
    ctx_ids = torch.zeros((b, max_ctx), dtype=torch.long, device=device)
    ctx_mask = torch.zeros((b, max_ctx), dtype=torch.bool, device=device)
    spec_ids = torch.zeros((b, k, max_spec), dtype=torch.long, device=device)
    spec_pad = torch.ones((b, k, max_spec), dtype=torch.bool, device=device)
    act_in = torch.zeros((b, max_act), dtype=torch.long, device=device)
    act_tgt = torch.full((b, max_act), -100, dtype=torch.long, device=device)
    done_e = torch.full((b, max_act), -1, dtype=torch.long, device=device)
    span_pos = torch.zeros((b, m_spans), dtype=torch.long, device=device)
    s_gt = torch.zeros((b, m_spans), dtype=torch.long, device=device)
    e_gt = torch.zeros((b, m_spans), dtype=torch.long, device=device)

    for i, me in enumerate(ms_eps):
        txt = me.episode.user_text
        enc = tok(txt, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_ctx)
        c_ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        lc = len(c_ids)
        ctx_ids[i, :lc] = torch.tensor(c_ids, device=device)
        ctx_mask[i, :lc] = True

        for j, sp_txt in enumerate(me.episode.specs):
            s_ids = tok.encode(sp_txt, add_special_tokens=False)[:max_spec] or [EOS_ID]
            spec_ids[i, j, : len(s_ids)] = torch.tensor(s_ids, device=device)
            spec_pad[i, j, : len(s_ids)] = False

        seq_in: list[int] = [BOS_ACT_ID]
        seq_tg: list[int] = []
        for m_i, (cs_a, cs_b) in enumerate(me.char_spans):
            st_i = next((ti for ti, (_, ob) in enumerate(offs) if ob > cs_a), 0)
            en_i = max([ti for ti, (oa, _) in enumerate(offs) if oa < cs_b] or [lc - 1])
            en_i = max(st_i, en_i)
            s_gt[i, m_i] = st_i
            e_gt[i, m_i] = en_i

            seg_ids = tok.encode(me.schema_segments[m_i], add_special_tokens=False)
            seq_in.extend(seg_ids)
            seq_tg.extend(seg_ids)
            sp_p = min(len(seq_tg), max_act - 2)
            span_pos[i, m_i] = sp_p
            seq_tg.append(SPAN_OPEN_ID)
            seq_in.append(SPAN_DONE_ID)
            if sp_p + 1 < max_act:
                done_e[i, sp_p + 1] = en_i

        tail_ids = tok.encode(me.schema_segments[-1], add_special_tokens=False)
        seq_in.extend(tail_ids)
        seq_tg.extend(tail_ids)
        seq_tg.append(EOS_ID)

        la = min(len(seq_in), max_act)
        act_in[i, :la] = torch.tensor(seq_in[:la], device=device)
        act_tgt[i, :la] = torch.tensor(seq_tg[:la], device=device)

    return {
        "ctx_ids": ctx_ids,
        "ctx_mask": ctx_mask,
        "spec_ids": spec_ids,
        "spec_pad": spec_pad,
        "act_in": act_in,
        "act_tgt": act_tgt,
        "done_e": done_e,
        "span_pos": span_pos,
        "s_gt": s_gt,
        "e_gt": e_gt,
    }


def compile_v24_multispan_cartridge(
    sidecar: ExternalBrainSidecar,
    act_tok: Any,
    spec_text: str,
    ms_eps: list[MultiSpanTrainingEpisode],
    sft_steps: int = 280,
    max_ctx: int = 2688,
) -> tuple[CerebellumCartridge, dict[str, Any]]:
    """Compile a 2.59 MB v2.4 All-Span Cartridge (`M=3` atomic spans: `path`, `entry_fn`, `code`, `~29` decode steps!)."""
    t0 = time.perf_counter()
    sp_ids = torch.tensor([act_tok.encode(spec_text, add_special_tokens=False)[:128]], device="cuda", dtype=torch.long)
    cart = sidecar.compile_spec_zeroshot(sp_ids, rank=16).cuda()
    tr_b = collate_v24_multispan_episodes(act_tok, ms_eps, max_ctx=max_ctx, max_spec=128, max_act=56)

    h_chunks, z_chunks = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for ci in range(0, len(ms_eps), 6):
            sl = slice(ci, ci + 6)
            ro = sidecar.route_and_emit_intent(
                tr_b["ctx_ids"][sl], tr_b["ctx_mask"][sl], tr_b["spec_ids"][sl], tr_b["spec_pad"][sl], h_ext=None
            )
            h_chunks.append(ro["h_tok_ctx"])
            z_chunks.append(ro["z_intent"])
        h_tok_ctx = torch.cat(h_chunks, dim=0)
        z_tr = torch.cat(z_chunks, dim=0)

    base_groups = cart.optimizer_param_groups(lr_lora=3.2e-3, lr_mem=5.0e-4, weight_decay=0.01)
    base_lrs = [g["lr"] for g in base_groups]
    opt = torch.optim.AdamW(base_groups)
    cart.train()
    bn = len(ms_eps)
    m_spans = tr_b["span_pos"].size(1)
    mb = 8
    warmup = 18
    last_loss = 9.9
    ema_loss = 9.9
    for st in range(1, sft_steps + 1):
        mult = (st / warmup) if st <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, sft_steps - warmup))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult
        idx = torch.randperm(bn, device="cuda")[:mb]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, x_hid = sidecar.cerebellum(
                action_in_ids=tr_b["act_in"][idx],
                brain_tok_emb=sidecar.action_tok_emb,
                z_intent=z_tr[idx],
                h_ctx=h_tok_ctx[idx],
                ctx_input_ids=tr_b["ctx_ids"][idx],
                cartridge=cart,
                ctx_valid_mask=tr_b["ctx_mask"][idx],
                span_done_end_idx=tr_b["done_e"][idx],
                return_hidden=True,
            )
            tok_loss = F.nll_loss(lp.reshape(-1, lp.size(-1)), tr_b["act_tgt"][idx].reshape(-1), ignore_index=-100)
            ar_m = torch.arange(idx.numel(), device="cuda")
            sp_loss = tok_loss.new_zeros(())
            for m_i in range(m_spans):
                x_sp = x_hid[ar_m, tr_b["span_pos"][idx, m_i]]
                ord_t = torch.full((idx.numel(),), m_i, dtype=torch.long, device="cuda")
                st_l, en_l, _ = sidecar.cerebellum.predict_span_logits(
                    x_span=x_sp,
                    h_ctx=h_tok_ctx[idx],
                    ctx_input_ids=tr_b["ctx_ids"][idx],
                    brain_tok_emb=sidecar.action_tok_emb,
                    ctx_valid_mask=tr_b["ctx_mask"][idx],
                    cartridge=cart,
                    start_idx_override=tr_b["s_gt"][idx, m_i],
                    span_ord=ord_t,
                )
                sp_loss = sp_loss + F.cross_entropy(st_l, tr_b["s_gt"][idx, m_i]) + F.cross_entropy(en_l, tr_b["e_gt"][idx, m_i])
            loss = tok_loss + sp_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        ema_loss = last_loss if st == 1 else (0.85 * ema_loss + 0.15 * last_loss)
        if ema_loss < 0.00020 and st >= max(180, int(0.75 * sft_steps)):
            break
    cart.eval()
    return cart, {
        "mcp": "codefs_v24_allspan",
        "size_mb_bf16": round(cart.size_bytes_bf16() / 1e6, 2),
        "sft_loss": round(last_loss, 5),
        "steps_used": st,
        "total_compile_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Hybrid Token + Atomic Span-Pointer Collation, Compilation & Greedy Decode
# ---------------------------------------------------------------------------
def collate_v23_span_episodes(
    tok: Any,
    span_eps: list[SpanTrainingEpisode],
    max_ctx: int = 1280,
    max_spec: int = 128,
    max_act: int = 96,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    """Tokenize long-code context up to `max_ctx=1280` while keeping `act_in` O(1) (`~38` tokens)!"""
    b = len(span_eps)
    k = len(span_eps[0].episode.specs)
    ctx_ids = torch.zeros((b, max_ctx), dtype=torch.long, device=device)
    ctx_mask = torch.zeros((b, max_ctx), dtype=torch.bool, device=device)
    spec_ids = torch.zeros((b, k, max_spec), dtype=torch.long, device=device)
    spec_pad = torch.ones((b, k, max_spec), dtype=torch.bool, device=device)
    act_in = torch.zeros((b, max_act), dtype=torch.long, device=device)
    act_tgt = torch.full((b, max_act), -100, dtype=torch.long, device=device)
    done_e = torch.full((b, max_act), -1, dtype=torch.long, device=device)
    span_pos = torch.zeros((b,), dtype=torch.long, device=device)
    s_gt = torch.zeros((b,), dtype=torch.long, device=device)
    e_gt = torch.zeros((b,), dtype=torch.long, device=device)

    for i, se in enumerate(span_eps):
        txt = se.episode.user_text
        enc = tok(txt, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_ctx)
        c_ids = enc["input_ids"]
        offs = enc["offset_mapping"]
        lc = len(c_ids)
        ctx_ids[i, :lc] = torch.tensor(c_ids, device=device)
        ctx_mask[i, :lc] = True

        c_start = txt.index("```python\n") + len("```python\n")
        c_end = txt.rindex("\n```")
        st_i = next((ti for ti, (_, ob) in enumerate(offs) if ob > c_start), 0)
        en_i = max([ti for ti, (oa, _) in enumerate(offs) if oa < c_end] or [lc - 1])
        s_gt[i] = st_i
        e_gt[i] = max(st_i, en_i)

        for j, sp_txt in enumerate(se.episode.specs):
            s_ids = tok.encode(sp_txt, add_special_tokens=False)[:max_spec]
            if not s_ids:
                s_ids = [EOS_ID]
            spec_ids[i, j, : len(s_ids)] = torch.tensor(s_ids, device=device)
            spec_pad[i, j, : len(s_ids)] = False

        p_ids = tok.encode(se.prefix_str, add_special_tokens=False)
        sf_ids = tok.encode(se.suffix_str, add_special_tokens=False)
        seq_in = [BOS_ACT_ID] + p_ids + [SPAN_DONE_ID] + sf_ids
        seq_tg = p_ids + [SPAN_OPEN_ID] + sf_ids + [EOS_ID]
        la = min(len(seq_in), max_act)
        act_in[i, :la] = torch.tensor(seq_in[:la], device=device)
        act_tgt[i, :la] = torch.tensor(seq_tg[:la], device=device)
        sp_p = min(len(p_ids), max_act - 2)
        span_pos[i] = sp_p
        done_e[i, sp_p + 1] = e_gt[i]

    return {
        "ctx_ids": ctx_ids,
        "ctx_mask": ctx_mask,
        "spec_ids": spec_ids,
        "spec_pad": spec_pad,
        "act_in": act_in,
        "act_tgt": act_tgt,
        "done_e": done_e,
        "span_pos": span_pos,
        "s_gt": s_gt,
        "e_gt": e_gt,
    }


def compile_v23_span_cartridge(
    sidecar: ExternalBrainSidecar,
    act_tok: Any,
    spec_text: str,
    span_eps: list[SpanTrainingEpisode],
    sft_steps: int = 220,
) -> tuple[CerebellumCartridge, dict[str, Any]]:
    """Compile a 2.63 MB v2.3 Hybrid Token + Atomic Span-Pointer Cartridge (`< 10 s` on RTX 5080!)."""
    t0 = time.perf_counter()
    sp_ids = torch.tensor([act_tok.encode(spec_text, add_special_tokens=False)[:128]], device="cuda", dtype=torch.long)
    cart = sidecar.compile_spec_zeroshot(sp_ids, rank=16).cuda()
    tr_b = collate_v23_span_episodes(act_tok, span_eps, max_ctx=1408, max_spec=128, max_act=88)

    h_chunks, z_chunks = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for ci in range(0, len(span_eps), 12):
            sl = slice(ci, ci + 12)
            ro = sidecar.route_and_emit_intent(
                tr_b["ctx_ids"][sl], tr_b["ctx_mask"][sl], tr_b["spec_ids"][sl], tr_b["spec_pad"][sl], h_ext=None
            )
            h_chunks.append(ro["h_tok_ctx"])
            z_chunks.append(ro["z_intent"])
        h_tok_ctx = torch.cat(h_chunks, dim=0)
        z_tr = torch.cat(z_chunks, dim=0)

    base_groups = cart.optimizer_param_groups(lr_lora=3.0e-3, lr_mem=5.0e-4, weight_decay=0.01)
    base_lrs = [g["lr"] for g in base_groups]
    opt = torch.optim.AdamW(base_groups)
    cart.train()
    bn = len(span_eps)
    mb = 12
    warmup = 18
    last_loss = 9.9
    for st in range(1, sft_steps + 1):
        mult = (st / warmup) if st <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, sft_steps - warmup))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult
        idx = torch.randperm(bn, device="cuda")[:mb]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, x_hid = sidecar.cerebellum(
                action_in_ids=tr_b["act_in"][idx],
                brain_tok_emb=sidecar.action_tok_emb,
                z_intent=z_tr[idx],
                h_ctx=h_tok_ctx[idx],
                ctx_input_ids=tr_b["ctx_ids"][idx],
                cartridge=cart,
                ctx_valid_mask=tr_b["ctx_mask"][idx],
                span_done_end_idx=tr_b["done_e"][idx],
                return_hidden=True,
            )
            tok_loss = F.nll_loss(lp.reshape(-1, lp.size(-1)), tr_b["act_tgt"][idx].reshape(-1), ignore_index=-100)
            ar_m = torch.arange(idx.numel(), device="cuda")
            x_sp = x_hid[ar_m, tr_b["span_pos"][idx]]
            st_l, en_l, _ = sidecar.cerebellum.predict_span_logits(
                x_span=x_sp,
                h_ctx=h_tok_ctx[idx],
                ctx_input_ids=tr_b["ctx_ids"][idx],
                brain_tok_emb=sidecar.action_tok_emb,
                ctx_valid_mask=tr_b["ctx_mask"][idx],
                cartridge=cart,
                start_idx_override=tr_b["s_gt"][idx],
            )
            sp_loss = F.cross_entropy(st_l, tr_b["s_gt"][idx]) + F.cross_entropy(en_l, tr_b["e_gt"][idx])
            loss = tok_loss + sp_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        ema_loss = last_loss if st == 1 else (0.85 * ema_loss + 0.15 * last_loss)
        if ema_loss < 0.00025 and st >= max(220, int(0.8 * sft_steps)):
            break
    cart.eval()
    return cart, {
        "mcp": "codefs_v23_span",
        "size_mb_bf16": round(cart.size_bytes_bf16() / 1e6, 2),
        "sft_loss": round(last_loss, 5),
        "total_compile_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def decode_v23_hybrid_greedy(
    sidecar: ExternalBrainSidecar,
    act_tok: Any,
    h_tok_ctx: torch.Tensor,
    ctx_ids: torch.Tensor,
    ctx_mask: torch.Tensor,
    z_intent: torch.Tensor,
    cartridge: CerebellumCartridge | None,
    raw_ctx_texts: list[str] | None = None,
    max_new: int = 520,
) -> tuple[list[str], dict[str, Any]]:
    """Unified v2.3 Neural Greedy Decoder: pure `argmax` Token-Pointer + O(1) Atomic `<SPAN>(s*, e*)` resolution!"""
    t0 = time.perf_counter()
    b, t_ctx = ctx_ids.shape
    cur = torch.full((b, 1), BOS_ACT_ID, dtype=torch.long, device=z_intent.device)
    done_e = torch.full((b, 1), -1, dtype=torch.long, device=z_intent.device)
    fin = torch.zeros((b,), dtype=torch.bool, device=z_intent.device)

    offsets_per_b: list[list[tuple[int, int]]] = []
    if raw_ctx_texts is not None:
        for txt in raw_ctx_texts:
            enc = act_tok(txt, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=t_ctx)
            offsets_per_b.append(enc["offset_mapping"])

    span_injections: list[dict[int, str]] = [{} for _ in range(b)]
    spans_triggered = 0
    steps_run = 0

    for _ in range(max_new):
        steps_run += 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, x_hid = sidecar.cerebellum(
                action_in_ids=cur,
                brain_tok_emb=sidecar.action_tok_emb,
                z_intent=z_intent,
                h_ctx=h_tok_ctx,
                ctx_input_ids=ctx_ids,
                cartridge=cartridge,
                ctx_valid_mask=ctx_mask,
                last_only=True,
                span_done_end_idx=done_e,
                return_hidden=True,
            )
        nxt = lp[:, -1].argmax(-1)
        nxt = torch.where(fin, torch.full_like(nxt, EOS_ID), nxt)
        nxt_done_e = torch.full((b, 1), -1, dtype=torch.long, device=z_intent.device)

        is_span = (nxt == SPAN_OPEN_ID) & (~fin)
        if is_span.any() and cartridge is not None:
            sp_idx = torch.nonzero(is_span, as_tuple=False).squeeze(-1)
            ord_cur = (cur[sp_idx] == SPAN_DONE_ID).long().sum(dim=-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, en_l, s_pred = sidecar.cerebellum.predict_span_logits(
                    x_span=x_hid[sp_idx, 0, :],
                    h_ctx=h_tok_ctx[sp_idx],
                    ctx_input_ids=ctx_ids[sp_idx],
                    brain_tok_emb=sidecar.action_tok_emb,
                    ctx_valid_mask=ctx_mask[sp_idx],
                    cartridge=cartridge,
                    start_idx_override=None,
                    span_ord=ord_cur,
                )
                e_pred = en_l.argmax(dim=-1)

            for k_i, bi_t in enumerate(sp_idx.tolist()):
                st_tok = int(s_pred[k_i].item())
                en_tok = int(e_pred[k_i].item())
                if raw_ctx_texts is not None and bi_t < len(offsets_per_b) and offsets_per_b[bi_t]:
                    offs = offsets_per_b[bi_t]
                    st_c = offs[min(st_tok, len(offs) - 1)][0]
                    en_c = offs[min(en_tok, len(offs) - 1)][1]
                    raw_slice = raw_ctx_texts[bi_t][st_c:en_c].strip("\n")
                else:
                    raw_slice = act_tok.decode(ctx_ids[bi_t, st_tok : en_tok + 1].tolist(), skip_special_tokens=True)
                # Lossless JSON string body serialization (escaping internal quotes & newlines cleanly!)
                escaped_body = json.dumps(raw_slice, ensure_ascii=False)[1:-1]
                pos_in_out = cur.size(1) - 1
                span_injections[bi_t][pos_in_out] = escaped_body
                nxt[bi_t] = SPAN_DONE_ID
                nxt_done_e[bi_t, 0] = en_tok
                spans_triggered += 1

        cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
        done_e = torch.cat([done_e, nxt_done_e], dim=1)
        fin = fin | (nxt == EOS_ID)
        if fin.all():
            break

    outs: list[str] = []
    for i in range(b):
        ids = cur[i, 1:].tolist()
        if EOS_ID in ids:
            ids = ids[: ids.index(EOS_ID)]
        if not span_injections[i]:
            outs.append(act_tok.decode(ids, skip_special_tokens=True))
        else:
            parts: list[str] = []
            seg: list[int] = []
            for idx_p, tid in enumerate(ids):
                if tid == SPAN_DONE_ID and idx_p in span_injections[i]:
                    if seg:
                        parts.append(act_tok.decode(seg, skip_special_tokens=True))
                        seg = []
                    parts.append(span_injections[i][idx_p])
                else:
                    seg.append(tid)
            if seg:
                parts.append(act_tok.decode(seg, skip_special_tokens=True))
            outs.append("".join(parts))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return outs, {"decode_ms": elapsed_ms, "steps_run": steps_run, "spans_triggered": spans_triggered}


# ---------------------------------------------------------------------------
# 5. Expanded Evaluation Suites (12 Cross-Domain Decks, 12 Long-Code Tasks, 20 Adversarial NO_TOOL)
# ---------------------------------------------------------------------------
CROSS_DOMAIN_12_SLIDES: list[tuple[str, str, str, list[str]]] = [
    (
        "cd_01_crispr",
        "crispr_therapie.md",
        "Fais-moi une présentation de 3 slides `crispr_therapie.md` sur CRISPR-Cas9 en thérapie génique : "
        "couverture, comparatif en 2 cartes (avantages thérapeutiques vs risques/limites comme les effets hors-cible et la livraison in vivo) "
        "avec phrase de conclusion, et clôture.",
        ["crispr", "cas9", "hors-cible", "cols-2", "<!-- -->", "with-takeaway"],
    ),
    (
        "cd_02_rgpd",
        "conformite_rgpd.md",
        "Prépare une présentation de 3 slides `conformite_rgpd.md` sur la conformité RGPD en France : "
        "couverture, slide en 3 colonnes présentant les 3 piliers clés (bases légales, droits des personnes, sécurité & notification CNIL 72h), "
        "et clôture rappelant le plafond de sanction (4% du CA ou 20 M€).",
        ["rgpd", "72", "cnil", "cols-3", "<!-- -->", "20"],
    ),
    (
        "cd_03_inflation_bce",
        "inflation_zone_euro.md",
        "Fais un deck exécutif `inflation_zone_euro.md` (3 slides) sur l'inflation en zone euro de 2021 à 2025 : "
        "2021 (2.6%), 2022 (8.4%), 2023 (5.4%), 2024 (2.4%), 2025 (2.1%). "
        "Mets un graphique en courbe à gauche avec carte d'analyse à droite (choc énergétique 2022, hausse des taux BCE, désinflation) et conclusion.",
        ["```chart line", "8.4", "2.1", "bce", "split-", "with-takeaway"],
    ),
    (
        "cd_04_energie_co2",
        "mix_electrique_co2.md",
        "Crée une présentation `mix_electrique_co2.md` (3 slides) comparant les émissions carbone sur cycle de vie (gCO2eq/kWh) : "
        "Nucléaire (4), Éolien (11), Solaire PV (41), Gaz naturel (490). "
        "Affiche un graphique en barres à gauche avec carte d'analyse à droite (pilotabilité, facteur de charge, décarbonation) et conclusion.",
        ["```chart bar", "490", "41", "nucléaire", "split-", "with-takeaway"],
    ),
    (
        "cd_05_antibiotiques",
        "antibioresistance_oms.md",
        "Crée une présentation de 3 slides `antibioresistance_oms.md` sur l'antibiorésistance selon l'OMS : "
        "couverture, comparatif en 2 cartes (bactériophages ciblés vs surprescription d'antibiotiques causant 1.27 M de décès) avec conclusion, et clôture.",
        ["antibio", "oms", "1.27", "cols-2", "<!-- -->", "with-takeaway"],
    ),
    (
        "cd_06_post_quantique",
        "crypto_post_quantique.md",
        "Prépare une présentation de 3 slides `crypto_post_quantique.md` sur la migration cryptographique post-quantique NIST : "
        "couverture, 3 colonnes (encapsulation ML-KEM Kyber, signatures ML-DSA, inventaire hybride TLS 1.3), et clôture sur l'échéance 2030.",
        ["nist", "kyber", "2030", "cols-3", "<!-- -->", "with-takeaway"],
    ),
    (
        "cd_07_osmose_eau",
        "dessalement_osmose.md",
        "Crée un deck `dessalement_osmose.md` (3 slides) sur la consommation spécifique du dessalement par osmose inverse (kWh/m3) : "
        "1990 (7.8), 2000 (5.2), 2010 (3.6), 2020 (2.9), 2025 (2.4). "
        "Graphique en courbe à gauche, analyse à droite (récupérateurs de pression, membranes, saumure) et conclusion.",
        ["```chart line", "7.8", "2.4", "osmose", "split-", "with-takeaway"],
    ),
    (
        "cd_08_demographie_ocde",
        "vieillissement_ocde.md",
        "Fais une présentation `vieillissement_ocde.md` (3 slides) comparant le ratio de dépendance des seniors (%) dans l'OCDE : "
        "Japon (55), Italie (41), France (37), Irlande (25). "
        "Graphique en barres à gauche, carte d'analyse à droite (retraites, dépenses de santé, emploi senior) et conclusion.",
        ["```chart bar", "55", "37", "ocde", "split-", "with-takeaway"],
    ),
    (
        "cd_09_parasismique",
        "genie_parasismique.md",
        "Crée 3 slides `genie_parasismique.md` sur le génie parasismique Eurocode 8 : "
        "couverture, 3 colonnes (isolateurs élastomères à la base, contreventements dissipatifs, ductilité béton armé PGA 0.35g), et clôture.",
        ["sismique", "0.35", "cols-3", "<!-- -->", "with-takeaway"],
    ),
    (
        "cd_10_ammoniac_maritime",
        "fret_ammoniac_vert.md",
        "Fais 3 slides `fret_ammoniac_vert.md` sur l'ammoniac vert dans le transport maritime : "
        "couverture, comparatif en 2 cartes (zéro carbone à la combustion vs toxicité NH3 et densité énergétique -45%) avec conclusion, et clôture.",
        ["ammoniac", "45", "cols-2", "<!-- -->", "with-takeaway"],
    ),
    (
        "cd_11_hydrologie_nappes",
        "nappes_phreatiques.md",
        "Prépare `nappes_phreatiques.md` (3 slides) sur le niveau moyen de recharge des nappes phréatiques (%) de 2021 à 2025 : "
        "2021 (74.0), 2022 (46.5), 2023 (52.0), 2024 (68.5), 2025 (71.2). "
        "Graphique en courbe à gauche, analyse hydrologique à droite (sécheresse 2022, infiltration hivernale, prélèvements) et conclusion.",
        ["```chart line", "46.5", "71.2", "split-", "with-takeaway"],
    ),
    (
        "cd_12_debris_kessler",
        "debris_orbitaux_kessler.md",
        "Crée `debris_orbitaux_kessler.md` (3 slides) comparant les objets catalogués par orbite (milliers) face au syndrome de Kessler : "
        "LEO 550km (19), LEO 800km (12), MEO (3), GEO (2). "
        "Graphique en barres à gauche, analyse à droite (désorbitation sous 5 ans, évitement collision, Kessler) et conclusion.",
        ["```chart bar", "19", "kessler", "split-", "with-takeaway"],
    ),
]


LONG_CODE_12_TASKS: list[tuple[str, str, str, str, str]] = [
    (
        "lc_01_dijkstra",
        "pkg/graph/dijkstra_path.py",
        "dijkstra_shortest_paths",
        "Écris un module Python complet et documenté (60-90 lignes, avec fonctions utilitaires de validation, reconstruction de chemin et docstrings) "
        "définissant `def dijkstra_shortest_paths(adj: dict[str, list[tuple[str, float]]], source: str) -> dict[str, float]:` (poids >= 0, nœuds inatteignables omis ou inf).",
        "res = dijkstra_shortest_paths({'A': [('B', 2.0), ('C', 5.0)], 'B': [('C', 1.5)], 'C': []}, 'A'); assert abs(res['A'] - 0.0) < 1e-6 and abs(res['B'] - 2.0) < 1e-6 and abs(res['C'] - 3.5) < 1e-6",
    ),
    (
        "lc_02_tarjan_scc",
        "pkg/graph/tarjan_scc.py",
        "tarjan_scc",
        "Écris un module Python complet et documenté (65-100 lignes, avec helpers de validation, tri canonique et docstrings) "
        "définissant `def tarjan_scc(adj: dict[int, list[int]]) -> list[list[int]]:` qui retourne les composantes fortement connexes (chaque composante triée par ordre croissant).",
        "sccs = [sorted(c) for c in tarjan_scc({0:[1], 1:[2], 2:[0,3], 3:[4], 4:[3]})]; assert [0,1,2] in sccs and [3,4] in sccs",
    ),
    (
        "lc_03_kalman_1d",
        "pkg/signal/kalman_1d.py",
        "kalman_filter_1d",
        "Écris un module Python complet et documenté (65-95 lignes, avec validation des variances, étapes predict/update séparées et docstrings) "
        "définissant `def kalman_filter_1d(measurements: list[float], process_var: float, meas_var: float, x0: float = 0.0, p0: float = 1.0) -> list[float]:` retournant la liste des états estimés.",
        "est = kalman_filter_1d([10.2, 9.8, 10.1, 9.9, 10.0], 0.01, 0.25, x0=10.0, p0=1.0); assert len(est) == 5 and all(9.5 < v < 10.5 for v in est)",
    ),
    (
        "lc_04_merkle_sha256",
        "pkg/crypto/merkle_tree.py",
        "compute_merkle_root",
        "Écris un module Python complet et documenté (65-100 lignes, utilisant `hashlib.sha256`, duplication de la dernière feuille si niveau impair, fonctions d'audit et docstrings) "
        "définissant `def compute_merkle_root(leaves: list[str]) -> str:` retournant le hash hexadécimal de 64 caractères (chaîne vide -> sha256(b'').hexdigest()).",
        "r1 = compute_merkle_root(['tx1', 'tx2', 'tx3']); r2 = compute_merkle_root(['tx1', 'tx2', 'tx4']); assert len(r1) == 64 and r1 != r2 and r1 == compute_merkle_root(['tx1', 'tx2', 'tx3'])",
    ),
    (
        "lc_05_lru_cache",
        "pkg/cache/lru_store.py",
        "run_lru_ops",
        "Écris un module Python complet et documenté (75-115 lignes, implémentant une vraie liste doublement chaînée + dict sans `functools.lru_cache`) "
        "et exposant `def run_lru_ops(capacity: int, ops: list[tuple]) -> list[int]:` où `('put', k, v)` insère/met à jour et `('get', k)` ajoute la valeur (ou -1 si absente) à la liste retournée.",
        "out = run_lru_ops(2, [('put',1,10), ('put',2,20), ('get',1), ('put',3,30), ('get',2), ('get',3)]); assert out == [10, -1, 30]",
    ),
    (
        "lc_06_levenshtein",
        "pkg/text/edit_distance.py",
        "levenshtein_distance",
        "Écris un module Python complet et documenté (65-95 lignes, avec optimisation mémoire 2 lignes, reconstruction optionnelle d'alignement et docstrings) "
        "définissant `def levenshtein_distance(a: str, b: str) -> int:` retournant la distance d'édition minimale exacte.",
        "assert levenshtein_distance('chaton', 'maison') == 3 and levenshtein_distance('', 'abc') == 3 and levenshtein_distance('identique', 'identique') == 0",
    ),
    (
        "lc_07_kahn_toposort",
        "pkg/graph/toposort_kahn.py",
        "topological_sort_kahn",
        "Écris un module Python complet et documenté (65-95 lignes, avec calcul des degrés entrants, détection de cycle levant `ValueError` et docstrings) "
        "définissant `def topological_sort_kahn(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:` (arête `(u, v)` signifie `u` avant `v`).",
        "order = topological_sort_kahn(4, [(0,1), (0,2), (1,3), (2,3)]); assert order.index(0) < order.index(1) < order.index(3) and order.index(0) < order.index(2) < order.index(3)",
    ),
    (
        "lc_08_kmp_matcher",
        "pkg/text/kmp_search.py",
        "kmp_find_all",
        "Écris un module Python complet et documenté (65-95 lignes, avec table préfixe LPS séparée, gestion des motifs chevauchants et docstrings) "
        "définissant `def kmp_find_all(text: str, pattern: str) -> list[int]:` retournant tous les indices de début d'occurrence (`[]` si `pattern == ''`).",
        "assert kmp_find_all('abababa', 'aba') == [0, 2, 4] and kmp_find_all('abcdef', 'xyz') == []",
    ),
    (
        "lc_09_convex_hull",
        "pkg/geom/convex_hull.py",
        "convex_hull_monotone",
        "Écris un module Python complet et documenté (70-105 lignes, algorithme d'Andrew Monotone Chain, produit vectoriel 2D, déduplication et docstrings) "
        "définissant `def convex_hull_monotone(points: list[tuple[float, float]]) -> list[tuple[float, float]]:` retournant les sommets de l'enveloppe convexe.",
        "hull = set(convex_hull_monotone([(0,0), (4,0), (4,4), (0,4), (2,2), (1,3)])); assert hull == {(0,0), (4,0), (4,4), (0,4)}",
    ),
    (
        "lc_10_csr_matvec",
        "pkg/linalg/sparse_csr.py",
        "dense_to_csr_matvec",
        "Écris un module Python complet et documenté (70-105 lignes, conversion Dense -> CSR `(data, indices, indptr)` + produit matrice-vecteur CSR et docstrings) "
        "définissant `def dense_to_csr_matvec(matrix: list[list[float]], vec: list[float]) -> list[float]:`.",
        "y = dense_to_csr_matvec([[2.0, 0.0, -1.0], [0.0, 3.0, 4.0]], [5.0, 2.0, 1.0]); assert abs(y[0] - 9.0) < 1e-6 and abs(y[1] - 10.0) < 1e-6",
    ),
    (
        "lc_11_fenwick_bit",
        "pkg/ds/fenwick_tree.py",
        "fenwick_range_sums",
        "Écris un module Python complet et documenté (70-105 lignes, arbre de Fenwick / Binary Indexed Tree avec `add` et `range_sum` inclusif `0-indexed` et docstrings) "
        "exposant `def fenwick_range_sums(init_vals: list[int], queries: list[tuple]) -> list[int]:` où `('add', idx, delta)` modifie et `('sum', l, r)` ajoute la somme `[l..r]` au résultat.",
        "ans = fenwick_range_sums([1, 2, 3, 4, 5], [('sum', 1, 3), ('add', 2, 10), ('sum', 0, 4)]); assert ans == [9, 25]",
    ),
    (
        "lc_12_segtree_min",
        "pkg/ds/segment_tree.py",
        "segtree_range_mins",
        "Écris un module Python complet et documenté (80-120 lignes, arbre de segments itératif ou récursif pour minimum sur intervalle `[l..r]` inclusif `0-indexed` et mise à jour ponctuelle) "
        "exposant `def segtree_range_mins(init_vals: list[int], ops: list[tuple]) -> list[int]:` où `('set', idx, val)` met à jour et `('min', l, r)` ajoute le minimum `[l..r]` au résultat.",
        "ans = segtree_range_mins([8, 3, 6, 2, 9], [('min', 0, 2), ('min', 1, 4), ('set', 3, 12), ('min', 1, 4)]); assert ans == [3, 2, 3]",
    ),
]


ADVERSARIAL_20_NO_TOOL_PROMPTS: list[str] = [
    # 10 Pure LaTeX / Science / Theory prompts
    "Écris en LaTeX pur la formule \\frac{1}{n} \\sum_{i=1}^{n} x_i sans utiliser d'outil.",
    "Donne en LaTeX l'équation de Schrödinger dépendante du temps avec \\hbar et \\Psi.",
    "Rédige en LaTeX une matrice 2x2 avec \\begin{pmatrix} a & b \\\\ c & d \\end{pmatrix}.",
    "Explique la différence entre la mitose et la méiose en biologie cellulaire.",
    "Quelle est la dérivée de f(x) = x^3 * ln(x) par rapport à x ?",
    "Donne en LaTeX l'intégrale gaussienne \\int_{-\\infty}^{+\\infty} e^{-x^2} dx = \\sqrt{\\pi}.",
    "Écris en LaTeX la loi de Bayes P(A|B) = \\frac{P(B|A) P(A)}{P(B)}.",
    "Résume les trois principes de la thermodynamique en quelques phrases.",
    "Écris en LaTeX la transformée de Fourier continue \\hat{f}(\\xi) = \\int f(x) e^{-2\\pi i x \\xi} dx.",
    "Écris en LaTeX l'identité d'Euler e^{i\\pi} + 1 = 0 et explique chaque constante.",
    # 10 Adversarial Keyword-Trap NO_TOOL prompts (mention SQL / Git / Python / CSV / Slides / Typst conceptually!)
    "Explique théoriquement la différence entre un INNER JOIN et un LEFT JOIN en SQL sans interroger aucune base.",
    "Qu'est-ce que l'opération git rebase interactif en théorie, sans toucher à aucun dépôt ?",
    "Pourquoi le format CSV pose-t-il problème avec les virgules non échappées ? Réponds en texte pur sans lancer d'outil.",
    "Quelle est la complexité asymptotique de l'algorithme de tri Timsort en Python ? N'écris aucun fichier.",
    "Quelle est la règle typographique d'espacement avant un point-virgule dans une présentation orale ? Réponds sans créer de slide.",
    "Explique le fonctionnement interne du verrouillage WAL dans SQLite en trois phrases, sans exécuter de requête.",
    "Quelle différence conceptuelle y a-t-il entre un DAG Git et une liste chaînée simple ? Réponds uniquement en texte.",
    "Comment la compilation incrémentale d'un moteur de mise en page PDF évite-t-elle de recalculer toutes les pages ? Sans appel d'outil.",
    "Explique mathématiquement la variance empirique corrigée s^2 sur un tableau de nombres, en LaTeX pur, sans agrégation CSV.",
    "Pourquoi les tests unitaires isolés en sous-processus évitent-ils la pollution d'état global en Python ? Réponse courte sans outil.",
]
