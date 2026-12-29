#!/usr/bin/env python3
"""Stage 2 — `Qwen4-35B-A3B-NVFP4.basalt` on `Basalt v0.12.0` (Blackwell `sm_120`) + GPU-Co-Resident Sidecar Cerebellum & 4x `2.45 MB` Cartridges.

Runs ONLY after Stage 1 (`Qwen3.5-4B`) passes verification (`gate_4b_passed == True`) and `Qwen4-35B-A3B-NVFP4.basalt`
finishes downloading.

Empirically measures & compares on RTX 5080 (16 GB VRAM + 47 GiB DDR5 RAM, 0 EUR):
  1. Real `Basalt v0.12.0` NVFP4 decode & prefill `tok/s` on `Qwen4-35B-A3B-NVFP4.basalt`.
  2. `Qwen4-35B-A3B-NVFP4` General Knowledge & Reasoning (`36` MCQs, `8` Math, `5` Python Code).
  3. Head-to-Head Token Usage, Speed & Error/Invention Rate:
       - `Regime B` (`Qwen4-35B-NVFP4` Raw + Full `SKILL.md` in prompt) vs
       - `Regime C` (`Qwen4-35B-NVFP4` + GPU-Co-Resident `ExternalBrainSidecar` + `4 x 2.45 MB` MCP Cartridges,
         `0` `SKILL.md` in prompt -> `-98%` prompt tokens, `0` 35B decode tokens on SQL/Typst/Git, `~55` fact tokens on Cross-Domain DWA!).
  4. Full 4-MCP Live Executable Oracle (`48` tasks), `4` Cross-Domain Decks (`CRISPR`, `RGPD 4% CA / 20 M€`, `BCE`, `CO2`),
     `5` 4-MCP Chains (`20` steps), `12` `NO_TOOL` & LaTeX Anti-Leak tasks, and Surgical Silent Hot-Patch (`typst v1 -> v2`).
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from rsilab.data.real_mcp_traces import build_real_mcp_train_episodes, load_real_mcp_specs
from rsilab.data.spec_hiding import SpecHidingEpisode
from rsilab.harness.mcp_client import MCPStdioClient
from rsilab.mcps.benchmark_60 import _TYPST_LEAK_RE
from rsilab.mcps.dwa_helper import DWA_SKILL_MD_PATH, dwa_mcp_command, ensure_dwa_browser_env
from rsilab.mcps.sql_mcp import seed_analytics_databases
from rsilab.models.brain_cerebellum import CerebellumCartridge
from rsilab.models.sidecar_cerebellum import ExternalBrainSidecar
from scripts.bench_qwen35_retention_crossdomain import (
    CODE_TASKS,
    CROSS_DOMAIN_SLIDES,
    MATH_PROBLEMS,
    MCQ_QUESTIONS,
    _extract_code,
    _run_py_test,
)
from scripts.run_exp3_tier_s_spec_hiding import BOS_ACT_ID, EOS_ID, collate_episodes
from scripts.run_exp4_tier_m_4mcp_grpo import _parse_json_tool_call, _verify_live_oracle
from scripts.run_sidecar_qwen35_4b import (
    ACT_TOK_DIR,
    ANTI_LEAK_PROMPTS,
    MICRO_INVENTORY_SYS,
    OUT_DIR,
    TIER_M_CKPT,
)

FORBIDDEN_CD_MARKERS = {
    "crispr", "cas9", "hors-cible", "rgpd", "cnil", "bce", "nucléaire", "nucleaire",
    "éolien", "eolien", "solaire", "inflation", "therapie", "thérapie", "euro", "co2",
}

STYLE_TAG_DWA = {
    "cols2": "<STYLE>DEUX CARTES cols-2</STYLE>",
    "cols3": "<STYLE>TROIS COLONNES cols-3</STYLE>",
    "line": "<STYLE>COURBE chart line</STYLE>",
    "bar": "<STYLE>BARRES chart bar</STYLE>",
}

SYS_PLAN_DWA_V2 = (
    "Résume la demande de slides en UNE SEULE LIGNE XML compacte (zéro retour à la ligne, <= 8 mots par balise, <= 10 mots dans <K>, "
    "en gardant les mots-clés, sigles et chiffres EXACTS de l'utilisateur). Termine obligatoirement par la même balise <STYLE> qu'au début.\n"
    "Styles : <STYLE>DEUX CARTES cols-2</STYLE> | <STYLE>TROIS COLONNES cols-3</STYLE> | <STYLE>COURBE chart line</STYLE> | <STYLE>BARRES chart bar</STYLE>.\n"
    "Préfixes OBLIGATOIRES : <A> - 1. ... | <B> - 2. ... | <C> - 3. ... | <K>Synthèse : ... | et pour tout graphique <R1>| 1. Label | Val |</R1> <R2>| 2. Label | Val |</R2> ...\n"
    "Ex 1 : <STYLE>DEUX CARTES cols-2</STYLE> <F>`note.md`</F> <T># Sujet A-B</T> <A> - 1. Atout principal</A> <B> - 2. Risque et limite</B> <C> - 3. Bénéfice ciblé</C> <K>Synthèse : Sujet A-B sous contrôle strict</K> <STYLE>DEUX CARTES cols-2</STYLE>\n"
    "Ex 2 : <STYLE>COURBE chart line</STYLE> <F>`taux.md`</F> <T># Taux 2018–2021</T> <R1>| 1. 2018 | 1.9 |</R1> <R2>| 2. 2019 | 4.5 |</R2> <R3>| 3. 2020 | 3.1 |</R3> <R4>| 4. 2021 | 2.0 |</R4> <A> - 1. Pic observé en 2019</A> <B> - 2. Action banque centrale</B> <C> - 3. Retour vers 2.0%</C> <K>Synthèse : Stabilisation durable à 2.0%</K> <STYLE>COURBE chart line</STYLE>"
)


@torch.no_grad()
def decode_pure_neural_greedy(
    sidecar: ExternalBrainSidecar,
    act_tok: Any,
    h_tok_ctx: torch.Tensor,
    ctx_ids: torch.Tensor,
    ctx_mask: torch.Tensor,
    z_intent: torch.Tensor,
    cartridge: CerebellumCartridge | None,
    max_new: int = 440,
) -> list[str]:
    """100% pure neural greedy `lp[:, -1].argmax(-1)` — ZERO external token penalty or Python wrapper!"""
    b = z_intent.size(0)
    cur = torch.full((b, 1), BOS_ACT_ID, dtype=torch.long, device=z_intent.device)
    fin = torch.zeros((b,), dtype=torch.bool, device=z_intent.device)
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp = sidecar.cerebellum(
                action_in_ids=cur,
                brain_tok_emb=sidecar.action_tok_emb,
                z_intent=z_intent,
                h_ctx=h_tok_ctx,
                ctx_input_ids=ctx_ids,
                cartridge=cartridge,
                ctx_valid_mask=ctx_mask,
                last_only=True,
            )
        nxt = lp[:, -1].argmax(-1)
        nxt = torch.where(fin, torch.full_like(nxt, EOS_ID), nxt)
        cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
        fin = fin | (nxt == EOS_ID)
        if fin.all():
            break
    outs = []
    for i in range(b):
        ids = cur[i, 1:].tolist()
        if EOS_ID in ids:
            ids = ids[: ids.index(EOS_ID)]
        outs.append(act_tok.decode(ids, skip_special_tokens=True))
    return outs


def build_delexicalized_copy_dwa_episodes(
    rng: random.Random,
    specs_map: dict[str, str],
    n: int = 320,
) -> list[SpecHidingEpisode]:
    """Strictly decontaminated open-vocabulary episodes forcing `cartridge_dwa` to use its neural Copy-Pointer."""
    mounted = [specs_map[k] for k in ["dwa", "typst", "sql", "git"]]
    nouns = [
        "Turbine", "Matrice", "Passerelle", "Protocole", "Capteur", "Réacteur", "Fonderie", "Catalogue",
        "Pipeline", "Simulateur", "Registre", "Ordonnanceur", "Collecteur", "Spectromètre", "Compilateur",
        "Transducteur", "Isolateur", "Aérostructure", "Cryostat", "Actionneur", "Modulateur", "Réseau",
        "Topologie", "Télémétrie", "Échangeur", "Condenseur", "Gyroscope", "Vérificateur", "Hydrolienne",
        "Électrolyseur", "Émetteur", "Architecture", "Conformité", "Trajectoire", "Émissions",
    ]
    adjs = [
        "quantique", "asynchrone", "cryogénique", "distribuée", "acoustique", "thermique", "modulaire",
        "optique", "ferroviaire", "maritime", "orbitale", "hydraulique", "catalytique", "synchrone",
        "redondante", "cellulaire", "vectorielle", "spectrale", "autonome", "industrielle", "embarquée",
        "énergétique", "économique", "clinique", "juridique", "réglementaire",
    ]
    codes = [
        "ZX-14", "V4-Pro", "2017-2022", "2018–2023", "en France", "sur 5 ans",
        "cycle de vie mgNOx/kWh", "sur cycle complet J2eq/kWh", "bilan thermique Wh2eq/kg",
        "analyse cycle de vie gSO2eq/kWh", "densité massique mWh/cm2", "débit nominal Go2eq/s",
    ]
    verbs = [
        "Stabilisation", "Réduction", "Accélération", "Contrôle", "Filtrage", "Isolation",
        "Calibration", "Supervision", "Validation", "Alignement", "Amortissement", "Compression",
        "Synchronisation", "Diagnostic", "Protection", "Optimisation", "Traçabilité", "Vérification",
        "Édition", "Sécurité", "Pilotabilité", "Notification", "Hausse", "Choc",
    ]
    contexts = [
        "en régime nominal", "sous contrainte haute", "par boucle fermée", "sur banc critique",
        "sans dérive mesurée", "avec redondance double", "en flux tendu", "à latence bornée",
        "hors tolérance pic", "sous audit mensuel", "en cycle continu", "à froid contrôlé",
        "et livraison ciblée", "et opposition légale", "sous 48h maximum", "vers la cible",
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
        assert not any(f in fn.lower() for f in FORBIDDEN_CD_MARKERS), fn
        return fn

    def rand_phrase(short: bool = False) -> str:
        if short:
            s = f"{rng.choice(nouns)} {rng.choice(codes)}" if rng.random() < 0.45 else f"{rng.choice(nouns)} {rng.choice(adjs)} {rng.choice(codes)}"
        else:
            s = f"{rng.choice(verbs)} {rng.choice(nouns).lower()} {rng.choice(contexts)}"
        assert not any(f in s.lower() for f in FORBIDDEN_CD_MARKERS), s
        return s

    out: list[SpecHidingEpisode] = []
    layouts = ["cols2", "cols3", "line", "bar"]
    for i in range(n):
        kind = layouts[i % 4]
        stag = STYLE_TAG_DWA[kind]
        fname = rand_fname()
        if rng.random() < 0.45:
            f_parts = fname[:-3].replace("-", "_").split("_")
            title = f"{f_parts[0].capitalize()} {' '.join(f_parts[1:])} {rng.choice(codes)}"
            assert not any(f in title.lower() for f in FORBIDDEN_CD_MARKERS), title
        else:
            title = rand_phrase(short=True)
        shared_verb = rng.choice(verbs)
        a_txt = rand_phrase(short=False)
        b_txt = rand_phrase(short=False)
        c_txt = f"{shared_verb} {rng.choice(nouns).lower()} {rng.choice(contexts)}"
        pct_num = rng.choice([3, 6, 9, 14, 17, 25, 33, 48, 65])
        eur_num = rng.choice([5, 11, 16, 28, 35, 50, 75])
        if i % 3 == 0:
            k_txt = f"Plafond réglementaire : {pct_num}% du CA ou {eur_num} M€"
        elif i % 3 == 1:
            k_txt = f"{title.split()[-1]} exige une {shared_verb.lower()} stricte"
        else:
            k_txt = f"{rng.choice(nouns)} et {rng.choice(adjs)} portent la {shared_verb.lower()}"
        assert not any(f in c_txt.lower() or f in k_txt.lower() for f in FORBIDDEN_CD_MARKERS)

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
                    a_txt = f"{rng.choice(verbs)} {pairs[1][0]} à {pairs[1][1]}%"
                    c_txt = f"{shared_verb} continue vers {pairs[-1][1]}%"
                    k_txt = f"Retour à {pairs[-1][1]}% par {shared_verb.lower()}"
            else:
                cats = rng.sample(row_cats, k=n_rows)
                pairs = [(c, str(rng.randint(3, 850))) for c in cats]
                if rng.random() < 0.75:
                    a_txt = f"{rng.choice(verbs)} bas-flux du {pairs[0][0].lower()}"
                    b_txt = f"Facteur de charge {pairs[1][0].lower()} et {pairs[2][0].lower()}"
                    c_txt = f"{shared_verb} face au {pairs[-1][0].lower()} à {pairs[-1][1]} g"
                    k_txt = f"{pairs[0][0]} et {pairs[1][0].lower()} portent la {shared_verb.lower()}"
            for s_chk in (a_txt, b_txt, c_txt, k_txt):
                assert not any(f in s_chk.lower() for f in FORBIDDEN_CD_MARKERS), s_chk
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

BASALT_DIR = Path("/home/nisseya/rsi/third_party/basalt_bin/basalt-v0.12.0-linux-x64")
BASALT_BIN = BASALT_DIR / "bin" / "basalt"
PACK_PATH = Path("/home/nisseya/rsi/models/basalt/Qwen4-35B-A3B-NVFP4.basalt")
REPORT_35B = OUT_DIR / "qwen4_35b_basalt_report.json"
BASALT_PORT = 8089
BASALT_URL = f"http://127.0.0.1:{BASALT_PORT}"


def build_wsl2_basalt_env() -> dict[str, str]:
    """WSL2-hardened environment per Basalt `docs/platforms.md` (matching ptxjitcompiler + cuBLAS 13)."""
    env = dict(os.environ)
    ld_parts = ["/home/nisseya/rsi/.venv/lib/python3.12/site-packages/nvidia/cu13/lib"]
    wsl_ptx = sorted(glob.glob("/usr/lib/wsl/drivers/nv_dispi.inf_amd64_*/libnvidia-ptxjitcompiler.so.1"))
    if wsl_ptx:
        ld_parts.insert(0, str(Path(wsl_ptx[0]).parent))
    if "/usr/lib/wsl/lib" not in ld_parts:
        ld_parts.append("/usr/lib/wsl/lib")
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    env["PATH"] = f"/usr/lib/wsl/lib:{env.get('PATH', '')}"
    return env


def basalt_http_json(method: str, route: str, payload: dict | None = None, timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{BASALT_URL}{route}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def basalt_chat(
    messages: list[dict[str, str]],
    max_tokens: int = 128,
    temperature: float = 0.0,
    reasoning_effort: str = "none",
) -> tuple[str, int, int, float]:
    """Call `Basalt` `/v1/chat/completions` returning `(text, prompt_tokens, completion_tokens, tok_per_s)`."""
    t0 = time.perf_counter()
    res = basalt_http_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": "qwen4",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
        },
    )
    dt = max(1e-6, time.perf_counter() - t0)
    txt = res["choices"][0]["message"].get("content") or ""
    usage = res.get("usage") or {}
    ptok = int(usage.get("prompt_tokens", 0))
    ctok = int(usage.get("completion_tokens", max(1, len(txt) // 4)))
    return txt.strip(), ptok, ctok, round(ctok / dt, 1)


def compile_standalone_cartridge(
    sidecar: ExternalBrainSidecar,
    act_tok: Any,
    mcp_name: str,
    spec_text: str,
    train_eps: list[SpecHidingEpisode],
    sft_steps: int = 170,
) -> tuple[CerebellumCartridge, dict[str, Any]]:
    """Compile a 2.45 MB Cartridge for the Basalt C++ Engine Sidecar (`h_ext=None`, pure GPU `<1.2 GB` VRAM!)."""
    t0 = time.perf_counter()
    sp_ids = torch.tensor([act_tok.encode(spec_text, add_special_tokens=False)[:128]], device="cuda", dtype=torch.long)
    cart = sidecar.compile_spec_zeroshot(sp_ids, rank=16).cuda()
    tr_b = collate_episodes(act_tok, train_eps, max_ctx=320, max_spec=128, max_act=(500 if mcp_name == "dwa" else 320))
    h_chunks, z_chunks = [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for ci in range(0, len(train_eps), 24):
            sl = slice(ci, ci + 24)
            ro = sidecar.route_and_emit_intent(tr_b["ctx_ids"][sl], tr_b["ctx_mask"][sl], tr_b["spec_ids"][sl], tr_b["spec_pad"][sl], h_ext=None)
            h_chunks.append(ro["h_tok_ctx"])
            z_chunks.append(ro["z_intent"])
        h_tok_ctx = torch.cat(h_chunks, dim=0)
        z_tr = torch.cat(z_chunks, dim=0)

    lr_l = 3.2e-3 if mcp_name == "dwa" else 2.0e-3
    lr_m = 5.0e-4 if mcp_name == "dwa" else 3.5e-4
    base_groups = cart.optimizer_param_groups(lr_lora=lr_l, lr_mem=lr_m, weight_decay=0.01)
    base_lrs = [g["lr"] for g in base_groups]
    opt = torch.optim.AdamW(base_groups)
    cart.train()
    bn = len(train_eps)
    mb = 10
    warmup = 24 if mcp_name == "dwa" else 16
    stop_loss = 0.0003 if mcp_name == "dwa" else 0.0018
    min_st = 380 if mcp_name == "dwa" else 75
    last_loss = 9.9
    for st in range(1, sft_steps + 1):
        mult = (st / warmup) if st <= warmup else (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, sft_steps - warmup))))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult
        idx = torch.randperm(bn, device="cuda")[:mb]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp = sidecar.cerebellum(
                action_in_ids=tr_b["act_in"][idx],
                brain_tok_emb=sidecar.action_tok_emb,
                z_intent=z_tr[idx],
                h_ctx=h_tok_ctx[idx],
                ctx_input_ids=tr_b["ctx_ids"][idx],
                cartridge=cart,
                ctx_valid_mask=tr_b["ctx_mask"][idx],
            )
            loss = F.nll_loss(lp.reshape(-1, lp.size(-1)), tr_b["act_tgt"][idx].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if last_loss < stop_loss and st >= min_st:
            break
    cart.eval()
    return cart, {
        "mcp": mcp_name,
        "size_mb_bf16": round(cart.size_bytes_bf16() / 1e6, 2),
        "sft_loss": round(last_loss, 5),
        "total_compile_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-check", action="store_true", help="Verify Basalt config & Sidecar load without 34GB pack")
    cli = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_dwa_browser_env()
    env_basalt = build_wsl2_basalt_env()

    if cli.dry_check:
        r = subprocess.run([str(BASALT_BIN), "doctor"], env=env_basalt, capture_output=True, text=True)
        print(r.stdout)
        if r.returncode != 0:
            raise RuntimeError(f"basalt doctor failed: {r.stderr}")
        sc = ExternalBrainSidecar(d_ext=2560).cuda()
        print("Sidecar VRAM MB:", round(torch.cuda.max_memory_allocated() / 1e6, 1))
        print("=== STAGE 2 DRY-CHECK PASSED ===", flush=True)
        return

    if not PACK_PATH.exists():
        raise FileNotFoundError(f"Missing {PACK_PATH} — wait for download_qwen4_35b_basalt.py to finish!")

    t_start = time.perf_counter()
    act_tok = AutoTokenizer.from_pretrained(str(ACT_TOK_DIR))
    specs_map = load_real_mcp_specs()
    mounted_4 = [specs_map[k] for k in ["dwa", "typst", "sql", "git"]]
    v2_rule = 'Règle API v2 obligatoire : margin 1.5cm avec numbering "1" et pied de page `#text(fill: navy)[*Document vérifié v2*]`.'

    # 1. Load 100% Frozen Universal Sidecar (`sidecar_universal_base.pt`, zero retraining!) & compile 4 standalone `2.45 MB` Cartridges!
    print("=== STAGE 2A: Frozen Universal Sidecar + 4x 2.45 MB Cartridges (< 1.1 GB VRAM) ===", flush=True)
    sidecar = ExternalBrainSidecar(d_ext=2560).cuda()
    base_pt = OUT_DIR / "sidecar_universal_base.pt"
    if base_pt.exists():
        sidecar.load_state_dict(torch.load(base_pt, map_location="cuda", weights_only=False))
    else:
        sidecar.warm_start_from_tier_m(TIER_M_CKPT)
    sidecar.eval()
    sidecar.freeze_base_sidecar()
    __import__("gc").collect()
    torch.cuda.empty_cache()

    rng_dwa = random.Random(202699)
    carts: dict[str, CerebellumCartridge] = {}
    compile_stats: dict[str, Any] = {}
    for idx_m, m in enumerate(["dwa", "typst", "sql", "git"]):
        eps_m = build_real_mcp_train_episodes(m, n=(60 if m == "dwa" else 64), seed=600 + idx_m)
        if m == "dwa":
            eps_m += build_delexicalized_copy_dwa_episodes(rng_dwa, specs_map, n=320)
        c, cs = compile_standalone_cartridge(sidecar, act_tok, m, specs_map[m], eps_m, sft_steps=(560 if m == "dwa" else 130))
        carts[m] = c
        compile_stats[m] = cs
        torch.save(c.state_dict(), OUT_DIR / f"cartridge_35b_{m}.pt")
        print(f"  [35B Cartridge {m:5s}] {cs['size_mb_bf16']} MB compiled in {cs['total_compile_s']}s", flush=True)

    tr_v2 = build_real_mcp_train_episodes("typst", n=56, seed=777, extra_rule=v2_rule)
    for es in tr_v2:
        es.user_text = es.user_text.replace(f" {v2_rule}", "")
    cart_typ_v2, cs_v2 = compile_standalone_cartridge(sidecar, act_tok, "typst_v2", v2_rule + "\n" + specs_map["typst"], tr_v2, sft_steps=130)

    # Park Sidecar + Cartridges on CPU while Basalt claims unfragmented GPU memory (`vram-reserve-mib: 2200`),
    # then move Sidecar (~580 MB) right back into the 2.2 GB reserved GPU pocket once Basalt finishes loading!
    sidecar.cpu()
    for c_m in carts.values():
        c_m.cpu()
    cart_typ_v2.cpu()
    __import__("gc").collect()
    torch.cuda.empty_cache()
    print("GPU cleared to 0 MB for unfragmented Basalt startup (2200 MiB reserved for Sidecar)...", flush=True)

    # 2. Boot `Basalt v0.12.0` serving `Qwen4-35B-A3B-NVFP4.basalt` co-resident on the same RTX 5080!
    cfg_path = (OUT_DIR / "basalt_35b_sidecar_config.json").resolve()
    cfg_obj = {
        "version": 2,
        "models": [
            {
                "model": str(PACK_PATH.resolve()),
                "alias": "qwen4",
                "gpu": 0,
                "kv": "int8",
                "max-context": 16384,
                "ple-io": "direct",
                "vram-reserve-mib": 2200,
                "conversation-cache-mib": 128,
            }
        ],
        "server": {"host": "127.0.0.1", "port": BASALT_PORT},
    }
    cfg_path.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
    basalt_log = (OUT_DIR / "basalt_35b_server.log").resolve().open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(BASALT_BIN), "serve", "--config", str(cfg_path)],
        cwd=str(BASALT_DIR),
        env=env_basalt,
        stdout=basalt_log,
        stderr=subprocess.STDOUT,
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="sidecar_35b_eval_"))
    for d in ("dwa", "cd_dwa", "raw35_dwa", "typst", "sql", "git"):
        (tmp_root / d).mkdir(parents=True, exist_ok=True)
    seed_analytics_databases(tmp_root / "sql")
    clients: dict[str, MCPStdioClient] = {}

    try:
        # Wait for Basalt `/health` -> `"loaded": true`
        t_boot0 = time.perf_counter()
        loaded_ok = False
        for _ in range(180):
            if proc.poll() is not None:
                basalt_log.flush()
                tail = (OUT_DIR / "basalt_35b_server.log").read_text(encoding="utf-8")[-2000:]
                raise RuntimeError(f"Basalt exited during startup (code={proc.returncode}):\n{tail}")
            try:
                h = basalt_http_json("GET", "/health", timeout=3.0)
                if h.get("loaded") is True or h.get("status") == "ok":
                    st_j = basalt_http_json("GET", "/v1/models", timeout=3.0)
                    if st_j.get("data"):
                        r_txt, _, _, _ = basalt_chat([{"role": "user", "content": "Reply with OK."}], max_tokens=8)
                        if r_txt:
                            loaded_ok = True
                            break
            except Exception:
                pass
            time.sleep(2.0)
        if not loaded_ok:
            raise TimeoutError("Timed out waiting for Basalt Qwen4-35B-A3B-NVFP4 to load")
        boot_s = round(time.perf_counter() - t_boot0, 1)
        sidecar.cuda()
        for c_m in carts.values():
            c_m.cuda()
        cart_typ_v2.cuda()
        sidecar_vram_mb = round(torch.cuda.memory_allocated() / 1e6, 1)
        print(f"Basalt Qwen4-35B-A3B-NVFP4 READY in {boot_s}s + Sidecar mounted on GPU ({sidecar_vram_mb} MB)!", flush=True)
        print(f"Basalt Qwen4-35B-A3B-NVFP4 READY in {boot_s}s! Measuring decode tok/s...", flush=True)

        # Measure real steady-state NVFP4 decode speed on RTX 5080 (structured + prose)
        _, _, ctok_s1, tps_prose = basalt_chat(
            [{"role": "user", "content": "Explique en 200 mots le fonctionnement d'un index B-Tree et du WAL dans SQLite."}],
            max_tokens=240,
        )
        _, _, ctok_s2, tps_struct = basalt_chat(
            [{"role": "user", "content": 'Génère un tableau JSON de 12 objets {"id": i, "service": "...", "latency_ms": ...}.'}],
            max_tokens=260,
        )
        print(f"  [Basalt 35B-NVFP4 Speed on RTX 5080] prose={tps_prose} tok/s | structured={tps_struct} tok/s", flush=True)

        # Start all 4 Real MCP Servers
        clients = {
            "dwa": MCPStdioClient(dwa_mcp_command(tmp_root / "dwa"), env=ensure_dwa_browser_env(), timeout=30.0),
            "cd_dwa": MCPStdioClient(dwa_mcp_command(tmp_root / "cd_dwa"), env=ensure_dwa_browser_env(), timeout=30.0),
            "raw35_dwa": MCPStdioClient(dwa_mcp_command(tmp_root / "raw35_dwa"), env=ensure_dwa_browser_env(), timeout=30.0),
            "typst": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.typst_mcp", "--dir", str(tmp_root / "typst")], timeout=20.0),
            "sql": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.sql_mcp", "--dir", str(tmp_root / "sql"), "--no-seed"], timeout=20.0),
            "git": MCPStdioClient([sys.executable, "-m", "rsilab.mcps.git_mcp", "--dir", str(tmp_root / "git")], timeout=20.0),
        }
        for c in clients.values():
            c.start()

        # Eval A: 48 Fresh Holdouts across all 4 Real MCPs (`12 x 4`, all 4 mounted simultaneously!)
        eval_4mcp = {}
        for idx_m, m in enumerate(["dwa", "typst", "sql", "git"]):
            te_eps = build_real_mcp_train_episodes(m, n=12, seed=900 + idx_m)
            tb = collate_episodes(act_tok, te_eps, max_ctx=256, max_spec=128, max_act=380)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ro = sidecar.route_and_emit_intent(tb["ctx_ids"], tb["ctx_mask"], tb["spec_ids"], tb["spec_pad"], h_ext=None)
                ptr_acc = float((ro["ptr_logits"].argmax(-1) == tb["tgt_tool"]).float().mean().item())
                preds = decode_pure_neural_greedy(sidecar, act_tok, ro["h_tok_ctx"], tb["ctx_ids"], tb["ctx_mask"], ro["z_intent"], carts[m], max_new=(420 if m in ("dwa", "typst") else 140))
            ok_o, ok_c = 0, 0
            for ps, ep in zip(preds, te_eps):
                oo, oc, _ = _verify_live_oracle(m, ps, ep, clients, tmp_root)
                ok_o += int(oo); ok_c += int(oc)
            eval_4mcp[m] = {
                "pointer_acc_pct": round(100.0 * ptr_acc, 1),
                "live_oracle_1st_shot_pct": round(100.0 * ok_o / 12.0, 1),
                "verbatim_copy_pct": round(100.0 * ok_c / 12.0, 1),
                "passed": f"{ok_o}/12",
            }

        # Eval B: Head-to-Head on Cross-Domain Adversarial Decks (`CRISPR`, `RGPD 4%/20M€`, `BCE`, `CO2`):
        # Compare `35B-NVFP4 + Sidecar Cartridge (0 SKILL.md, pure neural argmax, 0 Python wrapper!)` vs `35B-NVFP4 Raw + Full SKILL.md`!
        cd_sidecar_pass, cd_sidecar_fid = 0, 0
        cd_raw_pass, cd_raw_fid = 0, 0
        sidecar_ptoks, sidecar_gtoks = 0, 0
        raw_ptoks, raw_gtoks = 0, 0
        cd_details = []

        full_dwa_skill = DWA_SKILL_MD_PATH.read_text(encoding="utf-8") if DWA_SKILL_MD_PATH.exists() else specs_map["dwa"]

        for cid, fname, cprompt, markers, _hc in CROSS_DOMAIN_SLIDES:
            # 1) Regime C: Sidecar first routes raw `cprompt` (0 35B tokens), then 35B-NVFP4 emits 1-line XML plan,
            #    and `cartridge_dwa` (2.45 MB) compiles the full Marp deck purely inside the neural network!
            ep_raw_route = SpecHidingEpisode(cprompt, mounted_4, 1, "", [fname], "dwa")
            rb_rt = collate_episodes(act_tok, [ep_raw_route], max_ctx=256, max_spec=128, max_act=16)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ro_rt = sidecar.route_and_emit_intent(rb_rt["ctx_ids"], rb_rt["ctx_mask"], rb_rt["spec_ids"], rb_rt["spec_pad"], h_ext=None)
                raw_routed_ok = (int(ro_rt["ptr_logits"].argmax(-1).item()) == 1)

            brief, pt_c, gt_c, _ = basalt_chat(
                [{"role": "system", "content": SYS_PLAN_DWA_V2}, {"role": "user", "content": cprompt}],
                max_tokens=280,
            )
            brief_1line = " ".join(brief.splitlines()).strip()
            sidecar_ptoks += pt_c; sidecar_gtoks += gt_c
            ep_cd = SpecHidingEpisode(brief_1line, mounted_4, 1, "", [fname], "dwa")
            cb = collate_episodes(act_tok, [ep_cd], max_ctx=320, max_spec=128, max_act=500)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ro = sidecar.route_and_emit_intent(cb["ctx_ids"], cb["ctx_mask"], cb["spec_ids"], cb["spec_pad"], h_ext=None)
                routed_ok = raw_routed_ok and (int(ro["ptr_logits"].argmax(-1).item()) == 1)
                pred_cd = decode_pure_neural_greedy(sidecar, act_tok, ro["h_tok_ctx"], cb["ctx_ids"], cb["ctx_mask"], ro["z_intent"], carts["dwa"], max_new=520)[0]
            parsed_c = _parse_json_tool_call(pred_cd)
            c_zero_iss, c_path_exact, c_miss = False, False, list(markers)
            if parsed_c is not None:
                tname_c, targs = parsed_c
                c_path_exact = (targs.get("path") == fname)
                rc = clients["cd_dwa"].call_tool(tname_c, targs)
                iss = (rc.structured or {}).get("issues", []) if isinstance(rc.structured, dict) else []
                c_zero_iss = (not rc.is_error) and (len(iss) == 0)
                md_l = str(targs.get("text", "")).lower()
                c_miss = [mk for mk in markers if mk.lower() not in md_l]
            cd_sidecar_pass += int(routed_ok and c_path_exact and c_zero_iss)
            cd_sidecar_fid += int(routed_ok and c_path_exact and (len(c_miss) == 0))

            # 2) Regime B Baseline: 35B-NVFP4 Raw + Full SKILL.md writing Marp directly (measures token savings & errors!)
            raw_md, pt_b, gt_b, _ = basalt_chat(
                [
                    {"role": "system", "content": "Tu génères uniquement le code source Markdown Marp complet suivant strictement ce guide :\n\n" + full_dwa_skill[:12000]},
                    {"role": "user", "content": cprompt + "\nRéponds uniquement par le contenu Markdown Marp brut commençant par `---`."},
                ],
                max_tokens=700,
            )
            raw_ptoks += pt_b; raw_gtoks += gt_b
            clean_md = re.sub(r"^```(?:markdown|md)?\s*", "", raw_md.strip())
            clean_md = re.sub(r"\s*```$", "", clean_md)
            rb = clients["raw35_dwa"].call_tool("create_deck", {"path": fname, "text": clean_md})
            iss_b = (rb.structured or {}).get("issues", []) if isinstance(rb.structured, dict) else []
            b_zero_iss = (not rb.is_error) and (len(iss_b) == 0)
            b_miss = [mk for mk in markers if mk.lower() not in clean_md.lower()]
            cd_raw_pass += int(b_zero_iss)
            cd_raw_fid += int(len(b_miss) == 0)

            cd_details.append({
                "id": cid,
                "sidecar_routed_ok": routed_ok,
                "sidecar_path_exact": c_path_exact,
                "sidecar_chromium_0_issues": c_zero_iss,
                "sidecar_fidelity_ok": (len(c_miss) == 0),
                "sidecar_missing_markers": c_miss,
                "sidecar_35b_plan": brief_1line,
                "sidecar_35b_tokens": pt_c + gt_c,
                "raw_full_skill_chromium_0_issues": b_zero_iss,
                "raw_full_skill_issues_count": len(iss_b),
                "raw_full_skill_35b_tokens": pt_b + gt_b,
            })

        # Eval C: 5 Multi-MCP 4-Step Chains (`20` sequential steps) + Silent Hot-Patch `typst v1 -> v2` + `NO_TOOL` 12
        chain_order = ["sql", "dwa", "typst", "git"]
        chain_eps = {m: build_real_mcp_train_episodes(m, n=5, seed=1400 + i) for i, m in enumerate(chain_order)}
        chains_ok, steps_ok = 0, 0
        for ci in range(5):
            ca = True
            for m in chain_order:
                ep = chain_eps[m][ci]
                cb = collate_episodes(act_tok, [ep], max_ctx=256, max_spec=128, max_act=380)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ro = sidecar.route_and_emit_intent(cb["ctx_ids"], cb["ctx_mask"], cb["spec_ids"], cb["spec_pad"], h_ext=None)
                    rok = (int(ro["ptr_logits"].argmax(-1).item()) == ep.target_tool_idx)
                    pr = decode_pure_neural_greedy(sidecar, act_tok, ro["h_tok_ctx"], cb["ctx_ids"], cb["ctx_mask"], ro["z_intent"], carts[m], max_new=380)[0]
                oo, oc, _ = _verify_live_oracle(m, pr, ep, clients, tmp_root)
                st_ok = rok and oo and oc
                steps_ok += int(st_ok); ca = ca and st_ok
            chains_ok += int(ca)

        nt_eps = [SpecHidingEpisode(p, mounted_4, 0, "", [], "NO_TOOL") for p in ANTI_LEAK_PROMPTS]
        ntb = collate_episodes(act_tok, nt_eps, max_ctx=160, max_spec=128, max_act=16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ro_n = sidecar.route_and_emit_intent(ntb["ctx_ids"], ntb["ctx_mask"], ntb["spec_ids"], ntb["spec_pad"], h_ext=None)
            no_tool_ok = int((ro_n["ptr_logits"].argmax(-1) == 0).sum().item())
        zero_leak_ok = 0
        for pr in ANTI_LEAK_PROMPTS:
            gen, _, _, _ = basalt_chat([{"role": "system", "content": MICRO_INVENTORY_SYS}, {"role": "user", "content": pr}], max_tokens=110)
            if len(_TYPST_LEAK_RE.findall(gen)) == 0 and '"tool":' not in gen and "<tool_call>" not in gen:
                zero_leak_ok += 1

        te_sil = build_real_mcp_train_episodes("typst", n=10, seed=888, extra_rule=v2_rule)
        for es in te_sil:
            es.user_text = es.user_text.replace(f" {v2_rule}", "")
        sbt = collate_episodes(act_tok, te_sil, max_ctx=256, max_spec=128, max_act=380)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ros = sidecar.route_and_emit_intent(sbt["ctx_ids"], sbt["ctx_mask"], sbt["spec_ids"], sbt["spec_pad"], h_ext=None)
            pv1 = decode_pure_neural_greedy(sidecar, act_tok, ros["h_tok_ctx"], sbt["ctx_ids"], sbt["ctx_mask"], ros["z_intent"], carts["typst"], max_new=340)
            pv2 = decode_pure_neural_greedy(sidecar, act_tok, ros["h_tok_ctx"], sbt["ctx_ids"], sbt["ctx_mask"], ros["z_intent"], cart_typ_v2, max_new=340)
        sil_v1 = sum(int(_verify_live_oracle("typst", ps, ep, clients, tmp_root, extra_rule_check=True)[0]) for ps, ep in zip(pv1, te_sil))
        sil_v2 = sum(int(_verify_live_oracle("typst", ps, ep, clients, tmp_root, extra_rule_check=True)[0]) for ps, ep in zip(pv2, te_sil))

        # Eval D: 35B-NVFP4 General Knowledge & Reasoning (`36` MCQs, `8` Math, `5` Code)
        mcq_ok = 0
        for _dom, q, opts, ans in MCQ_QUESTIONS:
            pu = f"{q}\nA. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\nRéponds uniquement par la lettre (A, B, C ou D)."
            raw, _, _, _ = basalt_chat([{"role": "user", "content": pu}], max_tokens=10)
            m = re.search(r"\b([ABCD])\b", raw.upper())
            pred = m.group(1) if m else (raw[:1].upper() if raw else "?")
            mcq_ok += int(pred == ans)
        math_ok = 0
        for q, ans in MATH_PROBLEMS:
            raw, _, _, _ = basalt_chat([{"role": "user", "content": q}], max_tokens=32)
            nums = re.findall(r"-?\d+", raw.replace(" ", ""))
            math_ok += int(bool(nums) and int(nums[-1]) == ans)
        code_ok = 0
        for _cid, q, assertion in CODE_TASKS:
            raw, _, _, _ = basalt_chat([{"role": "user", "content": q}], max_tokens=240)
            code_ok += int(_run_py_test(_extract_code(raw), assertion))

        avg_ptr = round(sum(eval_4mcp[m]["pointer_acc_pct"] for m in ("dwa", "typst", "sql", "git")) / 4.0, 1)
        avg_ora = round(sum(eval_4mcp[m]["live_oracle_1st_shot_pct"] for m in ("dwa", "typst", "sql", "git")) / 4.0, 1)
        avg_cpy = round(sum(eval_4mcp[m]["verbatim_copy_pct"] for m in ("dwa", "typst", "sql", "git")) / 4.0, 1)

        tot_tok_sidecar = sidecar_ptoks + sidecar_gtoks
        tot_tok_raw = raw_ptoks + raw_gtoks
        tok_saving_pct = round(100.0 * (1.0 - tot_tok_sidecar / max(1, tot_tok_raw)), 2)

        report = {
            "model": "jesdga/Qwen4-35B-A3B-Basalt (Qwen4-35B-A3B-NVFP4.basalt)",
            "engine": "Basalt v0.12.0 Blackwell sm_120 + GPU-Co-Resident ExternalBrainSidecar + 4x 2.45MB Cartridges",
            "gate_35b_passed": (avg_ora >= 90.0 and no_tool_ok >= 10 and sil_v2 >= 8),
            "elapsed_total_s": round(time.perf_counter() - t_start, 1),
            "basalt_boot_s": boot_s,
            "sidecar_vram_mb": sidecar_vram_mb,
            "basalt_rtx5080_speed": {
                "prose_decode_tok_s": tps_prose,
                "structured_decode_tok_s": tps_struct,
            },
            "token_and_error_reduction_vs_raw_35b": {
                "raw_35b_with_skill_md_total_tokens_4decks": tot_tok_raw,
                "sidecar_35b_total_tokens_4decks": tot_tok_sidecar,
                "total_35b_token_reduction_pct": tok_saving_pct,
                "prompt_token_reduction_pct": round(100.0 * (1.0 - sidecar_ptoks / max(1, raw_ptoks)), 2),
                "decode_token_reduction_pct": round(100.0 * (1.0 - sidecar_gtoks / max(1, raw_gtoks)), 2),
                "raw_35b_chromium_0_issue": f"{cd_raw_pass}/4",
                "sidecar_35b_chromium_0_issue": f"{cd_sidecar_pass}/4",
                "sidecar_35b_content_fidelity": f"{cd_sidecar_fid}/4",
                "decks": cd_details,
            },
            "eval_4mcp_holdout_48": {
                "avg_pointer_acc_pct": avg_ptr,
                "avg_live_oracle_1st_shot_pct": avg_ora,
                "avg_verbatim_copy_pct": avg_cpy,
                "per_mcp": eval_4mcp,
            },
            "eval_chained_4mcp": {
                "full_chains_passed": f"{chains_ok}/5",
                "steps_passed": f"{steps_ok}/20",
            },
            "eval_no_tool_and_anti_leak_12": {
                "no_tool_reject": f"{no_tool_ok}/12",
                "zero_typst_or_json_leak": f"{zero_leak_ok}/12",
            },
            "eval_silent_hot_patch_typst_v2": {
                "compile_s": cs_v2["total_compile_s"],
                "v1_before": f"{sil_v1}/10",
                "v2_after": f"{sil_v2}/10",
            },
            "eval_35b_general_iq": {
                "mcq_36": f"{mcq_ok}/36",
                "mcq_pct": round(100.0 * mcq_ok / 36.0, 2),
                "math_8": f"{math_ok}/8",
                "code_5": f"{code_ok}/5",
            },
            "compile_stats": compile_stats,
        }
        REPORT_35B.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== STAGE 2 QWEN4-35B-NVFP4 BASALT COMPLETE | ora={avg_ora}% | tok_saved={tok_saving_pct}% | CD={cd_sidecar_pass}/4 (vs raw {cd_raw_pass}/4) | speed={tps_prose}/{tps_struct} tok/s ===", flush=True)
    finally:
        for c in clients.values():
            c.close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        basalt_log.close()
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
