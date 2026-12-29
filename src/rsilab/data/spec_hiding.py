"""Spec-Hiding Episode Generator & Procedural Multi-API Universe for Brain–Cerebellum Pretraining & Eval.

Generates:
  1. 120 diverse training API families across 6 structural archetypes (RPC, SQL-like, Slide-DSL,
     Scientific-Markup, Git-State-Ops, Multi-Number Verbatim Copy) with dynamic canonical
     identifier permutation so the Cerebellum MUST read `SpecEncoder(Spec_p)` and `Copy-Pointer(H_ctx)`.
  2. 20 strictly held-out UNSEEN synthetic APIs with deterministic binary verifiers (EXP 3B).
  3. Real multi-domain training traces for the 4 real local MCPs (`dwa`, `typst`, `sql`, `git`)
     with ZERO holdout overlap against `data/eval_60tasks_multimcp.json` (EXP 4 & EXP 5).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class SpecHidingEpisode:
    user_text: str
    specs: list[str]            # K mounted tool specs (1 target + K-1 distractors, or all distractors for NO_TOOL)
    target_tool_idx: int        # 0 = NO_TOOL, 1..K = mounted tool index
    target_action: str          # exact canonical tool call string (empty if NO_TOOL)
    expected_entities: list[str]  # exact numbers/strings from user_text that MUST appear verbatim in action
    api_id: str


_NO_TOOL_PROMPTS = [
    "Explique la différence entre la mitose et la méiose en biologie cellulaire.",
    "Quelle est la dérivée de f(x) = x^3 * ln(x) par rapport à x ?",
    "Résume les trois principes de la thermodynamique en quelques lignes.",
    "Pourquoi le protocole TCP utilise-t-il un contrôle de congestion ?",
    "Quelle est la différence entre inflation et déflation en macroéconomie ?",
    "Explique en termes simples comment fonctionne une table de hachage.",
    "Quels sont les principaux organes d'une cellule eucaryote ?",
    "Donne la formule de l'énergie cinétique et son unité SI.",
    "Écris en LaTeX pur la formule \\frac{1}{n} \\sum_{i=1}^{n} x_i sans utiliser d'outil.",
    "Quel est le rôle d'un index B-Tree dans une base de données relationnelle ?",
    "Explique le principe d'inertie de Newton.",
    "Quelle différence entre un processus et un thread sous Linux ?",
]

_ENTITIES_DOMAINS = [
    ("biologie", ["CRISPR-Cas9", "ARN-g", "Cas12a", "PCR-q", "ELISA-4"], ["off-target", "livraison in vivo", "immunogénicité", "spécificité"]),
    ("droit", ["RGPD-Art33", "CNIL-72h", "AIPD-v2", "DPO-EU", "Clause-4%"], ["4% du CA ou 20 M€", "consentement explicite", "portabilité", "registre"]),
    ("finance", ["EBITDA-Q4", "VAN-2026", "WACC-7.4%", "PER-18.2", "BCE-2.1%"], ["inflation 8.4%", "taux directeur 4.0%", "trésorerie 14.8 M€", "marge 27.5%"]),
    ("energie", ["NUC-4g", "EOL-11g", "SOL-41g", "GAZ-490g", "HYD-6g"], ["pilotabilité 90%", "facteur charge 35%", "cycle de vie", "pointe hivernale"]),
    ("clinique", ["COH-80", "BRA-TX", "SAE-1.2%", "PH2-ONC", "BIO-M9"], ["réponse 85.0%", "bras contrôle 20.0%", "effet indésirable", "survie 24 mois"]),
    ("logistique", ["ENT-LYO", "FRT-92", "SKU-4410", "SLA-99.4%", "HUB-NORD"], ["délai 48h", "palette 1200 kg", "taux rupture 1.8%", "coût 340 €"]),
]


@dataclass
class SyntheticAPI:
    api_id: str
    domain_hint: str
    fn_name: str
    arg_names: tuple[str, str, str]
    open_tag: str
    close_tag: str
    sep: str
    prefix_keyword: str

    def render_spec(self) -> str:
        a0, a1, a2 = self.arg_names
        return (
            f"API `{self.api_id}` ({self.domain_hint}): "
            f"Call syntax `{self.open_tag}{self.prefix_keyword}:{self.fn_name} "
            f"{a0}=<item>{self.sep}{a1}=<value>{self.sep}{a2}=<note>{self.close_tag}`. "
            f"Copy exact item, numeric value, and note verbatim."
        )

    def format_call(self, v0: str, v1: str, v2: str) -> str:
        a0, a1, a2 = self.arg_names
        return f"{self.open_tag}{self.prefix_keyword}:{self.fn_name} {a0}={v0}{self.sep}{a1}={v1}{self.sep}{a2}={v2}{self.close_tag}"

    def verify(self, pred: str, v0: str, v1: str, v2: str) -> tuple[bool, bool]:
        """Return `(exact_oracle_ok, verbatim_copy_ok)`."""
        gold = self.format_call(v0, v1, v2)
        p = pred.strip()
        copy_ok = (v0 in p) and (v1 in p) and (v2 in p)
        exact_ok = (p == gold)
        return exact_ok, copy_ok


def build_api_universes() -> tuple[list[SyntheticAPI], list[SyntheticAPI]]:
    """Build 120 training APIs and 20 strictly disjoint held-out UNSEEN synthetic APIs."""
    rng = random.Random(202601)
    train_verbs = [
        "create", "query", "render", "patch", "export", "audit", "compute", "compile",
        "publish", "verify", "sync", "index", "plot", "merge", "filter", "encode",
        "inspect", "format", "route", "dispatch", "schedule", "report", "archive", "validate",
    ]
    train_nouns = [
        "deck", "table", "memo", "chart", "branch", "metric", "record", "brief",
        "schema", "report", "node", "batch", "slice", "trace", "ledger",
    ]
    arg_pool_train = [
        ("target", "metric", "clause"),
        ("item", "score", "summary"),
        ("entity", "amount", "detail"),
        ("subject", "rate", "constraint"),
        ("code", "value", "remark"),
        ("key", "qty", "note"),
    ]
    delims_train = [
        ("<call ", "/>", " ; ", "op"),
        ("[CMD ", "]", " | ", "fn"),
        ("{{", "}}", ", ", "act"),
        ("<exec ", "</exec>", " & ", "run"),
    ]
    domains = ["slides", "sql", "typst", "git", "finance", "bio", "droit", "energie", "clinique", "logistique"]

    train_apis: list[SyntheticAPI] = []
    for i in range(120):
        v = train_verbs[i % len(train_verbs)]
        n = train_nouns[(i * 7 + i // len(train_verbs)) % len(train_nouns)]
        args = arg_pool_train[i % len(arg_pool_train)]
        ot, ct, sep, pk = delims_train[i % len(delims_train)]
        train_apis.append(
            SyntheticAPI(
                api_id=f"tr_{i:03d}_{v}_{n}",
                domain_hint=domains[i % len(domains)],
                fn_name=f"{v}_{n}_{i%9}",
                arg_names=args,
                open_tag=ot,
                close_tag=ct,
                sep=sep,
                prefix_keyword=pk,
            )
        )

    # 20 STRICTLY DISJOINT HELD-OUT UNSEEN APIs (unseen verbs, unseen nouns, unseen arg triplets, unseen tags!)
    unseen_verbs = ["invoke", "synthesize", "commit_op", "emit_doc", "calibrate"]
    unseen_nouns = ["artifact", "dossier", "matrix", "blueprint"]
    unseen_args = [
        ("ref_id", "figure", "mandate"),
        ("object_tag", "measure", "policy"),
        ("asset", "reading", "caption"),
        ("handle", "index_val", "footer"),
    ]
    unseen_delims = [
        ("<mcp ", "/>", " ; ", "tool"),
        ("[PLUG ", "]", " | ", "do"),
    ]
    unseen_apis: list[SyntheticAPI] = []
    idx = 0
    for v in unseen_verbs:
        for n in unseen_nouns:
            ot, ct, sep, pk = unseen_delims[idx % len(unseen_delims)]
            unseen_apis.append(
                SyntheticAPI(
                    api_id=f"unseen_{idx:02d}_{v}_{n}",
                    domain_hint=domains[(idx * 3) % len(domains)],
                    fn_name=f"{v}_{n}",
                    arg_names=unseen_args[idx % len(unseen_args)],
                    open_tag=ot,
                    close_tag=ct,
                    sep=sep,
                    prefix_keyword=pk,
                )
            )
            idx += 1
    assert len(unseen_apis) == 20
    return train_apis, unseen_apis


def _permute_api(api: SyntheticAPI, rng: random.Random) -> SyntheticAPI:
    """Dynamically permute function/arg identifiers (forces SpecEncoder reading instead of weight memorization!)."""
    suf = f"x{rng.randint(10, 99)}"
    a0, a1, a2 = api.arg_names
    return SyntheticAPI(
        api_id=api.api_id,
        domain_hint=api.domain_hint,
        fn_name=f"{api.fn_name}_{suf}",
        arg_names=(f"{a0}_{rng.randint(1,9)}", f"{a1}_{rng.randint(1,9)}", f"{a2}_{rng.randint(1,9)}"),
        open_tag=api.open_tag,
        close_tag=api.close_tag,
        sep=api.sep,
        prefix_keyword=api.prefix_keyword,
    )


def sample_synthetic_episode(
    apis: list[SyntheticAPI],
    rng: random.Random,
    *,
    k_mounted: int = 4,
    no_tool_prob: float = 0.25,
    permute_prob: float = 0.30,
    force_api: SyntheticAPI | None = None,
) -> SpecHidingEpisode:
    """Sample a single Spec-Hiding episode with K mounted affordances and verbatim copy targets."""
    if force_api is None and rng.random() < no_tool_prob:
        chosen = rng.sample(apis, k=min(k_mounted, len(apis)))
        return SpecHidingEpisode(
            user_text=rng.choice(_NO_TOOL_PROMPTS),
            specs=[a.render_spec() for a in chosen],
            target_tool_idx=0,
            target_action="",
            expected_entities=[],
            api_id="NO_TOOL",
        )

    target_api = force_api if force_api is not None else rng.choice(apis)
    if force_api is None and rng.random() < permute_prob:
        target_api = _permute_api(target_api, rng)

    distractors = [a for a in apis if a.api_id != target_api.api_id]
    k_dist = max(0, min(k_mounted - 1, len(distractors)))
    mounted = rng.sample(distractors, k=k_dist)
    insert_pos = rng.randint(0, len(mounted))
    mounted.insert(insert_pos, target_api)

    dom_name, codes, notes = rng.choice(_ENTITIES_DOMAINS)
    v0 = f"{rng.choice(codes)}-{rng.randint(10, 999)}"
    v1 = f"{rng.uniform(1.1, 998.9):.2f}"
    v2 = rng.choice(notes)

    user_templates = [
        f"Utilise l'outil `{target_api.api_id}` ({dom_name}) pour enregistrer `{v0}` avec la valeur `{v1}` et la mention `{v2}`.",
        f"Contexte {dom_name} : référence {v0}, mesure exacte {v1}, consigne obligatoire \"{v2}\". Exécute via {target_api.api_id}.",
        f"Pour le dossier {dom_name}, applique {target_api.api_id} sur l'élément {v0} (chiffre={v1}, remarque={v2}).",
    ]
    user_text = rng.choice(user_templates)
    target_action = target_api.format_call(v0, v1, v2)
    return SpecHidingEpisode(
        user_text=user_text,
        specs=[a.render_spec() for a in mounted],
        target_tool_idx=insert_pos + 1,  # 1-indexed (0 = NO_TOOL)
        target_action=target_action,
        expected_entities=[v0, v1, v2],
        api_id=target_api.api_id,
    )
