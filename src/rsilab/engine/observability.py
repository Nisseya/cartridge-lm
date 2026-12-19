"""Observability, automatic diagnostics, and pedagogical knowledge base for rsilab.

Scans completed and live (in-progress) runs recursively under `runs/`, groups them
into apples-to-apples benchmark families, computes fair cross-tokenizer metrics (BPB),
runs heuristic health/performance diagnostics, and produces both structured JSON
(for the live web cockpit) and didactic French Markdown digests.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from rsilab.utils.logging import JsonlLogger

BYTES_PER_BPE_TOKEN = 4.577064  # Measured on data/fineweb-edu-bytes val split

# ---------------------------------------------------------------------------
# Pedagogical Knowledge Base (French, accessible to non-experts)
# ---------------------------------------------------------------------------

ARCHITECTURE_CARDS: dict[str, dict[str, Any]] = {
    "baseline_gpt": {
        "track": "Référence",
        "title": "Baseline GPT (Transformer moderne)",
        "tagline": "Le mètre-étalon : un Transformer dense style Llama / SmolLM.",
        "analogy": (
            "Imagine une équipe de N experts assis en file indienne : chaque mot passe "
            "par l'expert 1, puis le 2, jusqu'au N-ième. Chaque expert a son propre cerveau "
            "(ses propres poids) et regarde tous les mots précédents."
        ),
        "problem_solved": (
            "Sert de référence honnête (iso-FLOPs, iso-paramètres, iso-temps). Toute idée "
            "nouvelle doit prouver qu'elle bat ou égale cette baseline sur au moins un axe."
        ),
        "how_it_works": [
            "Transforme chaque token en vecteur (embedding) + position rotative (RoPE).",
            "Applique L blocs identiques mais à poids distincts : Attention causale (FlashAttention/SDPA) + MLP SwiGLU.",
            "Projette l'état final sur le vocabulaire pour prédire le prochain token.",
        ],
        "watch_metrics": [
            "val_loss / val_ppl : qualité brute de prédiction.",
            "flops_seen : budget de calcul réel dépensé.",
            "tok_per_sec & peak_vram_mb : référence matérielle sur ta RTX 5080.",
        ],
        "pitfall": (
            "Sa mémoire de travail (KV-cache) grandit linéairement avec la longueur du texte "
            "et son coût d'attention est quadratique O(L²). Il dépense aussi le même calcul "
            "pour un mot trivial ('le') que pour une déduction difficile."
        ),
    },
    "looped_gpt": {
        "track": "Piste 1",
        "title": "Looped GPT (Profondeur Récurrente)",
        "tagline": "Penser plusieurs fois avec le même petit cerveau au lieu d'empiler des couches.",
        "analogy": (
            "Plutôt que d'embaucher 6 experts différents, tu embauches 2 ou 3 experts qui "
            "relisent leur brouillon 2 ou 3 fois de suite (avec un post-it indiquant 'tour 1, tour 2...')."
        ),
        "problem_solved": (
            "Réduit drastiquement le nombre de paramètres (donc la taille du modèle en VRAM/disque) "
            "tout en offrant un 'temps de réflexion' (profondeur effective) ajustable."
        ),
        "how_it_works": [
            "Fait passer les tokens plusieurs fois (num_loops) dans les mêmes couches Transformer.",
            "Injecte l'entrée initiale (inject_input) et un signal d'étape (step_emb / AdaLN) pour que la couche sache à quel tour de réflexion elle est.",
            "Peut ajouter un micro-adaptateur LoRA par itération pour spécialiser légèrement chaque tour.",
        ],
        "watch_metrics": [
            "val_effective_depth : nombre de couches × nombre de boucles.",
            "val_state_norm : norme des activations (si elle explose, les boucles déraillent !).",
            "Comparaison à iso-paramètres vs iso-FLOPs contre baseline_gpt.",
        ],
        "pitfall": (
            "Découverte réelle de ton labo : si l'embedding d'étape (step_emb) n'est pas initialisé "
            "à zéro, il brouille l'attention dès le tour 0 et bloque l'apprentissage (21% → 100% sur MQAR après correction !)."
        ),
    },
    "pkm_gpt": {
        "track": "Piste 2",
        "title": "PKM GPT (Cerveau + Disque Dur)",
        "tagline": "Séparer le raisonnement (petit réseau dense) du savoir (grande table mémoire creuse).",
        "analogy": (
            "Au lieu de tout mémoriser par cœur dans les neurones de raisonnement, un petit cerveau "
            "agile consulte instantanément les 16 fiches les plus pertinentes d'une armoire de 16 384 fiches."
        ),
        "problem_solved": (
            "Augmente énormément la capacité de mémorisation factuelle sans augmenter les FLOPs "
            "ni le coût d'inférence : >99% de la mémoire reste 'froide' à chaque token."
        ),
        "how_it_works": [
            "Conserve un backbone Transformer compact (ex. 4 couches) pour le raisonnement.",
            "Insère sur 1 ou 2 couches centrales une table Product Key Memory factorisée en √K × √K clés.",
            "Pour chaque token, ne lit et n'additionne que le top-k (ex. 16 sur 16 384) des valeurs mémoire.",
        ],
        "watch_metrics": [
            "val_pkm_active_pct : pourcentage de la mémoire activée par token (~0.1%).",
            "val_pkm_entropy : si trop basse, le modèle n'utilise qu'une poignée de cases ('collapse') !",
            "val_loss vs baseline de même nombre de couches (ex. 4L PKM vs 4L et 6L denses).",
        ],
        "pitfall": (
            "Le 'routing collapse' : si l'entropie de sélection s'effondre, le modèle ignore 95% de son "
            "disque dur et les paramètres froids ne servent plus à rien."
        ),
    },
    "entropy_patch_gpt": {
        "track": "Piste 3",
        "title": "Entropy Patch GPT (Sans Tokeniseur BPE)",
        "tagline": "Lire directement les octets bruts et regrouper dynamiquement les séquences faciles.",
        "analogy": (
            "Un lecteur humain survole d'un bloc les mots évidents ('anticonstitutionnellement') "
            "mais s'arrête lettre par lettre sur un numéro de série, une faute ou du code."
        ),
        "problem_solved": (
            "Élimine les bugs du tokeniseur BPE (calcul mental, orthographe, code, langues rares) "
            "tout en évitant le coût énorme d'un Transformer octet-par-octet."
        ),
        "how_it_works": [
            "Un micro-modèle local estime à chaque octet son 'entropie' (à quel point la suite est surprenante).",
            "Quand l'entropie dépasse un seuil, on coupe un nouveau 'patch' ; sinon on regroupe les octets faciles.",
            "Le gros backbone travaille uniquement sur les patchs compressés, puis un décodeur local reconstruit l'octet exact.",
        ],
        "watch_metrics": [
            "val_bpb (Bits-Per-Byte) : seule métrique équitable pour comparer Octets et BPE !",
            "val_compression_ratio : nombre moyen d'octets regroupés par patch (ex. 3× à 5×).",
            "val_mean_entropy : niveau moyen de surprise mesuré par le petit routeur local.",
        ],
        "pitfall": (
            "Ne JAMAIS comparer directement la val_loss brute d'un modèle octet (vocab=256) avec un modèle "
            "BPE (vocab=50 304) : utilise toujours le BPB (Bits-Per-Byte) !"
        ),
    },
    "ttt_gpt": {
        "track": "Piste 4",
        "title": "TTT / DeltaNet GPT (Tuer le KV-Cache)",
        "tagline": "Remplacer l'attention quadratique par une mémoire neuronale fixe mise à jour à la volée.",
        "analogy": (
            "Au lieu de garder toutes les pages d'un livre ouvertes sur ton bureau (KV-cache), tu "
            "tiens un carnet de notes de taille fixe que tu mets à jour à chaque phrase par mini-apprentissage."
        ),
        "problem_solved": (
            "Mémoire O(1) constante quelle que soit la longueur du contexte (10k, 100k tokens) : "
            "idéal pour des modèles locaux à très long contexte sur une carte 16 Go."
        ),
        "how_it_works": [
            "Chaque tête maintient une matrice de poids rapides S_t (état neuronal fixe).",
            "À chaque token, la 'Delta Rule' corrige S_t pour mieux associer la clé k_t à la valeur v_t.",
            "En mode hybride (ex. 2:1 ou 3:1), intercale 1 couche d'attention à fenêtre glissante (SWA) pour la précision locale.",
        ],
        "watch_metrics": [
            "val_loss en mode pur vs hybride (l'hybride gagne presque toujours en langage !).",
            "Précision MQAR (rappel exact dans une mémoire de taille fixe).",
            "Courbe VRAM vs longueur de séquence (plate pour TTT, explosive pour Transformer).",
        ],
        "pitfall": (
            "La 'kernel tax' : en PyTorch pur (boucle Python sur le temps), le débit tok/s paraît lent "
            "alors que la complexité théorique est linéaire. Un kernel Triton chunké change tout."
        ),
    },
    "bitnet_gpt": {
        "track": "Piste 5",
        "title": "BitNet 1.58-bit & Micro-MoE",
        "tagline": "Entraîner nativement avec des poids ternaires {-1, 0, +1} — zéro multiplication !",
        "analogy": (
            "Au lieu d'ajuster chaque bouton avec une précision décimale (BF16), le réseau apprend "
            "à fonctionner uniquement avec des interrupteurs à 3 positions : 'ajouter (+1)', 'ignorer (0)', 'soustraire (-1)'."
        ),
        "problem_solved": (
            "Divise la taille mémoire du modèle par ~8–10× (1.58 bits par poids au lieu de 16 bits), "
            "permettant de faire tourner des modèles beaucoup plus grands sur un GPU ou CPU local."
        ),
        "how_it_works": [
            "Quantifie les poids linéaires en {-1, 0, +1} pendant l'entraînement (QAT via Straight-Through Estimator).",
            "Garde les couches critiques (embeddings, 1re et dernière couche) en BF16 (précision mixte structurelle).",
            "En variante Micro-MoE, ne réveille que 2 experts ternaires sur 8 par token.",
        ],
        "watch_metrics": [
            "effective_bits & size_mb_compressed : taille théorique après compression ternaire.",
            "ternary_zero_pct : proportion naturelle de zéros (sparsité gratuite !).",
            "Écart de val_loss vs baseline BF16 (souvent très faible avec un LR légèrement plus haut).",
        ],
        "pitfall": (
            "Pendant l'entraînement QAT en PyTorch standard, les poids restent stockés en FP32/BF16 "
            "(fausse quantification), donc la vitesse d'entraînement est même un peu plus lente — le gain réel vient à l'inférence avec un kernel dédié."
        ),
    },
    "block_diffusion_gpt": {
        "track": "Piste 6",
        "title": "Block Diffusion (BD3-LM)",
        "tagline": "Générer bloc par bloc en raffinant plusieurs tokens en parallèle par débruitage.",
        "analogy": (
            "Au lieu d'écrire une phrase mot par mot sans jamais pouvoir revenir sur le début du groupe, "
            "tu poses un bloc de 16 cases masquées et tu les révèles en 2, 4 ou 8 passes progressives."
        ),
        "problem_solved": (
            "Débloque un levier de 'test-time compute' (choisir entre génération ultra-rapide en 2 passes "
            "ou ultra-soignée en 16 passes) et une meilleure planification locale."
        ),
        "how_it_works": [
            "Découpe le texte en blocs causaux (ex. 16 tokens) : chaque bloc voit tous les blocs propres précédents.",
            "À l'intérieur du bloc courant, masque une fraction aléatoire des tokens et entraîne le modèle à les reconstruire en parallèle.",
            "À l'inférence, démasque itérativement les tokens les plus confiants en K étapes.",
        ],
        "watch_metrics": [
            "val_masked_acc : précision de reconstruction des tokens masqués.",
            "Courbe Denoising Sweep (1 → 2 → 4 → 8 → 16 steps) : la qualité monte-t-elle avec le nombre de passes ?",
            "Attention : sa val_loss (diffusion masquée) n'est pas directement comparable au 1-token-ahead AR.",
        ],
        "pitfall": (
            "En entraînement BD3-LM, la séquence concaténée [bruité || propre] double la longueur (2T), "
            "ce qui demande plus de VRAM si on ne réduit pas le micro-batch."
        ),
    },
    "speculative_gpt": {
        "track": "Piste 7",
        "title": "Chirurgie & Décodage Spéculatif",
        "tagline": "Accélérer un modèle déjà entraîné sans rien ré-entraîner (greffe + élagage).",
        "analogy": (
            "Un stagiaire ultra-rapide (2% de paramètres en plus) devine les 4 prochains mots d'un coup, "
            "et le grand modèle vérifie les 4 en une seule passe : mathématiquement 100% identique, mais 2× plus rapide."
        ),
        "problem_solved": (
            "Gain immédiat sur n'importe quel modèle local open-weights (SmolLM2, Qwen, Llama) sans "
            "coût de pré-entraînement : vitesse d'inférence accrue sans aucune perte de qualité."
        ),
        "how_it_works": [
            "Gèle complètement le modèle de base entraîné.",
            "Greffe de minuscules têtes résiduelles (style Medusa/EAGLE) sur les états cachés pour prédire +1, +2, +3, +4.",
            "Permet aussi de mesurer l'élagage structuré (pruning) des têtes d'attention peu utiles.",
        ],
        "watch_metrics": [
            "expected_tokens_per_step : combien de tokens validés en moyenne par passe GPU.",
            "wall_clock_speedup : accélération réelle mesurée au chronomètre.",
            "exact_output_match : doit TOUJOURS être True (vérification sans perte !).",
        ],
        "pitfall": (
            "Si le modèle de base est encore trop peu entraîné (perplexité élevée), le stagiaire a du mal "
            "à deviner +3/+4 ; plus le modèle de base est bon, plus le speedup spéculatif explose !"
        ),
    },
}

GLOSSARY: list[dict[str, str]] = [
    {
        "term": "Loss (Cross-Entropy)",
        "short": "Score d'erreur de prédiction (plus c'est bas, mieux c'est).",
        "detail": (
            "Mesure à quel point le modèle a été 'surpris' par le vrai mot suivant. Au hasard pur "
            "sur 50 304 tokens GPT-2, la loss vaut ln(50 304) ≈ 10.82. Vers 5.0 le modèle maîtrise déjà "
            "la grammaire de base ; vers 3.0 il écrit un anglais très fluide ; vers 0.0 sur MQAR il a résolu la tâche."
        ),
        "good_sign": "Descend régulièrement puis s'aplatit doucement en fin de schedule cosine.",
    },
    {
        "term": "Perplexité (PPL = e^loss)",
        "short": "Nombre moyen de mots entre lesquels le modèle hésite.",
        "detail": (
            "C'est la version intuitive de la loss ! Une PPL de 175 signifie qu'à chaque token, "
            "le modèle hésite en moyenne entre 175 candidats équivalents (contre 50 304 au démarrage). "
            "Une PPL de 1.00 signifie certitude parfaite (100% juste)."
        ),
        "good_sign": "Chute rapidement dans les premiers 20% du run, puis continue de baisser.",
    },
    {
        "term": "BPB (Bits-Per-Byte)",
        "short": "La monnaie universelle pour comparer BPE et Octets.",
        "detail": (
            "Deux modèles avec des vocabulaires différents (256 octets vs 50 304 tokens BPE) n'ont pas "
            "des loss directement comparables. Le BPB convertit la loss en nombre de bits nécessaires "
            "pour compresser 1 octet de texte brut : plus c'est bas, meilleure est la compréhension réelle."
        ),
        "good_sign": "Sur FineWeb-Edu 25M (run court), ~1.5–1.8 BPB ; sur un gros LLM mature, < 0.8 BPB.",
    },
    {
        "term": "Iso-FLOPs",
        "short": "Comparer deux architectures à budget de calcul strictement égal.",
        "detail": (
            "Comparer deux modèles au même 'step' est souvent trompeur : un modèle 2× plus grand fait 2× plus "
            "d'opérations à chaque step. La courbe val_loss vs flops_seen répond à la vraie question scientifique : "
            "'Si j'ai X calculs à dépenser, quelle architecture me donne le meilleur cerveau ?'"
        ),
        "good_sign": "Une courbe qui reste EN DESSOUS de la baseline à gauche comme à droite est une vraie victoire.",
    },
    {
        "term": "Grad Norm",
        "short": "Le sismographe de stabilité de l'entraînement.",
        "detail": (
            "Mesure la force globale des corrections appliquées aux poids à chaque étape. Un grad_norm "
            "calme (0.3 à 1.5) indique un apprentissage sain. De gros pics soudains (> 5 ou 10) signalent "
            "une instabilité numérique (LR trop haut, mauvaise init ou attention qui sature)."
        ),
        "good_sign": "Stable après le warmup, sans pics répétés ni NaN.",
    },
    {
        "term": "LR (Warmup + Cosine)",
        "short": "La taille des pas d'apprentissage au fil du temps.",
        "detail": (
            "On commence tout doucement (warmup) pour ne pas casser les poids aléatoires au début, "
            "puis on diminue progressivement en courbe cosinus jusqu'à 10% du LR max pour polir finement le modèle."
        ),
        "good_sign": "Souvent la val_loss accélère sa descente pendant la seconde moitié de la descente cosine.",
    },
    {
        "term": "Tok/s & Kernel Tax",
        "short": "Débit réel en tokens/seconde sur ta RTX 5080.",
        "detail": (
            "Une architecture brillante sur le papier peut tourner 5× moins vite si PyTorch ne peut pas "
            "utiliser les Tensor Cores ou FlashAttention — c'est la 'kernel tax'. On mesure toujours "
            "le débit réel pour savoir si un futur kernel Triton custom vaut l'investissement."
        ),
        "good_sign": "Baseline 30M sur RTX 5080 : ~150k–250k tok/s en BF16 (et encore plus avec torch.compile).",
    },
    {
        "term": "Overfitting (Surapprentissage)",
        "short": "Quand le modèle récite le jeu d'entraînement au lieu de généraliser.",
        "detail": (
            "Visible immédiatement en comparant train_loss et val_loss : si train_loss continue de plonger "
            "alors que val_loss stagne ou remonte, le modèle apprend par cœur au lieu de comprendre."
        ),
        "good_sign": "train_loss et val_loss descendent ensemble avec un écart faible (< 0.3).",
    },
]

CUSTOM_METRIC_LABELS: dict[str, tuple[str, str]] = {
    "val_effective_depth": ("Profondeur effective", "Nombre de couches traversées (couches × boucles)."),
    "val_state_norm": ("Norme d'état latent", "Amplitude moyenne des activations en sortie de boucle (stabilité)."),
    "val_pkm_active_pct": ("Mémoire PKM active (%)", "Pourcentage de la table mémoire lu par token (<1% = ultra-creux)."),
    "val_pkm_entropy": ("Entropie routage PKM", "Diversité des cases mémoire utilisées (plus haut = mieux réparti)."),
    "val_compression_ratio": ("Ratio de compression patch", "Nombre moyen d'octets regroupés en 1 patch dynamique."),
    "val_mean_entropy": ("Entropie locale moyenne", "Surprise moyenne estimée par le petit modèle octet."),
    "val_bpb": ("BPB direct", "Bits-Per-Byte natif au niveau octet."),
    "val_masked_acc": ("Précision masquée", "Taux de reconstruction exacte des tokens masqués (diffusion)."),
    "val_mask_frac": ("Fraction masquée", "Proportion moyenne de tokens masqués par bloc."),
    "val_n_swa_layers": ("Couches SWA hybrides", "Nombre de couches d'attention locale à fenêtre glissante."),
}


# ---------------------------------------------------------------------------
# Family classification & run scanning
# ---------------------------------------------------------------------------


def classify_task_family(cfg: dict[str, Any], run_name: str, data_source: str) -> dict[str, str]:
    """Group runs into strict apples-to-apples benchmark families."""
    data_cfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    data_dir = str(data_cfg.get("data_dir", "")).lower()
    tokenizer = str(data_cfg.get("tokenizer", "")).lower()
    name_l = run_name.lower()

    if data_source == "synthetic_mqar" or "mqar" in name_l:
        return {
            "id": "synthetic_mqar",
            "label": "Synthétique — MQAR (Mémoire Associative)",
            "metric_focus": "val_acc",
            "is_byte": "false",
            "description": (
                "Test de rappel clé→valeur multi-requêtes. Valide en ~15s si une architecture "
                "sait former des 'induction heads' ou mémoriser dynamiquement."
            ),
        }
    if data_source == "synthetic_reasoning" or "reasoning" in name_l or "pointer" in name_l:
        return {
            "id": "synthetic_reasoning",
            "label": "Synthétique — Raisonnement Multi-Sauts",
            "metric_focus": "val_acc",
            "is_byte": "false",
            "description": (
                "Suivi d'état latent en plusieurs étapes. Teste la capacité de raisonnement "
                "profond (idéal pour la Piste 1 Looped et la Piste 6 Diffusion)."
            ),
        }
    if data_source == "synthetic_copy" or "copy" in name_l:
        return {
            "id": "synthetic_copy",
            "label": "Synthétique — Copie Sélective",
            "metric_focus": "val_acc",
            "is_byte": "false",
            "description": "Recopie sélective dans le contexte (teste la fidélité mémoire).",
        }
    if tokenizer == "utf8-bytes" or "bytes" in data_dir or name_l.startswith("byte_"):
        return {
            "id": "fineweb_bytes",
            "label": "FineWeb-Edu — Niveau Octets (sans BPE)",
            "metric_focus": "bpb",
            "is_byte": "true",
            "description": (
                "Texte éducatif lu octet par octet (vocab=256). Comparé via BPB (Bits-Per-Byte) "
                "pour évaluer la Piste 3 (Dynamic Entropy Patching)."
            ),
        }
    if "tinystories" in data_dir or "tinystories" in name_l:
        return {
            "id": "tinystories",
            "label": "TinyStories (Histoires simples)",
            "metric_focus": "val_loss",
            "is_byte": "false",
            "description": "Validation langage rapide sur histoires courtes (vocabulaire simple).",
        }
    if "fineweb" in data_dir or name_l.startswith("fw_"):
        return {
            "id": "fineweb_bpe",
            "label": "FineWeb-Edu — Langage Web (BPE GPT-2)",
            "metric_focus": "val_loss",
            "is_byte": "false",
            "description": (
                "Vrai texte éducatif web (shard 25M+ tokens). Le juge de paix à iso-FLOPs pour "
                "comparer toutes les pistes face à baseline_gpt."
            ),
        }
    return {
        "id": data_source or "other",
        "label": f"Autres ({data_source or 'inconnu'})",
        "metric_focus": "val_loss",
        "is_byte": "false",
        "description": "Expériences personnalisées.",
    }


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _discover_run_dirs(runs_dir: Path) -> list[Path]:
    """Find all directories under runs_dir containing config.yaml, metrics.jsonl, or summary.json."""
    if not runs_dir.exists():
        return []
    found: set[Path] = set()
    for marker in ("summary.json", "metrics.jsonl", "config.yaml"):
        for p in runs_dir.rglob(marker):
            # Ignore tensorboard subdirectories or nested artifacts
            if p.parent.name == "tb":
                continue
            found.add(p.parent)
    return sorted(found, key=lambda d: d.stat().st_mtime, reverse=True)


def _compute_bpb(loss: float | None, is_byte: bool) -> float | None:
    if loss is None:
        return None
    if is_byte:
        return loss / math.log(2.0)
    return loss / (math.log(2.0) * BYTES_PER_BPE_TOKEN)


def _diagnose_run(run: dict[str, Any]) -> list[dict[str, str]]:
    """Produce human-readable French diagnostic badges for a single run."""
    diags: list[dict[str, str]] = []
    status = run["status"]
    eval_curve = run["eval_curve"]
    train_curve = run["train_curve"]

    if status == "running":
        pct = run.get("progress_pct", 0.0)
        diags.append(
            {
                "level": "info",
                "tag": f"EN COURS ({pct:.0f}%)",
                "detail": (
                    f"Étape {run.get('current_step', 0)}/{run.get('max_steps', '?')} — "
                    f"mise à jour détectée récemment."
                ),
            }
        )
    elif status == "incomplete":
        diags.append(
            {
                "level": "warn",
                "tag": "Interrompu",
                "detail": "Le run s'est arrêté avant la fin (pas de summary.json et plus d'activité récente).",
            }
        )

    # 1. Gradient stability check (ignore step 1 random-init spike)
    gnorms = [
        _safe_float(r.get("grad_norm"))
        for r in train_curve
        if int(r.get("step") or 0) > 1
    ]
    gnorms_clean = [g for g in gnorms if g is not None]
    if len(gnorms_clean) >= 3:
        sorted_g = sorted(gnorms_clean)
        med = sorted_g[len(sorted_g) // 2]
        peak = max(gnorms_clean)
        if peak > 10.0 or (med > 0 and peak > max(3.0, 4.0 * med)):
            diags.append(
                {
                    "level": "warn",
                    "tag": "Pic de gradient",
                    "detail": (
                        f"Grad norm max={peak:.2f} (médiane={med:.2f}). "
                        "Une secousse d'optimisation a eu lieu ; surveille si la loss repart bien."
                    ),
                }
            )
        else:
            diags.append(
                {
                    "level": "ok",
                    "tag": "Gradients stables",
                    "detail": f"Grad norm calme (médiane={med:.2f}, max={peak:.2f}) : entraînement numériquement sain.",
                }
            )

    # 2. Convergence & learning progress
    if len(eval_curve) >= 2:
        first_loss = _safe_float(eval_curve[0].get("val_loss"))
        last_loss = _safe_float(eval_curve[-1].get("val_loss"))
        best_loss = _safe_float(run.get("best_val_loss"))
        if first_loss and last_loss and first_loss > 0:
            drop_pct = 100.0 * (first_loss - last_loss) / first_loss
            if drop_pct < 2.0 and run.get("progress_pct", 0) >= 50:
                diags.append(
                    {
                        "level": "bad",
                        "tag": "Plateau / Apprentissage bloqué",
                        "detail": (
                            f"La val_loss n'a baissé que de {drop_pct:.1f}% ({first_loss:.3f} → {last_loss:.3f}). "
                            "Vérifie l'initialisation, le LR ou une limite structurelle de l'architecture."
                        ),
                    }
                )
            elif drop_pct >= 25.0:
                diags.append(
                    {
                        "level": "ok",
                        "tag": f"Forte baisse (-{drop_pct:.0f}%)",
                        "detail": f"val_loss passée de {first_loss:.3f} à {last_loss:.3f} : le modèle apprend clairement.",
                    }
                )
        if best_loss is not None and last_loss is not None and last_loss > best_loss * 1.05:
            diags.append(
                {
                    "level": "warn",
                    "tag": "Remontée en fin de run",
                    "detail": (
                        f"Dernière val_loss ({last_loss:.3f}) > meilleure ({best_loss:.3f}). "
                        "Possible début d'overfitting ou LR un peu élevé."
                    ),
                }
            )

    # 3. Overfitting gap (train vs val at latest matching step)
    if train_curve and eval_curve:
        last_t = _safe_float(train_curve[-1].get("train_loss"))
        last_v = _safe_float(eval_curve[-1].get("val_loss"))
        if last_t is not None and last_v is not None:
            gap = last_v - last_t
            if gap > 0.5:
                diags.append(
                    {
                        "level": "warn",
                        "tag": f"Écart train/val (+{gap:.2f})",
                        "detail": (
                            f"train_loss={last_t:.3f} vs val_loss={last_v:.3f} : "
                            "le modèle commence à mémoriser les exemples d'entraînement."
                        ),
                    }
                )

    # 4. Synthetic mastery check
    acc = _safe_float(run.get("final_val_acc"))
    if run["family_id"].startswith("synthetic_") and acc is not None:
        if acc >= 0.98:
            diags.append(
                {
                    "level": "ok",
                    "tag": "Tâche résolue (≥98%)",
                    "detail": f"Précision exacte {acc * 100:.2f}% : feu vert synthétique !",
                }
            )
        elif acc <= 0.25 and run.get("progress_pct", 0) >= 50:
            diags.append(
                {
                    "level": "bad",
                    "tag": f"Échec mécanisme ({acc * 100:.1f}%)",
                    "detail": (
                        "Plafonne au niveau d'un modèle incapable de résoudre la tâche "
                        "(ex. 1 couche sans induction head ou init bloquante)."
                    ),
                }
            )

    # 5. Architecture-specific signals
    custom = run.get("custom_metrics", {})
    if "val_state_norm" in custom and custom["val_state_norm"] > 80:
        diags.append(
            {
                "level": "warn",
                "tag": "Dérive norme latente",
                "detail": f"state_norm={custom['val_state_norm']:.1f} : les activations gonflent au fil des boucles.",
            }
        )
    if "val_compression_ratio" in custom:
        cr = custom["val_compression_ratio"]
        diags.append(
            {
                "level": "info",
                "tag": f"Compression {cr:.2f}× octets/patch",
                "detail": f"Le routeur d'entropie regroupe en moyenne {cr:.2f} octets dans chaque patch.",
            }
        )
    if "val_pkm_active_pct" in custom:
        diags.append(
            {
                "level": "info",
                "tag": f"PKM {custom['val_pkm_active_pct']:.2f}% actif",
                "detail": "Plus de 99% de la table mémoire reste froide à chaque token.",
            }
        )

    return diags


def _load_single_run(run_dir: Path, runs_root: Path, now_ts: float) -> dict[str, Any] | None:
    cfg_path = run_dir / "config.yaml"
    metrics_path = run_dir / "metrics.jsonl"
    summary_path = run_dir / "summary.json"
    probe_path = run_dir / "probe.json"

    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            cfg = {}

    summary: dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    records = JsonlLogger.read(metrics_path) if metrics_path.exists() else []
    train_curve = [r for r in records if r.get("type") == "train"]
    eval_curve = [r for r in records if r.get("type") == "eval"]

    if not summary and not cfg and not records:
        return None

    model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
    data_cfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    train_cfg = cfg.get("train", {}) if isinstance(cfg, dict) else {}

    run_name = str(summary.get("run_name") or train_cfg.get("run_name") or run_dir.name)
    arch = str(summary.get("arch") or model_cfg.get("arch") or "unknown")
    data_source = str(summary.get("data_source") or data_cfg.get("source") or "unknown")
    family = classify_task_family(cfg, run_name, data_source)
    is_byte = family["is_byte"] == "true"

    # Determine status: completed vs running vs incomplete
    max_steps = int(summary.get("steps") or train_cfg.get("max_steps") or 0)
    last_rec = records[-1] if records else {}
    current_step = int(summary.get("steps") or last_rec.get("step") or 0)

    if summary_path.exists():
        status = "completed"
    else:
        latest_mtime = metrics_path.stat().st_mtime if metrics_path.exists() else run_dir.stat().st_mtime
        age_s = max(0.0, now_ts - latest_mtime)
        # If updated within the last 5 minutes, consider it actively running
        status = "running" if age_s < 300.0 else "incomplete"

    progress_pct = 100.0 if status == "completed" else (
        min(99.9, 100.0 * current_step / max_steps) if max_steps > 0 else 0.0
    )

    # Derive live metrics when summary.json isn't written yet
    val_losses = [_safe_float(r.get("val_loss")) for r in eval_curve]
    val_losses_clean = [x for x in val_losses if x is not None]
    best_val_loss = _safe_float(summary.get("best_val_loss"))
    if best_val_loss is None and val_losses_clean:
        best_val_loss = min(val_losses_clean)

    last_eval = eval_curve[-1] if eval_curve else {}
    last_train = train_curve[-1] if train_curve else {}

    final_val_loss = _safe_float(summary.get("final_val_loss")) or _safe_float(last_eval.get("val_loss"))
    final_val_ppl = _safe_float(summary.get("final_val_ppl")) or _safe_float(last_eval.get("val_ppl"))
    final_val_acc = _safe_float(summary.get("final_val_acc"))
    if final_val_acc is None:
        final_val_acc = _safe_float(last_eval.get("val_acc"))

    tokens_seen = int(summary.get("tokens_seen") or last_rec.get("tokens_seen") or 0)
    flops_seen = _safe_float(summary.get("flops_seen")) or _safe_float(last_rec.get("flops_seen")) or 0.0
    elapsed_s = _safe_float(summary.get("elapsed_s")) or _safe_float(last_rec.get("elapsed_s")) or 0.0
    avg_tok_per_sec = _safe_float(summary.get("avg_tok_per_sec")) or _safe_float(last_train.get("tok_per_sec")) or 0.0
    peak_vram_mb = _safe_float(summary.get("peak_vram_mb")) or _safe_float(last_rec.get("peak_vram_mb")) or 0.0

    eta_s = None
    if status == "running" and current_step > 0 and max_steps > current_step and elapsed_s > 0:
        eta_s = elapsed_s * (max_steps - current_step) / current_step

    # Collect latest custom architecture metrics from eval/train
    standard_keys = {
        "type",
        "step",
        "tokens_seen",
        "flops_seen",
        "elapsed_s",
        "peak_vram_mb",
        "val_loss",
        "val_ppl",
        "val_acc",
        "train_loss",
        "grad_norm",
        "lr",
        "tok_per_sec",
    }
    custom_metrics: dict[str, float] = {}
    for k, v in last_eval.items():
        if k not in standard_keys:
            fv = _safe_float(v)
            if fv is not None:
                custom_metrics[k] = fv

    probe_data = None
    if probe_path.exists():
        try:
            probe_data = json.loads(probe_path.read_text(encoding="utf-8"))
        except Exception:
            probe_data = None

    rel_dir = str(run_dir.relative_to(runs_root)) if run_dir.is_relative_to(runs_root) else str(run_dir)
    mtime = (metrics_path if metrics_path.exists() else run_dir).stat().st_mtime

    run_obj: dict[str, Any] = {
        "id": rel_dir.replace("/", "__"),
        "run_dir": str(run_dir),
        "rel_dir": rel_dir,
        "run_name": run_name,
        "arch": arch,
        "track": ARCHITECTURE_CARDS.get(arch, {}).get("track", "Custom"),
        "data_source": data_source,
        "family_id": family["id"],
        "family_label": family["label"],
        "is_byte": is_byte,
        "status": status,
        "current_step": current_step,
        "max_steps": max_steps,
        "progress_pct": round(progress_pct, 1),
        "eta_s": eta_s,
        "params_total": summary.get("params_total"),
        "params_non_embedding": summary.get("params_non_embedding"),
        "n_layer": model_cfg.get("n_layer"),
        "d_model": model_cfg.get("d_model"),
        "n_head": model_cfg.get("n_head"),
        "seq_len": data_cfg.get("seq_len"),
        "model_extra": model_cfg.get("extra", {}),
        "lr": train_cfg.get("lr"),
        "precision": summary.get("precision") or train_cfg.get("precision"),
        "device": summary.get("device") or train_cfg.get("device"),
        "tokens_seen": tokens_seen,
        "flops_seen": flops_seen,
        "best_val_loss": best_val_loss,
        "final_val_loss": final_val_loss,
        "final_val_ppl": final_val_ppl,
        "final_val_acc": final_val_acc,
        "best_bpb": _compute_bpb(best_val_loss, is_byte),
        "avg_tok_per_sec": avg_tok_per_sec,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": elapsed_s,
        "custom_metrics": custom_metrics,
        "eval_curve": eval_curve,
        "train_curve": train_curve,
        "has_checkpoint": (run_dir / "best.pt").exists() or (run_dir / "last.pt").exists(),
        "probe": probe_data,
        "updated_ts": mtime,
        "notes": cfg.get("notes", "") if isinstance(cfg, dict) else "",
    }
    run_obj["diagnostics"] = _diagnose_run(run_obj)
    return run_obj


def _compare_family_runs(family_runs: list[dict[str, Any]]) -> list[str]:
    """Generate concise, didactic comparative insights for a benchmark family."""
    insights: list[str] = []
    usable = [r for r in family_runs if r.get("best_val_loss") is not None]
    if not usable:
        return ["En attente des premières évaluations sur cette famille."]

    baselines = [r for r in usable if r["arch"] == "baseline_gpt"]
    non_baselines = [r for r in usable if r["arch"] != "baseline_gpt"]

    # Best overall by val_loss
    best_loss_run = min(usable, key=lambda r: r["best_val_loss"])
    if best_loss_run["family_id"].startswith("synthetic_"):
        acc = best_loss_run.get("final_val_acc") or 0.0
        insights.append(
            f"Meilleur score actuel : {best_loss_run['run_name']} ({best_loss_run['arch']}) "
            f"avec {acc * 100:.2f}% de précision (loss={best_loss_run['best_val_loss']:.4f})."
        )
    elif best_loss_run["is_byte"]:
        insights.append(
            f"Meilleur modèle octet : {best_loss_run['run_name']} ({best_loss_run['arch']}) "
            f"avec {best_loss_run['best_bpb']:.3f} BPB (loss={best_loss_run['best_val_loss']:.4f})."
        )
    else:
        ppl = math.exp(min(best_loss_run["best_val_loss"], 20.0))
        insights.append(
            f"Meilleure qualité brute : {best_loss_run['run_name']} ({best_loss_run['arch']}) "
            f"avec val_loss={best_loss_run['best_val_loss']:.4f} (PPL={ppl:.1f}, BPB={best_loss_run['best_bpb']:.3f})."
        )

    # Compare challengers against strongest baseline
    if baselines and non_baselines:
        ref = min(baselines, key=lambda r: r["best_val_loss"])
        ref_loss = ref["best_val_loss"]
        ref_params = ref.get("params_total") or 0
        ref_tps = ref.get("avg_tok_per_sec") or 0

        for cand in sorted(non_baselines, key=lambda r: r["best_val_loss"])[:4]:
            delta = cand["best_val_loss"] - ref_loss
            c_params = cand.get("params_total") or 0
            param_note = ""
            if ref_params > 0 and c_params > 0 and abs(c_params - ref_params) / ref_params >= 0.05:
                pct = 100.0 * (c_params - ref_params) / ref_params
                sign = "+" if pct > 0 else ""
                param_note = f", {sign}{pct:.0f}% params"

            speed_note = ""
            c_tps = cand.get("avg_tok_per_sec") or 0
            if ref_tps > 0 and c_tps > 0:
                ratio = c_tps / ref_tps
                if ratio < 0.65:
                    speed_note = f" — attention : {ratio:.2f}× débit (kernel tax)"
                elif ratio > 1.15:
                    speed_note = f" — et {ratio:.2f}× plus rapide !"

            verdict = "bat la baseline" if delta < -0.01 else (
                "égale la baseline" if abs(delta) <= 0.03 else f"+{delta:.3f} loss vs baseline"
            )
            insights.append(
                f"{cand['run_name']} ({cand['track']}) : {verdict} ({ref['run_name']}{param_note}){speed_note}."
            )

    # Fastest run
    with_tps = [r for r in usable if (r.get("avg_tok_per_sec") or 0) > 0]
    if len(with_tps) >= 2:
        fastest = max(with_tps, key=lambda r: r["avg_tok_per_sec"])
        insights.append(
            f"Plus rapide sur RTX 5080 : {fastest['run_name']} à {fastest['avg_tok_per_sec']:,.0f} tok/s "
            f"(VRAM pic {fastest['peak_vram_mb']:.0f} Mo)."
        )

    return insights


def _load_suite_extras(runs_dir: Path) -> dict[str, Any]:
    """Load optional rich sweep outputs from part1_results.json and part2_results.json."""
    extras: dict[str, Any] = {}
    bench_dir = runs_dir / "bench_suite"
    for fname in ("part1_results.json", "part2_results.json"):
        fpath = bench_dir / fname
        if fpath.exists():
            try:
                raw = json.loads(fpath.read_text(encoding="utf-8"))
                for key in ("t4_memory_scaling", "t6_denoise_sweep", "t7_speculative", "t7_pruning"):
                    if key in raw:
                        extras[key] = raw[key]
                # Also attach quant_stats or pkm_cold_params by run_name
                run_extras = extras.setdefault("run_extras", {})
                for k, v in raw.items():
                    if isinstance(v, dict) and ("quant_stats" in v or "pkm_cold_params" in v):
                        run_extras[k] = {
                            ek: v[ek] for ek in ("quant_stats", "pkm_cold_params", "pkm_active_pct") if ek in v
                        }
            except Exception:
                pass
    return extras


def query_gpu_telemetry() -> dict[str, Any]:
    """Query live NVIDIA GPU stats via nvidia-smi (safe, fast, optional)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if not out:
            return {"available": False}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 7:
            return {"available": False}
        return {
            "available": True,
            "name": parts[0],
            "util_pct": _safe_float(parts[1]),
            "mem_used_mb": _safe_float(parts[2]),
            "mem_total_mb": _safe_float(parts[3]),
            "temp_c": _safe_float(parts[4]),
            "power_w": _safe_float(parts[5]),
            "power_limit_w": _safe_float(parts[6]),
        }
    except Exception:
        return {"available": False}


def collect_lab_state(runs_dir: str | Path = "runs", include_gpu: bool = True) -> dict[str, Any]:
    """Build the complete observability snapshot of the rsilab workspace."""
    root = Path(runs_dir)
    now_ts = time.time()
    run_dirs = _discover_run_dirs(root)
    runs: list[dict[str, Any]] = []
    for rd in run_dirs:
        item = _load_single_run(rd, root, now_ts)
        if item is not None:
            runs.append(item)

    extras = _load_suite_extras(root)
    run_extras = extras.get("run_extras", {})
    for r in runs:
        if r["run_name"] in run_extras:
            r["suite_extra"] = run_extras[r["run_name"]]

    # Group into families
    families_map: dict[str, dict[str, Any]] = {}
    for r in runs:
        fid = r["family_id"]
        if fid not in families_map:
            meta = classify_task_family(
                {"data": {"tokenizer": "utf8-bytes" if r["is_byte"] else "gpt2"}},
                r["run_name"],
                r["data_source"],
            )
            families_map[fid] = {
                "id": fid,
                "label": r["family_label"],
                "description": meta["description"],
                "metric_focus": meta["metric_focus"],
                "is_byte": r["is_byte"],
                "run_ids": [],
                "runs": [],
            }
        families_map[fid]["run_ids"].append(r["id"])
        families_map[fid]["runs"].append(r)

    # Order families nicely: FineWeb BPE first, then Bytes, then MQAR, then others
    order_pref = ["fineweb_bpe", "fineweb_bytes", "synthetic_mqar", "synthetic_reasoning", "tinystories"]
    ordered_families: list[dict[str, Any]] = []
    for fid in order_pref + [k for k in families_map if k not in order_pref]:
        if fid in families_map:
            fam = families_map[fid]
            fam["insights"] = _compare_family_runs(fam["runs"])
            # Don't duplicate full run dicts inside families payload; keep run_ids + insights
            ordered_families.append(
                {
                    "id": fam["id"],
                    "label": fam["label"],
                    "description": fam["description"],
                    "metric_focus": fam["metric_focus"],
                    "is_byte": fam["is_byte"],
                    "run_ids": fam["run_ids"],
                    "count": len(fam["run_ids"]),
                    "insights": fam["insights"],
                }
            )

    active_runs = [r for r in runs if r["status"] == "running"]
    completed_runs = [r for r in runs if r["status"] == "completed"]
    tested_arches = sorted({r["arch"] for r in runs if r["arch"] != "unknown"})

    # Compute track readiness summary
    track_status: list[dict[str, Any]] = []
    for arch_key, card in ARCHITECTURE_CARDS.items():
        arch_runs = [r for r in runs if r["arch"] == arch_key]
        synth_ok = any(
            r["family_id"].startswith("synthetic_") and (r.get("final_val_acc") or 0) >= 0.95
            for r in arch_runs
        )
        text_runs = [r for r in arch_runs if r["family_id"] in {"fineweb_bpe", "fineweb_bytes", "tinystories"}]
        best_text = min(
            (r for r in text_runs if r.get("best_val_loss") is not None),
            key=lambda r: r["best_val_loss"],
            default=None,
        )
        running_now = any(r["status"] == "running" for r in arch_runs)
        if arch_key == "speculative_gpt" and "t7_speculative" in extras:
            state = "tested"
        elif running_now:
            state = "running"
        elif best_text is not None:
            state = "tested"
        elif synth_ok:
            state = "synth_green"
        elif arch_runs:
            state = "in_progress"
        else:
            state = "ready"

        track_status.append(
            {
                "arch": arch_key,
                "track": card["track"],
                "title": card["title"],
                "tagline": card["tagline"],
                "run_count": len(arch_runs),
                "state": state,
                "best_text_loss": best_text["best_val_loss"] if best_text else None,
                "best_text_bpb": best_text["best_bpb"] if best_text else None,
                "best_text_run": best_text["run_name"] if best_text else None,
            }
        )

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generated_ts": now_ts,
        "runs_dir": str(root.resolve()),
        "gpu": query_gpu_telemetry() if include_gpu else {"available": False},
        "overview": {
            "total_runs": len(runs),
            "completed_runs": len(completed_runs),
            "active_runs": len(active_runs),
            "tested_arches": tested_arches,
            "total_tokens_trained": sum(r.get("tokens_seen") or 0 for r in runs),
            "total_gpu_seconds": sum(r.get("elapsed_s") or 0.0 for r in runs),
        },
        "narrative": _build_narrative_brief(runs, ordered_families, extras),
        "track_status": track_status,
        "families": ordered_families,
        "runs": runs,
        "suite_extras": {k: v for k, v in extras.items() if k != "run_extras"},
        "architectures": ARCHITECTURE_CARDS,
        "glossary": GLOSSARY,
        "custom_metric_labels": {
            k: {"label": v[0], "help": v[1]} for k, v in CUSTOM_METRIC_LABELS.items()
        },
    }


ARTIFACT_LINKS: dict[str, str] = {
    "looped_gpt": "artifacts/track1_looped.html",
    "pkm_gpt": "artifacts/track2_pkm.html",
    "entropy_patch_gpt": "artifacts/track3_patching.html",
    "ttt_gpt": "artifacts/track4_ttt.html",
    "bitnet_gpt": "artifacts/track5_bitnet.html",
    "block_diffusion_gpt": "artifacts/track6_diffusion.html",
    "speculative_gpt": "artifacts/track7_speculative.html",
}

TRACK_SHORT_NAMES: dict[str, tuple[str, str]] = {
    "baseline_gpt": ("Réf", "Transformer classique"),
    "looped_gpt": ("P1", "Profondeur récurrente (Looped)"),
    "pkm_gpt": ("P2", "Cerveau + Disque dur (PKM)"),
    "entropy_patch_gpt": ("P3", "Sans tokeniseur (Entropy Patching)"),
    "ttt_gpt": ("P4", "Mémoire fixe O(1) (TTT / DeltaNet)"),
    "bitnet_gpt": ("P5", "Poids ternaires 1.58-bit (BitNet)"),
    "block_diffusion_gpt": ("P6", "Génération par blocs (Diffusion)"),
    "speculative_gpt": ("P7", "Chirurgie & Décodage spéculatif"),
}


def _build_narrative_brief(
    runs: list[dict[str, Any]],
    families: list[dict[str, Any]],
    extras: dict[str, Any],
) -> dict[str, Any]:
    """Produce a concise, jargon-free French editorial brief + deduplicated track verdicts."""
    active = [r for r in runs if r["status"] == "running"]
    fw_runs = [r for r in runs if r["family_id"] == "fineweb_bpe" and r.get("best_val_loss") is not None]
    byte_runs = [r for r in runs if r["family_id"] == "fineweb_bytes" and r.get("best_val_loss") is not None]
    mqar_runs = [r for r in runs if r["family_id"] == "synthetic_mqar" and r.get("final_val_acc") is not None]

    # Reference baseline on FineWeb BPE
    fw_baselines = [r for r in fw_runs if r["arch"] == "baseline_gpt"]
    fw_ref = min(fw_baselines, key=lambda r: r["best_val_loss"]) if fw_baselines else None
    fw_winner = min(fw_runs, key=lambda r: r["best_val_loss"]) if fw_runs else None

    # Headline sentence
    if fw_winner and fw_ref and fw_winner["arch"] != "baseline_gpt":
        code, title = TRACK_SHORT_NAMES.get(fw_winner["arch"], ("?", fw_winner["arch"]))
        win_ppl = math.exp(min(fw_winner["best_val_loss"], 20.0))
        ref_ppl = math.exp(min(fw_ref["best_val_loss"], 20.0))
        headline = f"{title} ({code}) mène actuellement sur vrai texte."
        subheadline = (
            f"À chaque mot prédit, ce modèle n'hésite plus qu'entre ~{win_ppl:.0f} candidats "
            f"(contre ~{ref_ppl:.0f} pour la référence classique)."
        )
    elif fw_ref:
        ref_ppl = math.exp(min(fw_ref["best_val_loss"], 20.0))
        headline = "La référence classique tient encore la tête sur vrai texte."
        subheadline = (
            f"Le Transformer baseline hésite en moyenne entre ~{ref_ppl:.0f} mots ; "
            "les autres pistes sont en cours d'évaluation face à lui."
        )
    else:
        headline = "Le laboratoire est prêt à lancer ses premières comparaisons."
        subheadline = "Dès qu'un run termine sa première évaluation, la synthèse apparaît ici."

    # 3 crisp, plain-French lessons
    lessons: list[dict[str, str]] = []
    if active:
        cur = active[0]
        _, title = TRACK_SHORT_NAMES.get(cur["arch"], ("", cur["arch"]))
        eta_str = _fmt_duration(cur.get("eta_s"))
        lessons.append(
            {
                "kind": "live",
                "title": f"En cours : {title}",
                "text": (
                    f"Étape {cur['current_step']}/{cur['max_steps']} ({cur['progress_pct']:.0f}%) "
                    f"— fin estimée dans ~{eta_str} à {cur['avg_tok_per_sec']:,.0f} tokens/s."
                ),
            }
        )

    # Best FineWeb challenger insight
    fw_pkm = [r for r in fw_runs if r["arch"] == "pkm_gpt"]
    if fw_pkm and fw_ref:
        best_pkm = min(fw_pkm, key=lambda r: r["best_val_loss"])
        active_pct = best_pkm.get("custom_metrics", {}).get("val_pkm_active_pct", 0.1)
        if best_pkm["best_val_loss"] < fw_ref["best_val_loss"]:
            lessons.append(
                {
                    "kind": "win",
                    "title": "Séparer mémoire et raisonnement fonctionne",
                    "text": (
                        f"Le modèle PKM (P2) bat le Transformer classique tout en laissant "
                        f"{100.0 - active_pct:.1f}% de sa table mémoire au repos à chaque mot."
                    ),
                }
            )

    # Best Byte-level insight
    byte_base = [r for r in byte_runs if r["arch"] == "baseline_gpt"]
    byte_patch = [r for r in byte_runs if r["arch"] == "entropy_patch_gpt"]
    if byte_base and byte_patch:
        b_ref = min(byte_base, key=lambda r: r["best_bpb"] or 99)
        b_pat = min(byte_patch, key=lambda r: r["best_bpb"] or 99)
        cr = b_pat.get("custom_metrics", {}).get("val_compression_ratio")
        cr_txt = f" en regroupant {cr:.1f} octets par patch" if cr else ""
        verdict_txt = (
            "fait mieux que la lecture octet par octet"
            if (b_pat.get("best_bpb") or 99) < (b_ref.get("best_bpb") or 99)
            else "reste très proche de la lecture octet par octet"
        )
        lessons.append(
            {
                "kind": "info",
                "title": "Lire sans tokeniseur BPE (Piste 3)",
                "text": (
                    f"Le découpage dynamique par entropie {verdict_txt}{cr_txt} "
                    f"({b_pat['best_bpb']:.2f} vs {b_ref['best_bpb']:.2f} bits/octet)."
                ),
            }
        )

    # MQAR synthetic proof (Looped zero-init discovery)
    mqar_loop_ok = [r for r in mqar_runs if r["arch"] == "looped_gpt" and (r.get("final_val_acc") or 0) >= 0.98]
    if mqar_loop_ok:
        best_ml = max(mqar_loop_ok, key=lambda r: r.get("final_val_acc") or 0)
        lessons.append(
            {
                "kind": "win",
                "title": "Boucler un petit cerveau débloque le raisonnement (Piste 1)",
                "text": (
                    f"Sur le test de mémoire associative (MQAR), 1 seule couche bouclée 2× atteint "
                    f"{best_ml['final_val_acc'] * 100:.1f}% de précision (vs 21% sans boucle), "
                    "avec presque moitié moins de poids."
                ),
            }
        )

    # Deduplicated leaderboard rows (1 clean best run per architecture per view)
    def _best_per_arch(pool: list[dict[str, Any]], ref_run: dict[str, Any] | None, is_synth: bool = False) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in pool:
            grouped.setdefault(r["arch"], []).append(r)

        rows: list[dict[str, Any]] = []
        for arch, items in grouped.items():
            # Prefer running if no completed, else best val_loss (or highest acc for synthetic)
            completed = [x for x in items if x["status"] == "completed"]
            candidates = completed or items
            best = (
                max(candidates, key=lambda x: x.get("final_val_acc") or 0.0)
                if is_synth
                else min(candidates, key=lambda x: x.get("best_val_loss") if x.get("best_val_loss") is not None else 999.0)
            )
            code, title = TRACK_SHORT_NAMES.get(arch, ("•", arch))
            card = ARCHITECTURE_CARDS.get(arch, {})
            status = best["status"]

            if is_synth:
                acc = (best.get("final_val_acc") or 0.0) * 100.0
                score_label = f"{acc:.1f}% exact"
                score_pct = min(100.0, max(4.0, acc))
                tone = "win" if acc >= 95 else ("warn" if acc >= 50 else "muted")
                verdict = (
                    "Mécanisme prouvé : résout entièrement le test."
                    if acc >= 95
                    else "Limité par la structure (sert de témoin négatif)."
                )
            elif best.get("best_val_loss") is not None:
                loss = best["best_val_loss"]
                ppl = math.exp(min(loss, 20.0))
                if ref_run and best["id"] != ref_run["id"] and ref_run.get("best_val_loss"):
                    diff = loss - ref_run["best_val_loss"]
                    if diff < -0.01:
                        tone = "win"
                        score_label = f"Bat la réf. (−{abs(diff):.2f})"
                        verdict = f"Meilleur que la référence (~{ppl:.0f} mots d'hésitation)."
                    elif abs(diff) <= 0.04:
                        tone = "info"
                        score_label = f"Égale la réf. ({diff:+.2f})"
                        verdict = f"Qualité quasi identique à la référence (~{ppl:.0f} mots)."
                    else:
                        tone = "muted"
                        score_label = f"+{diff:.2f} vs réf."
                        verdict = f"Légèrement derrière en qualité brute (~{ppl:.0f} mots), à lire selon sa taille/mémoire."
                else:
                    tone = "ref" if arch == "baseline_gpt" else "info"
                    score_label = f"~{ppl:.0f} mots" if not best["is_byte"] else f"{best['best_bpb']:.2f} bits/octet"
                    verdict = "Mètre-étalon du labo pour comparer toutes les pistes." if arch == "baseline_gpt" else card.get("tagline", "")

                # Normalized bar (lower loss = fuller bar)
                ref_l = (ref_run.get("best_val_loss") if ref_run else loss) or loss
                score_pct = max(12.0, min(100.0, 78.0 + (ref_l - loss) * 90.0))
            else:
                tone = "live" if status == "running" else "muted"
                score_label = f"En cours · {best['progress_pct']:.0f}%" if status == "running" else "En attente"
                score_pct = max(6.0, best.get("progress_pct", 0.0))
                verdict = card.get("tagline", "")

            if status == "running":
                tone = "live"
                score_label = f"En cours · {best['progress_pct']:.0f}%"

            # Compact hardware note (size / speed)
            meta_parts: list[str] = []
            if best.get("params_total"):
                meta_parts.append(f"{best['params_total'] / 1e6:.1f}M params")
            if best.get("avg_tok_per_sec"):
                meta_parts.append(f"{best['avg_tok_per_sec'] / 1000:.0f}k tok/s")

            rows.append(
                {
                    "run_id": best["id"],
                    "run_name": best["run_name"],
                    "arch": arch,
                    "code": code,
                    "title": title,
                    "tagline": card.get("tagline", ""),
                    "verdict": verdict,
                    "score_label": score_label,
                    "score_pct": round(score_pct, 1),
                    "tone": tone,
                    "status": status,
                    "meta": " · ".join(meta_parts),
                    "artifact_href": ARTIFACT_LINKS.get(arch),
                    "sort_val": (
                        -(best.get("final_val_acc") or 0.0)
                        if is_synth
                        else (best.get("best_val_loss") if best.get("best_val_loss") is not None else 999.0)
                    ),
                }
            )
        rows.sort(key=lambda x: x["sort_val"])
        return rows

    fw_all = [r for r in runs if r["family_id"] == "fineweb_bpe"]
    byte_all = [r for r in runs if r["family_id"] == "fineweb_bytes"]
    mqar_all = [r for r in runs if r["family_id"] == "synthetic_mqar"]

    byte_ref = min([r for r in byte_runs if r["arch"] == "baseline_gpt"], key=lambda r: r["best_val_loss"], default=None)

    views = [
        {
            "id": "fineweb_bpe",
            "label": "Texte réel",
            "subtitle": "FineWeb-Edu · Qui comprend le mieux du vrai texte anglais ?",
            "rows": _best_per_arch(fw_all, fw_ref, is_synth=False),
        },
        {
            "id": "fineweb_bytes",
            "label": "Sans tokeniseur",
            "subtitle": "Octets bruts · Peut-on supprimer le BPE sans perdre en qualité ?",
            "rows": _best_per_arch(byte_all, byte_ref, is_synth=False),
        },
        {
            "id": "synthetic_mqar",
            "label": "Test mémoire (MQAR)",
            "subtitle": "Test rapide en 15s · Le modèle sait-il retrouver une info précise ?",
            "rows": _best_per_arch(mqar_all, None, is_synth=True),
        },
    ]
    views = [v for v in views if v["rows"]]

    # Collect probed runs for the qualitative "Voir le modèle parler" showcase
    probed = [
        {
            "run_id": r["id"],
            "run_name": r["run_name"],
            "title": TRACK_SHORT_NAMES.get(r["arch"], ("", r["arch"]))[1],
            "code": TRACK_SHORT_NAMES.get(r["arch"], ("•", ""))[0],
            "step": r["probe"].get("step"),
            "samples": r["probe"].get("samples", []),
        }
        for r in runs
        if r.get("probe") and r["probe"].get("samples")
    ]

    return {
        "headline": headline,
        "subheadline": subheadline,
        "lessons": lessons[:3],
        "views": views,
        "probed": probed,
        "has_t7": "t7_speculative" in extras,
    }


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(seconds), 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m"


def generate_digest_markdown(state: dict[str, Any]) -> str:
    """Generate an ultra-didactic, high-level French Markdown digest of the lab."""
    ov = state["overview"]
    runs_by_id = {r["id"]: r for r in state["runs"]}
    lines: list[str] = [
        "# Journal Pédagogique du Labo `rsilab`",
        "",
        f"> Généré automatiquement le **{state['generated_at']}** — "
        f"**{ov['total_runs']} runs** ({ov['completed_runs']} terminés, {ov['active_runs']} en cours) | "
        f"**{ov['total_tokens_trained'] / 1e6:.1f}M tokens** traités | "
        f"Temps GPU cumulé : **{_fmt_duration(ov['total_gpu_seconds'])}**.",
        "",
    ]

    # Live section
    active = [r for r in state["runs"] if r["status"] == "running"]
    if active:
        lines.append("## En cours sur ta machine (LIVE)")
        lines.append("")
        for r in active:
            loss_s = f"{r['final_val_loss']:.4f}" if r.get("final_val_loss") is not None else "en attente"
            eta_s = _fmt_duration(r.get("eta_s"))
            lines.append(
                f"- **{r['run_name']}** (`{r['arch']}`, {r['track']}) — "
                f"étape **{r['current_step']}/{r['max_steps']}** ({r['progress_pct']:.0f}%) | "
                f"val_loss={loss_s} | {r['avg_tok_per_sec']:,.0f} tok/s | "
                f"VRAM {r['peak_vram_mb']:.0f} Mo | ETA ~{eta_s}"
            )
        lines.append("")

    # Per-family synthesis
    lines.append("## Résultats par terrain de jeu (comparaisons équitables)")
    lines.append("")
    for fam in state["families"]:
        lines.append(f"### {fam['label']}")
        lines.append(f"*{fam['description']}*")
        lines.append("")
        for ins in fam["insights"]:
            lines.append(f"- {ins}")
        lines.append("")

        fam_runs = [runs_by_id[rid] for rid in fam["run_ids"] if rid in runs_by_id]
        fam_runs.sort(
            key=lambda r: (
                r.get("best_val_loss") is None,
                r.get("best_val_loss") if r.get("best_val_loss") is not None else 999.0,
            )
        )
        lines.append("| Run | Piste / Arch | Statut | Params | Best Loss | PPL / Acc | BPB | Débit (tok/s) | Diagnostic clé |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
        for r in fam_runs:
            params_s = f"{r['params_total'] / 1e6:.2f}M" if r.get("params_total") else "—"
            loss_s = f"{r['best_val_loss']:.4f}" if r.get("best_val_loss") is not None else "—"
            if fam["id"].startswith("synthetic_") and r.get("final_val_acc") is not None:
                second_s = f"{r['final_val_acc'] * 100:.2f}%"
            elif r.get("best_val_loss") is not None:
                second_s = f"PPL {math.exp(min(r['best_val_loss'], 20.0)):.1f}"
            else:
                second_s = "—"
            bpb_s = f"{r['best_bpb']:.3f}" if r.get("best_bpb") is not None else "—"
            tps_s = f"{r['avg_tok_per_sec']:,.0f}" if r.get("avg_tok_per_sec") else "—"
            diag_tags = ", ".join(d["tag"] for d in r.get("diagnostics", [])[:2]) or "—"
            lines.append(
                f"| `{r['run_name']}` | {r['track']} (`{r['arch']}`) | {r['status']} | "
                f"{params_s} | {loss_s} | {second_s} | {bpb_s} | {tps_s} | {diag_tags} |"
            )
        lines.append("")

    # Track board
    lines.append("## Avancement des 7 Pistes Architecturales")
    lines.append("")
    lines.append("| Piste | Architecture | Runs | Meilleur texte (Loss / BPB) | Idée en 1 phrase |")
    lines.append("|---|---|---:|---|---|")
    for t in state["track_status"]:
        txt = (
            f"{t['best_text_loss']:.3f} ({t['best_text_bpb']:.3f} BPB)"
            if t["best_text_loss"] is not None
            else "Pas encore testé sur texte"
        )
        lines.append(f"| **{t['track']}** | `{t['arch']}` | {t['run_count']} | {txt} | {t['tagline']} |")
    lines.append("")

    # Mini reading guide
    lines.append("## Mini-Guide pour lire ces chiffres en 30 secondes")
    lines.append("")
    lines.append(
        "1. **Ne compare jamais deux familles entre elles** : une `val_loss` de 1.2 sur des octets "
        "(vocab=256) est très différente d'une `val_loss` de 5.1 sur du BPE (vocab=50 304). "
        "Pour les comparer, regarde le **BPB (Bits-Per-Byte)**."
    )
    lines.append(
        "2. **La vraie juge, c'est la courbe Iso-FLOPs** : un modèle qui obtient une `val_loss` plus basse "
        "pour le même nombre de `flops_seen` apprend réellement mieux par unité de calcul."
    )
    lines.append(
        "3. **Regarde toujours le triangle Qualité / Taille / Vitesse** : un modèle avec -40% de paramètres "
        "qui égale la baseline est déjà un énorme succès pour l'inférence locale."
    )
    lines.append("")

    return "\n".join(lines)
