# rsilab — Laboratoire de Recherche d'Architectures LLM Open-Source

Espace de travail modulaire pour prototyper, benchmarker et comparer rigoureusement de nouvelles architectures de modèles de langage texte (à **iso-FLOPs**, **iso-paramètres** et **iso-temps**) avant passage à l'échelle sur gros GPUs cloud.

## Matériel ciblé (poste local)
- **GPU** : NVIDIA GeForce RTX 5080 (16 Go VRAM, Blackwell `sm_120`, BF16 / SDPA FlashAttention natif)
- **CPU** : Intel Core Ultra 9 285K (24 threads)
- **Stack** : Python 3.12 via `uv`, PyTorch `cu130`, Triton, Hugging Face `datasets`/`transformers`, `tiktoken`

## Structure du projet

```text
rsi/
├── pyproject.toml           # Dépendances gérées par uv (PyTorch cu130)
├── ROADMAP.md               # Les 7 pistes architecturales, hypothèses & protocoles
├── configs/                 # Configs YAML reproductibles (synthétiques, TinyStories, FineWeb-Edu)
├── src/rsilab/
│   ├── config.py            # Dataclasses typées + overrides CLI
│   ├── models/
│   │   ├── registry.py      # Interface BaseLM + décorateur @register_model("...")
│   │   ├── layers.py        # Briques réutilisables (RMSNorm, RoPE, SwiGLU, CausalSDPA)
│   │   └── baseline_gpt.py  # Baseline Transformer moderne (Llama/SmolLM-style)
│   ├── data/
│   │   ├── synthetic.py     # Benchmarks instantanés: MQAR, Multi-Hop Reasoning, Selective Copy
│   │   ├── memmap.py        # Dataloader binaire numpy.memmap (zéro goulot)
│   │   └── prepare.py       # Streaming HF -> shards uint16 (TinyStories, FineWeb-Edu, SmolLM)
│   ├── engine/
│   │   ├── trainer.py       # Boucle BF16, cosine LR, grad accum, FLOPs, VRAM, JSONL + TB
│   │   └── metrics.py       # Leaderboard Rich & graphiques iso-FLOPs
│   └── utils/               # Détection hardware, seeds, logging
├── scripts/
│   ├── check_env.py         # Diagnostic matériel + benchmark BF16/SDPA RTX 5080
│   ├── prepare_data.py      # Création de shards binaires depuis Hugging Face
│   ├── train.py             # Lancement unifié d'un run
│   └── compare_runs.py      # Comparaison & plots des runs dans runs/
├── experiments/             # Futurs prototypes dédiés par piste (01_looped/, 02_ttt/, ...)
├── tests/                   # Tests pytest (shapes, synthétique, smoke test)
├── data/                    # Shards binaires pré-tokenisés (gitignored)
└── runs/                    # Checkpoints, metrics.jsonl, summary.json, TB (gitignored)
```

## Démarrage rapide

### 1. Vérifier l'environnement & la RTX 5080
```bash
uv run python scripts/check_env.py
```

### 2. Lancer un benchmark synthétique (~30s sur RTX 5080, zéro téléchargement)
```bash
# Multi-Query Associative Recall (idéal Piste 4: TTT / Fast Weights)
uv run python scripts/train.py --config configs/synth_mqar_baseline.yaml

# Raisonnement latent multi-sauts modulaire (idéal Piste 1: Looped / Piste 6: Block Diffusion)
uv run python scripts/train.py --config configs/synth_reasoning_baseline.yaml
```

### 3. Préparer un vrai dataset texte (streaming Hugging Face -> `.bin` local)
```bash
# Voir toutes les recettes (tinystories, fineweb-edu, smollm-cosmopedia, smollm-python)
uv run python scripts/prepare_data.py --list

# Sanity check rapide : 50M tokens de TinyStories (~100 Mo sur disque)
uv run python scripts/prepare_data.py --dataset tinystories --max-tokens 50000000

# Benchmark sérieux : 200M tokens de FineWeb-Edu sample-10BT (~400 Mo sur disque)
uv run python scripts/prepare_data.py --dataset fineweb-edu --max-tokens 200000000
```

Puis lancer la baseline :
```bash
uv run python scripts/train.py --config configs/tinystories_25m_baseline.yaml
uv run python scripts/train.py --config configs/fineweb_60m_baseline.yaml
```

### 4. Comparer les runs (iso-FLOPs / perplexité / précision / débit)
```bash
uv run python scripts/compare_runs.py --sort-by best_val_loss
uv run python scripts/compare_runs.py --plot runs/iso_flops.png --x flops_seen --y val_loss
```

Visualiser avec TensorBoard :
```bash
uv run tensorboard --logdir runs
```

### 5. Surcharger n'importe quel hyperparamètre depuis la CLI
```bash
uv run python scripts/train.py --config configs/synth_mqar_baseline.yaml \
  --set train.max_steps=300 model.n_layer=4 train.run_name=mqar_4L
```

## Ajouter une nouvelle architecture

1. Créer un module dans `src/rsilab/models/` (ex: `looped_gpt.py`) qui hérite de `BaseLM` et utilise `@register_model("looped_gpt")`.
2. Implémenter `forward(input_ids, targets=None) -> ModelOutput` (et optionnellement `aux_loss`, `metrics` pour logger ex. la profondeur moyenne de boucle, et `estimate_flops_per_token()` pour des courbes iso-FLOPs honnêtes).
3. Importer le module dans `src/rsilab/models/__init__.py`.
4. Créer une config YAML dans `configs/` pointant sur `model.arch: looped_gpt` et comparer contre `baseline_gpt` !

## Notes utiles (WSL2 / RTX 5080)
- **`torch.compile` / Triton** : activé automatiquement sans `sudo` grâce au compilateur C userspace `ziglang` ([scripts/zig_cc.sh](scripts/zig_cc.sh)). Il suffit de mettre `train.compile_model: true` dans les configs.
- **RAM WSL2** : configurée à **48 Go** (+ 16 Go swap) dans `C:\Users\Niss\.wslconfig` (un redémarrage WSL via `wsl --shutdown` dans PowerShell applique la nouvelle limite).
- **Runs longs (8–12h)** : utiliser `configs/fineweb_125m_12h_baseline.yaml` (~125M params, 2.5B tokens Chinchilla-optimal sur FineWeb-Edu).
- **Tests** : `uv run pytest` et `uv run ruff check .`.
