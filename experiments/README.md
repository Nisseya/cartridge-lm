# Experiments

Ce dossier accueille les notes de labo, scripts d'analyse ponctuels et prototypes dédiés par piste :

- `01_looped_depth/` — Profondeur récurrente & compute adaptatif
- `02_brain_memory/` — Mémoire externe / PKM
- `03_entropy_patching/` — Patching dynamique au niveau octet
- `04_ttt_fast_weights/` — Fast Weights, DeltaNet & Test-Time Training
- `05_subbyte_sparse/` — Ternaire 1.58-bit & précision mixte
- `06_block_diffusion/` — Block Diffusion discrète
- `07_surgery_speculative/` — Chirurgie open-weights & décodage spéculatif intégré

Convention recommandée pour chaque expérience :
1. Poser une **hypothèse falsifiable** claire (ex. *"2 couches bouclées 4x battent 4 couches denses sur 6-hop reasoning à iso-paramètres"*).
2. Enregistrer la config YAML exacte utilisée et comparer les runs via `uv run python scripts/compare_runs.py`.
3. Ne promouvoir un modèle dans `src/rsilab/models/` qu'une fois validé par un test unitaire dans `tests/`.
