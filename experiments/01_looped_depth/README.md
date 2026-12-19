# Expérience 01 — Profondeur Récurrente (`looped_gpt`) sur MQAR

## Hypothèse
Un Transformer 1 couche (`baseline_gpt` 1L) est mathématiquement incapable de former une *induction head* sur MQAR (il faut au minimum 2 passes d'attention : décalage clé→valeur puis matching requête→clé).
Un `looped_gpt` **1 couche bouclée 2×** possède le **même nombre de paramètres (~0.22M)** que `baseline_1L`, mais une profondeur effective de 2 (mêmes FLOPs que `baseline_2L` qui coûte **2× plus de paramètres**).

## Découverte clé (stabilité d'initialisation)
Lors des premiers runs, `looped_gpt` (1L×2) plafonnait à **~21 %** comme un modèle 1 couche, même avec AdaLN ou LoRA par itération.
**Cause racine** : `step_emb` initialisé à $\mathcal{N}(0, 0.02)$ (même variance que `tok_emb`) ajoutait un vecteur constant identique sur tous les tokens dès la boucle 0, écrasant le contraste d'attention initial et empêchant l'émergence des *induction heads*.
**Correction** : initialisation à **zéro** de `step_emb` (appliqué uniquement pour $k > 0$) dans [looped_gpt.py](file:///home/nisseya/rsi/src/rsilab/models/looped_gpt.py).

## Résultats (RTX 5080, BF16 + `torch.compile` Triton, 800 steps)

| Modèle | Params | FLOPs totaux | Best Val Loss | Val Acc (step 200 → 800) | Temps |
|---|---:|---:|---:|---:|---:|
| `baseline_gpt` 1L (iso-params) | 0.22M | 9.03e12 | 1.9411 | 19.6 % → **20.83 %** | 11.8 s |
| `looped_gpt` 1L×2 (init naïve σ=0.02) | 0.22M | 1.81e13 | 1.9390 | 20.1 % → **21.14 %** | 14.0 s |
| `looped_gpt` 1L×2 + AdaLN (**zero-init**) | **0.22M** | 1.81e13 | 0.0024 | **88.3 %** → **99.94 %** | 13.3 s |
| `looped_gpt` 1L×2 + AdaLN + LoRA r=16 (**zero-init**) | **0.26M** | 1.81e13 | **0.0000** | 83.6 % → **100.00 %** | 15.7 s |
| `baseline_gpt` 2L (iso-FLOPs, 2× params) | 0.43M | 1.81e13 | **0.0000** | 80.1 % → **100.00 %** | 13.2 s |

## Conclusion & suite
- **Feu vert synthétique validé** : à **iso-paramètres** (0.22M), la récurrence passe de 20.8 % à **99.94 %** ; avec un micro-LoRA par itération (0.26M, −40 % de paramètres vs 2L), elle atteint **100.00 %** (`loss = 0.0000`) à iso-FLOPs.
- **Prochaine étape** : tester `looped_gpt` (ex. 6L×2 vs 12L dense) sur **FineWeb-Edu** en run long (6–12h sur RTX 5080) à iso-FLOPs et iso-paramètres !
