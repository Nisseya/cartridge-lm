# Feuille de Route — Recherche Architecturale (7 Pistes)

Protocole expérimental commun : **toujours valider le mécanisme sur un benchmark synthétique (5–15 min)** avant de dépenser des heures de GPU sur TinyStories ou FineWeb-Edu, et **toujours comparer à `baseline_gpt` à iso-FLOPs / iso-paramètres / débit réel (`tok/s`)**.

---

## Piste 1 — Compute Adaptatif dans l'Espace Latent (Profondeur Récurrente / Looped)
- **Idée** : Un bloc Transformer partagé qui boucle $K$ fois dans l'espace latent avant d'émettre un token, avec critère d'arrêt adaptatif (Early-Exit / ACT / entropie) ou injection d'embeddings d'itération.
- **Validation rapide** : `configs/synth_reasoning_baseline.yaml` (suivi d'état modulaire multi-sauts à 6–12 hops : comparer 2 couches bouclées $4\times$ vs 8 couches classiques à iso-FLOPs et à iso-paramètres).
- **Passage au texte** : `tinystories` (25M) puis `fineweb-edu` (60M) ou greffe récurrente sur `SmolLM2-135M` / `360M`.
- **Métriques clés** : précision exacte par profondeur de hop, perplexité à iso-FLOPs, variance/dérive des normes d'activations sur $N$ boucles, moyenne de boucles par token.

## Piste 2 — Séparer le « Cerveau » (Raisonnement) du « Disque Dur » (Savoir)
- **Idée** : Petit backbone dense + mémoire adressable creuse (Product Key Memory / table de clés-valeurs déportée en RAM CPU ou GPU creux) interrogée sur 1–2 couches.
- **Validation rapide** : `synthetic_mqar` à grande capacité de clés ou corpus factuel fermé (Wikipedia filtré / faits synthétiques).
- **Métriques clés** : perplexité vs ratio VRAM active / mémoire froide, latence d'accès CPU↔GPU.

## Piste 3 — Dynamic Entropy Patching (Sortir du BPE)
- **Idée** : Entrée directe au niveau octet + micro-modèle d'entropie locale regroupant les octets prévisibles en patchs dynamiques avant le gros backbone.
- **Validation rapide** : `smollm-python` (code) et tâches arithmétiques/caractères où BPE échoue.
- **Métriques clés** : bits-per-byte (BPB) à iso-FLOPs (pour comparer équitablement octet vs BPE), taux de compression moyen des patchs, débit réel.

## Piste 4 — Tuer le KV-Cache : Fast Weights & Test-Time Training (TTT)
- **Idée** : Remplacer tout ou partie de l'attention quadratique par un état caché neuronal mis à jour à la volée (delta-rule, Hebbian, mini-MLP gradient step), idéalement hybride 3 couches $O(1)$ + 1 couche Sliding Window Attention.
- **Validation rapide** : `configs/synth_mqar_baseline.yaml` et `synthetic_copy` (variation `seq_len` 128 → 2048, `num_kv_pairs` 16 → 128).
- **Passage au texte** : `tinystories` puis `fineweb-edu` à contexte long (`seq_len` 1024–4096).
- **Métriques clés** : rappel exact MQAR vs taille d'état caché, VRAM à contexte long, débit `tok/s`.

## Piste 5 — Sub-Byte Native & Sparsité Extrême (1.58-bit / Mixte Structurelle)
- **Idée** : Quantization-Aware Training ternaire $\{-1, 0, +1\}$ (STE) + précision mixte structurelle (BF16 sur couches/canaux critiques, sub-byte ailleurs) + micro-MoE.
- **Note pragmatique** : à coupler avec des kernels Triton custom pour mesurer un vrai gain temps réel (évite le piège de la *kernel tax*).

## Piste 6 — Block Diffusion (Hybride Autorégressif + Diffusion Discrète)
- **Idée** : Génération causale bloc par bloc (blocs de 16 ou 32 tokens) avec débruitage parallèle itératif intra-bloc (masquage absorbant / MDLM).
- **Validation rapide** : `synthetic_reasoning` + `smollm-python` (code / planification à iso-FLOPs contre `baseline_gpt`).
- **Métriques clés** : qualité vs nombre de steps de débruitage (levier test-time compute), perplexité / pass@1, débit de génération.

## Piste 7 — Chirurgie & Décodage Spéculatif Intégré (Open-Weights)
- **Idée** : Partir d'un modèle open-weights (`SmolLM2-135M/360M/1.7B`, `OLMo-2`, `Pythia`), pruner/distiller des têtes ou greffer une tête récurrente spéculative multi-tokens sur les hidden states.
- **Métriques clés** : taux d'acceptation moyen des tokens draftés, speedup réel `tok/s` à qualité identique.

---

## Échelles locales sur RTX 5080 (runs de quelques secondes à 12h)
Avec ~108 TFLOPS BF16 + `torch.compile` (Triton) + 16 Go VRAM, la RTX 5080 permet trois paliers très propres avant toute location cloud :
1. **Validation mécanisme (5 s – 5 min)** : synthétique (`MQAR`, `ModularReasoning`, `SelectiveCopy`), 0.5M–3M params.
2. **Validation langage rapide (1 – 3 h)** : 50M–60M params sur 200M–500M tokens (`fineweb-edu`, `smollm-python`, `tinystories`).
3. **Run sérieux Chinchilla-optimal (~8 – 12 h)** : **~125M params sur 2.5B tokens** (`configs/fineweb_125m_12h_baseline.yaml`, échelle GPT-2 Small / SmolLM-135M).

## Règle de passage sur GPU Cloud
On ne loue un gros GPU (H100 / multi-GPU) qu'une fois les **3 feux verts locaux** validés sur la RTX 5080 :
1. **Feu vert synthétique** : le mécanisme bat ou égale la baseline sur la tâche ciblée (ex: MQAR ou multi-hop reasoning).
2. **Feu vert texte 60M–125M (run 3h–12h)** : courbe `val_loss` vs `flops_seen` compétitive ou supérieure à `baseline_gpt` sur FineWeb-Edu / SmolLM.
3. **Feu vert système** : pas d'effondrement de débit réel (`tok/s`) ni d'explosion VRAM.
