# SVD pondérée, puis court réentraînement

**Idée.** Suite de [`svd-dct`](../svd-dct/) : chaque matrice devient deux matrices plus petites, initialisées par la SVD pondérée par les activations, puis entraînées à reproduire les probabilités du modèle d'origine (distillation).

**Verdict : le réentraînement aide nettement, mais 60 pas ne suffisent pas.** La perte baissait encore à l'arrêt sur la version à 50 %. L'essai est resté volontairement court, sur CPU.

| Nombres conservés | Accord avant | Accord après 60 pas | Perplexité avant → après | ms/token (CPU) |
|---|---|---|---|---|
| 100 % (origine) | — | 100 % | 14,0 | 25,5 |
| 50 % | 34,5 % | **55,9 %** | 128 → 33,1 | 20,4 |
| 25 % | 9,4 % | **37,7 %** | 1 689 → 97,6 | 16,9 |

**Limites.** SmolLM2-135M-Instruct 4 bits, 60 pas de 4 × 256 tokens, une seule graine, 32 documents de test. Les latences CPU sont bruitées, et sur un modèle aussi petit le surcoût de Python en masque une partie.

## Fichiers

- `code/svd_reentraine.py` : réglable par variables d'environnement (`FRACS`, `STEPS`, `BS`, `LR`, `N`, `THREADS`, `OUT`). Essai publié : `FRACS=0.5,0.25 STEPS=60 BS=4`, les autres réglages n'ayant pas été consignés.
- `code/latence_fact.py` : latence de génération avec des matrices factorisées.
- `code/commun.py` : copie de celui de `svd-dct`.
- `resultats/resultats_cpu_60pas.json`, `resultats/journal_cpu_60pas.txt`.
