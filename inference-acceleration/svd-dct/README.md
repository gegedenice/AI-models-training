# SVD et DCT : compresser les matrices comme des images

**Question.** Les techniques de compression d'images (SVD tronquée, DCT 8×8 et quantification façon JPEG) fonctionnent-elles sur les 210 matrices linéaires de SmolLM2-135M-Instruct ?

**Verdict : la DCT est à abandonner et la SVD simple détruit le modèle.** Seule la SVD **pondérée par les activations** garde un signal ; elle est poursuivie dans [`svd-reentrainement`](../svd-reentrainement/).

## Qualité

| Méthode | Réglage | Accord | Perplexité (réf. 16,2) |
|---|---|---|---|
| SVD simple | 90 % des nombres | 0,4 % | 3,7 millions |
| SVD pondérée | 90 % | 56,6 % | 33,5 |
| | 75 % | 47,9 % | 52,7 |
| | 50 % | 29,5 % | 221 |
| | 25 % | 10,8 % | 2 280 |
| Quantification par blocs | 4,5 bits par poids | 77,3 % | 19,7 |
| | 3,5 bits | 54,1 % | 41,1 |
| DCT 8×8 + entropie | 3,78 bits | 71,0 % | 22,8 |
| Même chose **sans** DCT | 3,77 bits | **72,6 %** | 20,8 |
| Table JPEG | 2,36 bits | 1,9 % | 126 896 |

**Pourquoi la DCT échoue.** Dans une photo, les basses fréquences portent 96 % de l'énergie. Dans ces matrices, elles en portent 25 %, comme du hasard : deux lignes voisines n'ont aucune raison de se ressembler.

## Temps CPU des produits de matrices

SVD à 90 / 75 / 50 / 25 % des nombres : ×0,94 / ×1,15 / ×1,75 / ×2,95. Décompresser la DCT prend 460 ms, contre 10,7 ms pour le calcul direct.

**Limites.** Le modèle de référence est déjà en 4 bits (Q4_1). Mesures sur 32 extraits de 256 tokens de documentation technique en anglais, sans génération libre.

## Fichiers

- `code/commun.py` : chargement du modèle, textes, méthodes de compression.
- `code/qualite.py PARTIE` (0 à 3), `code/spectre.py`, `code/latence.py`.
- `resultats/qualite.csv`, `spectre.csv`, `latence.csv`.

Les poids viennent du paquet PyPI `llm-smollm2`, qui contient le GGUF. Adapter les chemins `GG` et `SP` au début de `commun.py`.
