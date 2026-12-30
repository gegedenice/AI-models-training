# UMAP, t-SNE et AnchorMap sur les matrices de poids

**Question.** Une réduction de dimension **non linéaire** des neurones permet-elle de compresser les matrices, ou de regrouper des neurones pour calculer moins ?

**Verdict : non, sans réentraînement.** Ces cartes restent utiles pour visualiser des activations, pas pour calculer.

## Revenir de la carte à la matrice

Énergie perdue, en moyenne sur 21 matrices de SmolLM2-135M-Instruct 4 bits (avec le meilleur des deux décodeurs essayés) :

| Carte | Perte | ACP de même dimension |
|---|---|---|
| UMAP 2D | 98,4 % | 96,1 % |
| t-SNE 2D | 97,5 % | 96,1 % |
| AnchorMap 2D | 98,6 % | 96,1 % |
| UMAP 64D | 79,7 % | 53,7 % |

Sur des chiffres manuscrits, qui servent de témoin, la perte en 2D n'est que de 19 à 26 %. Les neurones, eux, sont presque orthogonaux entre eux : il n'y a guère de voisinage à exploiter.

## Regrouper les neurones voisins

Accord en gardant 90 % des produits :

| Méthode | Accord |
|---|---|
| SVD pondérée (rappel) | 57,5 % |
| Groupes **au hasard** | 43,9 % |
| Groupes AnchorMap | 41,4 % |
| Groupes UMAP 32D | 38,3 % |
| k-means direct | 12,0 % |

À 90 % des produits, le calcul est même plus lent (×0,88). Il faut descendre à 50 % pour gagner du temps (×1,49), et l'accord tombe alors sous 9 % pour tous les regroupements.

## Fichiers

- `code/commun.py` (identique à celui de [`svd-dct`](../svd-dct/)) et `code/cartes.py` : outils partagés.
- `code/reconstruction.py PARTIE` (0 à 3) : premier tableau.
- `code/regroupement.py preparer`, puis `code/regroupement.py METHODE BRUT FRACTION...` : second tableau.
- `code/dimintr.py` : dimension intrinsèque ; `code/latence_groupes.py` : temps CPU.
- `resultats/reconstruction.csv`, `regroupement.csv`, `dimension_intrinseque.csv`, `latence_groupes.csv`.

Dépendances : `umap-learn`, `openTSNE`, [`anchormap`](https://github.com/jacobgil/anchormap).
