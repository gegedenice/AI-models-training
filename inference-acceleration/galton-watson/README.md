# Galton-Watson et mécanismes probabilistes

Trois questions, testées sur un modèle jouet de 16 couches (3,7 M de paramètres, code Python). Coûts exprimés **en couches**, sans mesure de latence.

**Verdict : le jeton de renvoi est le seul mécanisme prometteur, mais sa version exacte n'atteint pas le critère.** La piste s'est arrêtée là, sans test sur un vrai modèle.

## A. L'erreur d'une couche sautée se propage-t-elle comme une population ?

Le régime est proche du **critique** : l'énergie de l'erreur est multipliée par environ 1,0 à chaque couche suivante. Elle ne guérit pas et n'explose pas. Les erreurs de plusieurs couches sautées s'additionnent à peu près (rapport mesuré / somme de 1,04 à 1,08 en moyenne).

## B. Roulette russe sur les couches

Tirer au sort les couches calculées, avec des poids 1/p, est **moins bon** que sans ces poids pour un seul tirage (écart de probabilité TV de 0,284 contre 0,260 à 12 couches). Moyenner 16 tirages aide, mais coûte 16 fois plus.

## C. Jeton de renvoi

Une tête placée après la couche K apprend à rester **sous** les probabilités du modèle complet. La masse manquante devient un « jeton de renvoi » : s'il est tiré, on calcule les couches restantes.

| | K = 6 | K = 10 |
|---|---|---|
| Tokens sautés, jeton de renvoi | **21,1 %** | **34,5 %** |
| Tokens sautés, seuil d'erreur à erreur égale | 10,5 % | 17,0 % |
| Erreur moyenne (TV) | 1,0 % | 1,4 % |
| Couches par token, version exacte | 13,37 | 14,26 |
| Couches par token, décodage spéculatif | 13,65 | 15,21 |

- Critère 1 (à 1 % d'erreur, au moins 5 points de tokens sautés en plus) : **atteint**.
- Critère 2 (version exacte, au moins 10 % de couches en moins que le spéculatif) : **non atteint** (−2 % et −6 %).

**Limites.** Une erreur de 1 % par token s'accumule sur un texte, et elle dépasse 13 à 16 % sur 1 % des positions. Aucune génération libre.

## Fichiers

- `code/1_tout_le_calcul.py` : point d'entrée. Il entraîne le jouet, puis exécute les deux autres scripts, à garder dans le même dossier.
- `code/2_propagation_et_roulette.py` (parties A et B), `code/3_sortie_au_sort.py` (partie C).
- `resultats/propagation.csv`, `additivite.csv`, `contamination.csv`, `choix_couches.csv` : partie A.
- `resultats/roulette_couches.csv` : partie B.
- `resultats/sortie_au_sort.csv`, `controles.csv` : partie C. Le tableau ci-dessus vient de `controles.csv`.

Les scripts écrivent ces fichiers avec le préfixe `gw_`.
