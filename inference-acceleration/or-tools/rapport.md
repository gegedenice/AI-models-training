# OR-Tools pour accélérer un LLM

27 déc. 2026 · Géraldine Geoffroy

Ordonnancer les couches en parallèle double la vitesse de SmolLM2-135M, mais la fidélité chute trop : 38 % de prédictions identiques au modèle complet. Garder seulement les 15 premières couches, à vitesse proche, donne 43 %. La piste ne tient donc pas sans réentraînement, malgré un bon résultat sur un petit modèle. OR-Tools n’est pas indispensable : un court programme trouve le même plan que son solveur.

## Ce qui existe déjà

Un solveur ne remplace pas les calculs du modèle. Il choisit, avant l’inférence, quoi calculer, où et dans quel ordre.

| Problème classique | Usage pour les LLM | Travaux lus | Reste-t-il de la place ? |
| --- | --- | --- | --- |
| Sac à dos, optimisation binaire | Choisir les couches à supprimer | [Suppression de blocs](https://arxiv.org/html/2602.00161v1), [SNIPER](https://arxiv.org/pdf/2608.12953), [optimum exact avec réparation](https://arxiv.org/pdf/2610.30552) | Peu |
| Sac à dos | Choisir un brouillon rapide, vérifié ensuite par le modèle complet | [KnapSpec](https://arxiv.org/html/2602.20217v1), 1,1 à 1,47 fois plus rapide | Peu |
| Programmation en nombres entiers | Composer une architecture sous contrainte de latence | [Puzzle](https://arxiv.org/abs/2411.19146), débit × 2,17, avec réentraînement | Peu |
| Programmation en nombres entiers | Répartir la précision (2 ou 4 bits) par couche | [IMPQ](https://arxiv.org/html/2509.15455v1), solveur SCIP | Peu |
| Programmation linéaire | Répartir poids et mémoire entre GPU, CPU et disque | [FlexGen](https://arxiv.org/pdf/2303.06865) | Peu |
| Ordonnancement | Exécuter des couches en parallèle | [Leveraging the True Depth of LLMs](https://arxiv.org/html/2502.02790v3) : paires consécutives, zone choisie par balayage, débit × 1,19 sur Llama 2 7B | Oui : le plan n’y est pas optimisé couche par couche |

Les tournées de véhicules et les flots n’ont pas donné de piste convaincante. Cette recherche n’est pas exhaustive : un travail identique au test ci-dessous a pu m’échapper.

## L’idée testée

Chaque couche devient une tâche. Le solveur décide si elle tourne seule, en même temps que d’autres, ou pas du tout.

1. On mesure la perte de fidélité quand une couche ne voit pas le résultat d’une autre, pour les 276 paires. On mesure aussi le coût d’inverser deux couches et celui de les supprimer.
2. CP-SAT, le solveur d’OR-Tools, cherche le plan le moins coûteux sous un budget de latence.
3. On compare ce plan aux méthodes simples, sur des textes de test séparés.

Le budget compte 1 par couche seule et 1,2 par groupe parallèle. Ce 1,2 vient des latences mesurées sur SmolLM2 lors du test des stations.

## Résultats sur le petit modèle

Modèle de 24 couches entraîné pour l’occasion sur du code Python (57,4 % d’exactitude sur l’octet suivant). Le tableau donne la part des prédictions identiques à celles du modèle complet, après une petite correction entraînée (MLP).

| Méthode | Budget 12 sur 24 | Budget 8 sur 24 |
| --- | --- | --- |
| Premières couches seulement | 82,4 % | 78,2 % |
| Meilleur bloc contigu supprimé | 76,5 % | 76,7 % |
| Suppression gloutonne | 81,2 % | 77,0 % |
| Groupes parallèles de tailles égales | 89,6 % | 83,3 % |
| Recherche au hasard guidée, 900 essais | 89,7 % | 84,9 % |
| **Plan du solveur** | **90,7 %** | **85,3 %** |

- **Le solveur garde les 24 couches et les regroupe.** Au budget 8, son plan est : 0 / 1–5 / 6–8 / 9 / 10–14 / 15–19 / 20–23.
- **L’essentiel du gain vient du parallélisme.** Face à des groupes réguliers, le plan optimisé n’ajoute que 1,1 point au budget 12 et 2,0 au budget 8.
- **L’ordre des couches compte.** Une couche peut souvent ignorer sa voisine, mais la faire passer avant coûte cher. Autorisé à changer l’ordre, CP-SAT n’a rien trouvé de mieux en 90 secondes, sans prouver que c’est impossible.
- **OR-Tools n’est donc pas nécessaire ici.** Une fois l’ordre conservé, la programmation dynamique donne exactement le même plan. Un solveur redeviendrait utile avec des contraintes plus riches : mémoire, plusieurs GPU, attention et MLP séparés.

## Résultats sur SmolLM2-135M

Test du 27 décembre 2026 sur GPU A10G, modèle de 30 couches. Le plan est calculé à partir de latences et de pertes mesurées sur ce modèle. La fidélité est la part de prédictions identiques au modèle complet, après la même petite correction (MLP).

| Méthode | Fidélité, budget 15 | ms par token | Fidélité, budget 10 | ms par token |
| --- | --- | --- | --- | --- |
| Modèle complet | 100 % | 29,1 | 100 % | 29,1 |
| **Plan optimisé** | **38,0 %** | **13,9** | **25,4 %** | **9,0** |
| Groupes parallèles réguliers | 30,6 % | 14,0 | 18,1 % | 9,1 |
| Suppression gloutonne | 29,8 % | 14,8 | 24,9 % | 9,9 |
| Meilleur bloc contigu supprimé | 24,3 % | 14,8 | 17,8 % | 9,9 |
| Premières couches seulement | 42,9 % | 14,9 | 35,3 % | 10,0 |

- **Le critère fixé avant le test n’est rempli qu’à moitié.** Le plan bat les groupes réguliers de 7 points, mais perd 5 et 10 points face aux premières couches seules.
- **Sur Wikipédia, l’écart se resserre :** 28,0 % pour le plan contre 26,5 % pour les premières couches au budget 15, puis 18,6 % contre 23,0 % au budget 10.
- **Le texte généré se dégrade dans tous les cas.** La perplexité, jugée par le modèle complet, passe de 2,0 à 8,4 avec le plan au budget 15.
- **Le parallélisme est presque gratuit sur ce GPU.** Pour un texte à la fois, 12 couches en parallèle coûtent 1,03 fois une seule couche. Pour 16 textes, c’est vrai jusqu’à 4 couches, puis 12 couches coûtent 2,1 fois plus.
- **Quelques couches sont critiques.** Les deux premières, les deux dernières et les couches 9 à 11 supportent mal d’être regroupées ou supprimées.

## Limites

- Un seul vrai modèle testé, le plus petit de sa famille, et une seule graine.
- Les 30 couches sont toutes calculées : ni mémoire ni énergie économisées.
- Le parallélisme n’aide que si le GPU a de la capacité libre. Un modèle plus gros l’occuperait davantage.
- Le solveur ne connaît que la perte de chaque groupe pris seul. Au budget 15, il prévoyait une perte de 1,46 et la mesure donne 2,33.

## Ce qui reste ouvert

Le GPU offre du parallélisme presque gratuit, mais un modèle entraîné couche après couche en profite mal. La suite logique serait d’entraîner ou d’affiner un modèle directement avec ce plan parallèle. Je n’ai pas encore cherché ce qui existe sur ce point.
