# Monad : remplacer des couches par des équations PySR

23 déc. 2026 · Géraldine Geoffroy

**Les équations PySR n’accélèrent pas Monad.** En remplaçant les 32 dernières couches, elles font perdre l’essentiel de la qualité et, telles qu’exécutées ici, tout le gain de temps. Une simple projection linéaire, mieux entraînée, est à la fois plus fidèle et presque gratuite.

![À gauche, accord avec Monad complet selon le nombre de couches conservées ; à droite, latence par token à 32 couches conservées](resultats/monad_pysr.png)

## Résultats

Le tableau donne la part des tokens de test pour lesquels le modèle tronqué choisit le même token n° 1 que Monad complet.

| Couches conservées | Sortie anticipée | PySR seul | Linéaire à 16 variables | Linéaire (moindres carrés) | Linéaire + PySR | Linéaire (KL) | MLP (KL) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 1,2 % | 10,5 % | 13,2 % | 18,9 % | 19,3 % | 29,5 % | 36,7 % |
| 32 | 10,8 % | 20,2 % | 22,4 % | 28,5 % | 29,5 % | 43,0 % | 50,9 % |
| 48 | 30,7 % | 37,4 % | 37,9 % | 42,4 % | 43,2 % | 54,4 % | 59,5 % |
| 60 | 63,4 % | 67,8 % | 68,7 % | 70,9 % | 71,4 % | 78,8 % | 82,7 % |
| 63 | 77,1 % | 80,0 % | 79,4 % | 80,5 % | 80,9 % | 86,8 % | 90,0 % |

- **PySR seul** fait mieux que la sortie anticipée, mais moins bien que la projection linéaire complète à toutes les profondeurs. Avec les mêmes 16 variables par dimension, une régression linéaire fait aussi bien ou mieux jusqu’à la couche 60 ; PySR ne passe devant qu’à la couche 63, de 0,6 point.
- **PySR ajouté au linéaire** gagne entre 0,4 et 1,0 point.
- **« KL »** désigne un entraînement direct sur les probabilités de sortie. C’est ce changement d’objectif, et non la forme symbolique, qui apporte le plus.
- **Le MLP** montre qu’il reste du signal non linéaire que PySR ne capte pas.
- **Même le MLP plafonne** : à 32 couches, il ne retrouve le bon token qu’une fois sur deux.

## Latence

Les couches sont réellement retirées et le cache KV réduit d’autant. Mesures sur GPU Tesla T4 en float16, avec 32 couches conservées, 128 tokens générés, sans regroupement de requêtes.

| Configuration | ms par token | Accélération |
| --- | --- | --- |
| Monad complet (64 couches) | 68,8 | ×1 |
| Sortie anticipée | 35,1 | ×1,96 |
| Linéaire (KL) | 35,4 | ×1,94 |
| MLP (KL) | 35,2 | ×1,95 |
| Linéaire + PySR | 63,9 | ×1,08 |
| PySR seul | 70,0 | ×0,98 |

Les 256 équations coûtent ici environ 30 ms par token, car PyTorch les exécute opération par opération. Une version compilée serait plus rapide, mais ne pourrait pas dépasser le ×1,96 de la sortie anticipée, que le linéaire atteint déjà presque.

L’accélération suit le nombre de couches retirées : ×1,30 à 48 couches, ×1,06 à 60, ×1,01 à 63.

## Équations instables

À la couche 32, la version « Linéaire + PySR » a une divergence KL moyenne de 21,5 (intervalle à 95 % : 3,1 à 58,7), contre 3,1 pour le linéaire seul. Quelques tokens de test sortent du domaine d’ajustement et font exploser certaines équations. Dans un second ajustement, borner les sorties aux valeurs vues à l’ajustement a ramené la KL à 3,1, sans dépasser nettement le linéaire.

## Protocole

- **Données :** 800 documents SYNTH en anglais pour l’ajustement (406 821 tokens), 100 pour la validation, 200 pour le test (101 352 tokens). Aucun article source n’est partagé entre les trois. SYNTH est aussi le corpus d’entraînement de Monad.
- **Hors domaine :** sur 100 extraits de WikiText-2, « Linéaire (KL) » et le MLP restent devant PySR aux cinq profondeurs. À la couche 63, PySR seul (72,2 %) y dépasse le linéaire en moindres carrés (67,5 %).
- **PySR :** une équation par dimension de sortie, 16 variables présélectionnées, 5 000 tokens, 30 secondes de recherche, complexité maximale 20, opérateurs du notebook. L’équation est choisie sur la validation.
- **Contrôle :** sur une formule synthétique bruitée, ce réglage retrouve la bonne équation.
- **Incertitude :** les intervalles à 95 %, par rééchantillonnage des documents, font au plus ±0,6 point sur le test.

## Limites

- Une recherche PySR plus longue ferait un peu mieux. À la couche 32, passer de 10 à 30 secondes fait gagner 0,9 point à PySR seul.
- PySR minimise une erreur quadratique, pas la KL. La comparaison à objectif égal est donc celle avec le linéaire en moindres carrés.
- La latence vient d’un T4 avec 3 cœurs CPU, pas de l’A2 du notebook. Les rapports entre méthodes sont plus transposables que les millisecondes.
- La latence de PySR n’a été mesurée qu’à 32 couches, avec des équations issues d’une recherche de 10 secondes.
