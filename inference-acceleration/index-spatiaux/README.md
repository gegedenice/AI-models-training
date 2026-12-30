# Index spatiaux et géostatistique

**Idée.** L'état du modèle est un point, chaque token une parcelle, et les couches restantes une erreur de position. On en tire trois tests :

1. **Quand s'arrêter ?** Sortir plus tôt quand l'ellipse d'erreur reste dans la parcelle.
2. **Où arrive-t-on ?** Lire l'état par régression locale ou krigeage.
3. **Filtre puis raffinement**, comme une jointure spatiale : écarter la plupart des tokens par une borne, puis calculer exactement les autres.

Source d'inspiration : [SuperDB Spatial Extension](https://gillesclement1.github.io/superdb-spatial-extension/).

**Verdict : échec des trois tests selon les critères fixés d'avance.**

## 1 et 2. Modèle jouet (16 couches)

Tokens acceptés à 98 % d'accord (critère : +5 points) et accord de la lecture finale (critère : +2 points sur le MLP) :

| Après … couches | Meilleur critère usuel | Usuel + spatial | Meilleure lecture locale | MLP plus large et mieux entraîné |
|---|---|---|---|---|
| 6 | 8,9 % | 9,3 % | 56,7 % | 59,7 % |
| 10 | 24,4 % | 25,8 % | 71,3 % | 72,9 % |
| 14 | 55,0 % | 57,7 % | 83,5 % | 84,0 % |

## 3. Filtre exact sur la couche de sortie

Sur le jouet (vocabulaire de 4 096), le filtre ne laisse que 4,2 % du vocabulaire à vérifier avec 16 axes et 1 024 origines locales. Sur les vrais modèles, la borne garantie n'écarte presque rien :

| Modèle | Vocabulaire à vérifier | Couche de sortie, 1 cœur : complète → avec index |
|---|---|---|
| SmolLM2-135M | 94 à 100 % | 7,4 → 20,7 ms (textes identiques, 12/12) |
| Qwen3-0.6B | 92 à 99,7 % | non mesurée avec cette borne |
| Gemma 3 270M | 90 à 98 % | non mesurée avec cette borne |

Une borne statistique, non garantie, est elle aussi plus lente, et seuls 6 textes sur 12 restent identiques sur SmolLM2.

## Fichiers

- `code/spatial_mini.py` : entraîne le jouet et lance les tests. Il attend `spatial_analyse.py` dans `$CS_WORKDIR/code/`.
- `code/spatial_analyse.py` : critères de sortie, lectures locales, index exact.
- `code/index_sortie_cpu.py` : filtre garanti sur vrais modèles, sur processeur ; `code/index_sortie_suite.py` : Gemma 3 et borne statistique. Ici `DRY` prend le chemin d'un modèle local, avec `DONNEES` pour ses tokens.
- `resultats/arret_mini_modele.csv`, `lecture_mini_modele.csv`, `index_exact_mini_modele.csv` : modèle jouet.
- `resultats/filtre_vrais_modeles.csv`, `vitesse_vrais_modeles.csv` : vrais modèles.
