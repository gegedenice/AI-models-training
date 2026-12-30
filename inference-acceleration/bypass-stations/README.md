# Stations : contourner des couches par assimilation de données

**Idée.** Comme un service météo : les premières couches tournent normalement, une matrice **prévoit** l'état à l'entrée de quelques couches du milieu (les « stations »), qui sont **calculées en parallèle**, puis une matrice de gain **corrige** l'état final, y compris pour les couches jamais calculées.

**Critère fixé avant le test :** au moins 2 points d'accord de plus que l'élagage réparé (couches retirées, une matrice par coupe), et plus rapide.

**Verdict : vitesse oui, fidélité non.** La piste s'arrête sous cette forme.

## Résultats

Accord avec lecture finale par MLP, un texte à la fois.

| Modèle | Méthode | Couches calculées | Accord | ms par token |
|---|---|---|---|---|
| Monad (T4) | complet | 64 | 100 % | 58,1 |
| | 24 premières couches | 24 | 40,6 % | 22,5 |
| | élagage réparé | 24 | 39,9 % | 24,0 |
| | **8 stations** | 24 | **39,3 %** | **16,2** |
| SmolLM2-135M (A10G) | complet | 30 | 100 % | 28,2 |
| | 12 premières couches | 12 | 39,8 % | 11,3 |
| | élagage réparé | 12 | 40,5 % | 12,3 |
| | **4 stations** | 12 | **39,0 %** | **9,0** |

- Sur le modèle jouet, les stations gagnaient 2 points (81,7 % contre 79,7 %). Cela ne s'est pas confirmé.
- **Le parallélisme est la perte la plus visible** : sur SmolLM2, 8 stations calculées l'une après l'autre atteignent 45,0 %, contre 39,7 % en parallèle.
- La profondeur de Monad n'explique pas l'échec à elle seule, puisque SmolLM2 donne le même verdict.

## Fichiers

- [`rapport.md`](rapport.md) : compte rendu complet, autres analogies étudiées, sources. Il couvre aussi la piste [`deux-horloges`](../deux-horloges/).
- `code/1_entrainement.py`, `2_comparaison.py`, `3_controles.py` : modèle jouet, à lancer dans cet ordre.
- `code/stations_monad.py`, `code/stations_smollm.py` : tests sur les vrais modèles.
- `resultats/controles_8_couches.csv` : modèle jouet, 8 couches sur 24 (sorti par `3_controles.py` sous le nom `controles_m4.csv`). La méthode « stations » y est nommée `assim_parallele`.
- `resultats/monad_*.csv`, `resultats/smollm2_*.csv` : qualité et latence.
- `resultats/previsibilite_par_couche.csv` : part de variance prévisible de l'état, par couche, pour Monad, Baguettotron et SmolLM2.

Le tableau complet du premier passage sur le modèle jouet (`assimilation_mini.csv`) n'a pas été conservé ; ses chiffres principaux sont dans le rapport.
