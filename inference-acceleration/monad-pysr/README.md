# Monad : remplacer des couches par des équations PySR

**Question.** Peut-on remplacer les dernières couches de [PleIAs/Monad](https://huggingface.co/PleIAs/Monad) (64 couches, dimension 256) par des équations trouvées par régression symbolique ?

**Verdict : non.** Une projection linéaire entraînée sur les probabilités de sortie est plus fidèle et presque gratuite.

![Accord selon le nombre de couches conservées, et latence à 32 couches](resultats/monad_pysr.png)

## Résultats à 32 couches conservées sur 64

| Méthode | Accord | ms par token (GPU T4) |
|---|---|---|
| Modèle complet | 100 % | 68,8 |
| Sortie anticipée | 10,8 % | 35,1 |
| PySR seul | 20,2 % | 70,0 |
| Linéaire (moindres carrés) | 28,5 % | — |
| Linéaire + PySR | 29,5 % | 63,9 |
| Linéaire (KL) | 43,0 % | 35,4 |
| MLP (KL) | 50,9 % | 35,2 |

Les équations sont exécutées sans compilation. Compilées, elles ne pourraient pas dépasser la vitesse de la sortie anticipée, que le linéaire atteint déjà presque.

## Fichiers

- [`rapport.md`](rapport.md) : protocole complet, instabilités, limites.
- `code/experience_monad.py` : ajustement, évaluation et latence. Les commandes utilisées (`MODE`, `KS`, `SEC`) sont en tête du script.
- `resultats/resultats_test.csv` : KL et accord avec intervalles à 95 %, par couche `k` et méthode.
- `resultats/latence_t4.csv` : latence par lot de 1 et de 16.
- `resultats/monad_pysr.png` : la figure ci-dessus.
