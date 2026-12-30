# OR-Tools : ordonnancer les couches en parallèle

**Idée.** Chaque couche devient une tâche. On mesure ce que coûte le fait qu'une couche ne voie pas le résultat d'une autre, puis un solveur décide, sous un budget de latence, si elle tourne seule, en même temps que d'autres, ou pas du tout.

**Critère fixé avant le test sur SmolLM2 :** au moins 2 points de plus que les groupes réguliers **et** que les premières couches seules, à vitesse au moins égale.

**Verdict : critère à moitié rempli, la piste s'arrête sous cette forme.** Le plan bat les groupes réguliers, mais perd face aux premières couches.

## Résultats (accord après lecture MLP)

| Méthode | Jouet, budget 12 / 24 | SmolLM2, budget 15 / 30 | ms/token | SmolLM2, budget 10 / 30 | ms/token |
|---|---|---|---|---|---|
| Premières couches seulement | 82,4 % | **42,9 %** | 14,9 | **35,3 %** | 10,0 |
| Suppression gloutonne | 81,2 % | 29,8 % | 14,8 | 24,9 % | 9,9 |
| Groupes parallèles réguliers | 89,6 % | 30,6 % | 14,0 | 18,1 % | 9,1 |
| **Plan optimisé** | **90,7 %** | 38,0 % | 13,9 | 25,4 % | 9,0 |

SmolLM2 complet : 29,1 ms par token sur GPU A10G.

- **OR-Tools n'est pas indispensable** : si l'ordre des couches est conservé, une courte programmation dynamique trouve le même plan que CP-SAT.
- **Le parallélisme est presque gratuit sur ce GPU** : pour un texte à la fois, 12 couches en parallèle coûtent 1,03 fois une seule couche.
- **Piste non testée** : entraîner ou affiner un modèle directement avec un tel plan parallèle.

## Fichiers

- [`rapport.md`](rapport.md) : travaux existants, détails, limites.
- `code/ordonnancement_mini.py` : modèle jouet, avec CP-SAT (`ortools`).
- `code/ordo_smollm.py` : SmolLM2-135M.
- `resultats/ordonnancement_mini_modele.csv` : jouet, avec le plan de chaque méthode.
- `resultats/smollm2_resultats.csv` : fidélité, latence et génération.
- `resultats/smollm2_cout_parallele.csv` : coût relatif d'un étage de plusieurs couches parallèles.
