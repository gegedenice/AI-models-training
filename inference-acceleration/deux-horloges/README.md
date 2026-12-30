# Deux horloges : rafraîchir le milieu du réseau moins souvent

**Idée**, empruntée à la dynamique moléculaire. Les premières et les dernières couches tournent à chaque token. Celles du milieu ne tournent qu'**un token sur r**, en un lot qui rattrape aussi les tokens sautés. Entre deux rattrapages, un petit raccourci entraîné les remplace. Sa version « lente » relit le dernier état exact du milieu.

**Critère fixé avant le test :** au moins 2 points de plus que la sortie anticipée à coût égal, et un mode sans vérification nettement plus rapide que le mode vérifié.

**Verdict : le critère est rempli, mais c'est insuffisant sans réentraîner le modèle.**

## Fidélité (accord sur les tokens sautés, textes relus)

| Modèle | Raccourci | r = 2 | r = 4 | r = 8 |
|---|---|---|---|---|
| SmolLM2-135M | sortie anticipée | 39,8 % | 39,8 % | 39,7 % |
| | saut simple | 51,1 % | 48,3 % | 46,3 % |
| | **avec l'état du milieu** | **53,5 %** | **49,3 %** | **45,6 %** |
| Monad | sortie anticipée | 39,0 % | 39,2 % | 39,3 % |
| | saut simple | 45,3 % | 43,9 % | 42,9 % |
| | **avec l'état du milieu** | **48,2 %** | **45,4 %** | **42,8 %** |

L'essentiel du gain vient du fait de garder les dernières couches, pas de l'état du milieu.

## Génération libre à r = 4 (GPU A10G)

| Mode | SmolLM2 ms/token | perplexité | Monad ms/token | perplexité |
|---|---|---|---|---|
| Modèle complet | 26,2 | 2,15 | 52,4 | 1,68 |
| Sortie anticipée, sans vérification | 15,6 | 11,5 | 29,8 | 13,3 |
| État du milieu, sans vérification | 15,5 | 6,25 | 30,0 | 9,67 |
| État du milieu, vérifié (texte identique) | 31,5 | 2,15 | 68,7 | 1,68 |

La perplexité est celle du texte produit, jugée par le modèle complet. Le mode vérifié n'est jamais plus rapide que le modèle complet, quel que soit r : trop peu de tokens du brouillon sont acceptés.

## Fichiers

- Compte rendu détaillé : fin du [rapport des stations](../bypass-stations/rapport.md).
- `code/horloges_mini.py` : modèle jouet. Il réutilise le modèle entraîné par [`bypass-stations/code/1_entrainement.py`](../bypass-stations/code/1_entrainement.py), à lancer avant avec le même `CS_WORKDIR`.
- `code/horloges_smollm_monad.py` : SmolLM2-135M puis Monad.
- `resultats/horloges_mini_modele.csv`, `fidelite_smollm2_monad.csv`, `generation_smollm2_monad.csv`. Raccourcis : `sortie`/`exit` = sortie anticipée, `saut` = saut simple, `temoin` = sans l'état du milieu, `lent` = avec.
