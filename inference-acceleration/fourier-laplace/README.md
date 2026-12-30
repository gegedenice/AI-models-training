# Fourier et Laplace

**Question.** Une transformée peut-elle modéliser quelque chose dans un transformer (les états au fil des tokens, l'attention) et réduire la latence ?

**Verdict : pas de nouveau levier à contexte court.** Un gain n'apparaît que pour de très longs contextes, un terrain déjà couvert par des travaux publiés.

Tests 1 et 2 : modèle jouet de 8 couches (1,7 M de paramètres, octets de code Python). Test 3 : dimensions de SmolLM2-135M, poids aléatoires, CPU 4 fils.

## 1. Spectre des états au fil des tokens

Les mises à jour des couches ressemblent à un bruit presque blanc, donc difficile à prévoir. Couches 3 à 6 sautées, r = 4, accord sur les tokens non rafraîchis :

| Méthode | Accord |
|---|---|
| Saut simple | 43,2 % |
| Maintien de la dernière valeur | 31,0 % |
| Extrapolation linéaire | 27,5 % |
| Passe-bas idéal (triche : il voit le futur) | 54,1 % |

## 2. Têtes d'attention remplacées par des sommes d'exponentielles

Pour 8 têtes sur 32 : 95,4 % d'accord avec le noyau de Laplace, 94,9 % avec une simple moyenne constante, 99,5 % avec une fenêtre des 16 derniers tokens. C'est le contenu qui compte, pas seulement la distance.

## 3. Latence si toutes les têtes avaient un coût constant

| Contexte | Accélération maximale |
|---|---|
| 512 | ×1,13 |
| 2 048 | ×1,46 |
| 8 192 | ×2,32 |
| 32 768 | ×7,82 |

Il s'agit d'un plafond de vitesse : la qualité n'y est pas mesurée.

## Fichiers

- `code/mini.py` : architecture du jouet ; `code/tests_fl.py` : chargement et mesures ; puis `code/test1_fourier.py` et `code/test2_laplace.py`, à exécuter à la suite dans **le même interpréteur**.
- `code/latence.py` : test 3, autonome.
- `resultats/fourier_*.csv` (test 1), `laplace_*.csv` (test 2), `latence_laplace.csv` (test 3).

Le script d'entraînement du jouet n'a pas été conservé : les tests 1 et 2 ne peuvent donc pas être relancés tels quels (`mini.pt` et `data.pt` manquent).
