# Contourner des couches autrement : pistes

24 déc. 2026 · Géraldine Geoffroy

**Verdict sur Monad : les stations sont plus rapides, mais pas assez fidèles.** À 24 couches calculées sur 64, elles génèrent un token en 16 ms, contre 24 ms pour l’élagage réparé et 58 ms pour le modèle complet. Avec la meilleure lecture finale, elles restent 0,6 point sous l’élagage réparé, alors que le seuil fixé d’avance était de 2 points au-dessus. SmolLM2-135M, un modèle de 30 couches, donne le même verdict : le nombre de couches de Monad n’explique pas ce résultat à lui seul. La piste s’arrête donc sous cette forme.

## Piste testée : traiter les couches comme des stations météo

Un service météo ne mesure pas l’atmosphère partout. Il part d’une prévision grossière, la compare à quelques stations, puis corrige toute la carte à partir des écarts. Cette technique s’appelle l’assimilation de données, et elle se transpose au réseau.

1. **Prévoir.** Les premières couches tournent normalement. Une matrice estime ensuite, d’un seul coup, l’état à l’entrée de chaque couche du milieu.
2. **Observer.** Quelques couches du milieu, les « stations », sont réellement calculées sur ces états estimés, toutes en même temps. Leur attention lit le contexte.
3. **Corriger.** Une matrice de gain traduit leurs sorties en état final, y compris la contribution des couches jamais calculées.

```latex
\hat h_{\text{final}} = A\,h_k + \sum_{j \in \text{stations}} K_j\,\Delta_j(P_j h_k)
```

Ici, h\_k est l’état après les k premières couches, Δ\_j ce que la couche j ajoute, et A, P\_j et K\_j des matrices obtenues par moindres carrés, sans réentraîner le modèle.

**Pourquoi cela vise le point faible de PySR et du MLP.** Tous deux ne voyaient que l’état du token courant. Or les couches supprimées lisent aussi les autres tokens, ce qu’aucune équation sur un seul token ne peut refaire. Les stations gardent cet accès.

**Pourquoi quelques couches pourraient suffire.** L’[étude sur Pythia](https://arxiv.org/html/2602.05970v1) conclut que les couches du milieu se comportent plutôt comme beaucoup d’estimations bruitées et similaires que comme une trajectoire lisse. C’est le cas où un échantillon bien choisi renseigne sur le reste.

**Ce qui serait nouveau.** [Ghosted Layers](https://arxiv.org/html/2605.15491) répare chaque coupe par une matrice, sans exploiter les couches gardées pour deviner les autres. [SNLP](https://huggingface.co/papers/2605.17842) calcule les couches en parallèle, mais toutes. Mes recherches n’ont pas trouvé la combinaison des deux : peu de couches, sur des états prévus, avec un gain qui reconstruit les absentes. Cela ne prouve pas qu’elle n’existe pas.

## Premier essai sur un mini-transformer

À 8 couches calculées sur 24, les stations retrouvent le même premier choix que le modèle complet dans 81,7 % des cas, contre 79,7 % pour la meilleure méthode existante testée. L’écart est de 2 points (intervalle à 95 % : 1,7 à 2,3).

Tous les cas ci-dessous calculent les 4 premières couches, et 4 autres sauf mention contraire. La « lecture » est la fonction finale entraînée à imiter les probabilités du modèle complet.

| Méthode | Étapes successives | Accord, lecture linéaire | Accord, lecture MLP |
| --- | --- | --- | --- |
| 4 premières couches seules | 4 | 66,5 % | 73,9 % |
| 8 premières couches | 8 | 69,6 % | 77,1 % |
| Élagage réparé (couches réparties, une matrice par coupe) | 8 | 73,0 % | 79,7 % |
| **Stations en parallèle** | **5** | **76,1 %** | **81,7 %** |
| Stations privées des autres tokens | 5 | 72,1 % | 76,3 % |

- **Le contexte compte.** Sans l’attention des stations, l’accord perd 3,9 points en lecture linéaire et 5,4 en lecture MLP.
- **La prévision et le gain comptent.** En lecture linéaire, donner aux stations l’état brut fait perdre 1,1 point. Additionner leurs sorties sans gain appris en fait perdre 4.
- **L’exécution en parallèle coûte peu.** Les mêmes stations calculées l’une après l’autre atteignent 76,8 % en lecture linéaire.

**Limites.** Un seul modèle a été testé : 2,7 millions de paramètres, entraîné 13 minutes à prédire des octets de code Python. Sa tâche est bien plus facile que celle de Monad. L’accord est mesuré sur des fichiers séparés, token par token, sans génération libre. Aucune latence n’a été mesurée : les « étapes successives » sont un compte de couches, pas un temps. À 82 %, l’accord reste insuffisant pour remplacer le modèle sans vérification.

## Les autres pistes

Deux pistes restent ouvertes, et quatre analogies séduisantes sont déjà prises ou contredites par des mesures publiées.

| Piste | Emprunt | Ce qui existe déjà | Ce qui serait nouveau | Avis |
| --- | --- | --- | --- | --- |
| Deux horloges | Dynamique moléculaire : les forces lentes sont recalculées moins souvent que les rapides | [LoRA-Drop](https://arxiv.org/html/2601.02569v1) réutilise la sortie du token précédent et ne rafraîchit tout que périodiquement | Un raccourci qui relit le dernier état exact du milieu du réseau, sans réentraîner le modèle. Le rattrapage en un seul lot existe déjà (LayerSkip, AdaDecode) | Testée : bat la sortie anticipée, mais le texte généré dérive et la version exacte n’accélère pas |
| Loi de fermeture | Turbulence : une petite équation résume l’effet des tourbillons trop fins pour être calculés | [SymTorch](https://arxiv.org/html/2602.21307v1) remplace des MLP par des équations PySR : débit +8,3 %, perplexité de 10,62 à 13,76 | Demander à PySR un seul nombre par token (faut-il calculer plus de couches ?) au lieu de 256 sorties | Ouverte |
| Prolonger la trajectoire | Mécanique : sauter en ligne droite d’une couche à une couche plus lointaine | [Une étude sur Pythia](https://arxiv.org/html/2602.05970v1) trouve des mises à jour voisines peu corrélées | Rien de solide | Écartée |
| Influx nerveux | Myéline : le signal saute d’un relais à l’autre | [Ghosted Layers](https://arxiv.org/html/2605.15491) répare chaque saut par une matrice | Seulement le nom | Écartée |
| Tout calculer en parallèle | Calcul scientifique : résoudre toutes les étapes à la fois | [SNLP](https://huggingface.co/papers/2605.17842) le fait sur la profondeur, avec jusqu’à ×2,3 sur un modèle de 0,5 milliard de paramètres | Rien, si toutes les couches sont calculées | Écartée seule |
| Mémoire immunitaire | Retrouver une réponse déjà produite pour un cas proche | [LLMCache](https://arxiv.org/html/2512.16843v1) réutilise des activations de couches | Stocker des corrections plutôt que des activations | Peu prioritaire |

## Le test sur Monad

Les stations gagnent un tiers du temps sur l’élagage réparé au même nombre de couches, mais elles perdent en fidélité dès que la lecture finale est un MLP.

Toutes les méthodes calculent les 16 premières couches de Monad. L’accord est la part des tokens où le premier choix est celui du modèle complet. La latence est mesurée en génération réelle, un texte à la fois, sur un GPU T4.

| Méthode | Couches calculées | Étapes successives | Accord, lecture linéaire | Accord, lecture MLP | Accord sur Wikipédia, lecture MLP | Latence (ms par token) |
| --- | --- | --- | --- | --- | --- | --- |
| Modèle complet | 64 | 64 | 100 % | 100 % | 100 % | 58,1 |
| 16 premières couches | 16 | 16 | 29,5 % | 37,1 % | 18,8 % | non mesurée |
| 24 premières couches | 24 | 24 | 33,9 % | 40,6 % | 22,2 % | 22,5 |
| Élagage réparé | 24 | 24 | 33,9 % | 39,9 % | 23,0 % | 24,0 |
| **8 stations en parallèle** | 24 | 17 | **37,1 %** | **39,3 %** | **20,2 %** | **16,2** |
| 8 stations sans les autres tokens | 24 | 17 | 35,2 % | 37,5 % | 18,5 % | non mesurée |
| 8 stations l’une après l’autre | 24 | 24 | 39,8 % | 41,7 % | 21,9 % | non mesurée |
| 8 stations en deux passes | 32 | 18 | 39,1 % | 40,2 % | 19,5 % | non mesurée |
| 16 stations en parallèle | 32 | 17 | 38,1 % | 39,4 % | 19,9 % | 16,0 |
| Élagage réparé | 32 | 32 | 37,4 % | 42,6 % | 23,7 % | 32,4 |
| 32 premières couches | 32 | 32 | 42,9 % | 51,6 % | 37,8 % | 29,8 |

- **Le blocage vient des états prédits.** Doubler les stations n’apporte presque rien. Même les 48 couches restantes, toutes calculées en parallèle, ne ramènent l’erreur de validation que de 0,51 à 0,35. Dans Monad, chaque couche dépend trop du résultat exact de la précédente.
- **L’attention des stations sert.** Elle apporte 1,9 point, contre 4 à 5 points dans le mini-modèle.
- **Un petit avantage existe à durée égale.** Les 17 premières couches prendraient à peu près le même temps que les 8 stations. Leur accord estimé est de 37,6 %, contre 39,3 % pour les stations. Cette comparaison est interpolée, pas mesurée.
- **Garder plus de premières couches reste le meilleur choix à 32 couches**, avec 51,6 % d’accord.

**Critères d’arrêt, fixés avant le test.** Il fallait battre l’élagage réparé d’au moins 2 points et être plus rapide que lui à nombre de couches égal. La vitesse est acquise. L’écart de fidélité est de +3,2 points en lecture linéaire (intervalle à 95 % : 2,9 à 3,5), mais de −0,6 point en lecture MLP (−0,9 à −0,3). Sur Wikipédia, les stations sont derrière dans les deux cas.

**Limites.** Un seul tirage aléatoire, 800 documents SYNTH pour ajuster les matrices et 200 autres pour mesurer. La lecture MLP a toujours choisi la régularisation la plus forte des deux essayées : un réglage plus poussé pourrait encore réduire l’écart avec l’élagage réparé. Aucune des versions raccourcies ne remplace Monad : la meilleure ne retrouve son premier choix qu’une fois sur deux.

## Le même test sur un modèle moins profond

Avec 30 couches au lieu de 64, les stations restent plus rapides que l’élagage réparé et restent moins fidèles que lui en lecture MLP. L’écart est même un peu plus grand : −1,5 point sur SmolLM2-135M, contre −0,6 sur Monad.

Toutes les méthodes calculent les 8 premières couches de SmolLM2. L’accord est mesuré sur 200 textes Cosmopedia, du type vu à l’entraînement, et la latence sur un GPU A10G, un texte à la fois.

| Méthode | Couches calculées | Étapes successives | Accord, lecture linéaire | Accord, lecture MLP | Accord sur Wikipédia, lecture MLP | Latence (ms par token) |
| --- | --- | --- | --- | --- | --- | --- |
| Modèle complet | 30 | 30 | 100 % | 100 % | 100 % | 28,2 |
| 8 premières couches | 8 | 8 | 30,7 % | 35,3 % | 22,2 % | 7,8 |
| 9 premières couches | 9 | 9 | 31,6 % | 35,7 % | 22,4 % | 8,5 |
| 12 premières couches | 12 | 12 | 35,3 % | 39,8 % | 24,9 % | 11,3 |
| Élagage réparé | 12 | 12 | 37,4 % | 40,5 % | 23,7 % | 12,3 |
| **4 stations en parallèle** | 12 | 9 | **38,0 %** | **39,0 %** | **22,6 %** | **9,0** |
| 4 stations sans les autres tokens | 12 | 9 | 34,6 % | 35,4 % | 21,6 % | non mesurée |
| 4 stations l’une après l’autre | 12 | 12 | 40,3 % | 41,2 % | 23,4 % | non mesurée |
| 4 stations en deux passes | 16 | 10 | 40,8 % | 41,1 % | 23,9 % | non mesurée |
| 8 stations en parallèle | 16 | 9 | 39,2 % | 39,7 % | 21,5 % | 8,9 |
| 8 stations l’une après l’autre | 16 | 16 | 45,2 % | 45,0 % | 26,2 % | non mesurée |
| Élagage réparé | 16 | 16 | 43,8 % | 45,6 % | 27,9 % | 16,7 |
| 16 premières couches | 16 | 16 | 39,6 % | 45,1 % | 27,3 % | 15,1 |

- **Le critère échoue encore.** À 12 couches, l’écart avec l’élagage réparé est de +0,7 point en lecture linéaire (intervalle à 95 % : 0,5 à 0,9) et de −1,5 point en lecture MLP (−1,7 à −1,2). Il fallait +2.
- **Le parallélisme est la cause la plus visible.** Les mêmes 8 couches passent de 39,7 % à 45,0 % quand elles sont calculées l’une après l’autre. Une station en parallèle ne voit pas ce que les autres ont apporté.
- **L’avantage à durée égale se confirme.** Les stations atteignent 39,0 %, contre 36,4 % environ pour un nombre de premières couches prenant le même temps. Cette seconde valeur est interpolée. Sur Wikipédia, l’avantage disparaît presque.

### Ce que change la profondeur

Un réseau moins profond a bien des états du milieu plus faciles à prévoir, mais cet avantage s’efface aux trois quarts du parcours. Le tableau donne la part de variance de l’état qu’une matrice prédit à partir du premier quart des couches.

| Modèle | Couches | Dimension | À mi-parcours | Aux trois quarts | Vers la fin (90 %) |
| --- | --- | --- | --- | --- | --- |
| Monad | 64 | 256 | 55 % | 55 % | 55 % |
| Baguettotron | 80 | 576 | 61 % | 55 % | 51 % |
| SmolLM2-135M | 30 | 576 | 74 % | 56 % | 42 % |

Baguettotron a des couches de la même forme que celles de SmolLM2. Il a en revanche été entraîné sur d’autres textes, donc la comparaison n’isole pas parfaitement la profondeur.

**Limites.** Un seul tirage aléatoire et trois modèles. La lecture finale a été entraînée par lots de 1 024 tokens, contre 2 048 pour Monad, et le GPU diffère. Les écarts se comparent donc au sein d’un modèle, et les millisecondes ne se comparent pas de l’un à l’autre.

## Deux horloges : premier test sur le mini-transformer

Les 4 premières et les 4 dernières couches tournent à chaque token. Les 16 couches du milieu ne tournent qu’un token sur r, et un raccourci les remplace entre-temps. Le tableau donne la part des tokens sautés où le premier choix est celui du modèle complet.

| Raccourci | r = 2 | r = 4 | r = 8 |
| --- | --- | --- | --- |
| Sortie anticipée, même nombre de couches | 77,7 % | 77,8 % | 77,9 % |
| Saut simple | 77,9 % | 78,2 % | 78,3 % |
| Témoin, sans l’état du milieu | 78,7 % | 79,1 % | 78,8 % |
| **Avec le dernier état exact du milieu** | **82,6 %** | **82,0 %** | **80,7 %** |

L’état du milieu apporte donc 2,8 à 4,8 points de plus que la sortie anticipée à coût égal. Le gain diminue quand le dernier état exact s’éloigne.

En revanche, réparer la mémoire d’attention des dernières couches n’aide pas à lui seul : le saut simple sans réparation obtient 79,1 à 79,3 %.

Limites : un seul entraînement, un très petit modèle, des textes relus et non générés librement, et aucune mesure de vitesse réelle. À r = 4, le calcul théorique est de 12 couches par token sur 24 sans vérification, et de 15,5 avec vérification.

## Deux horloges sur SmolLM2 et Monad

Le 25 décembre, un calcul Hugging Face (A10G, 1 h 52, environ 1,90 $ d’après la durée) a refait le test sur deux vrais modèles. Le quart des couches du début et le huitième de la fin tournent à chaque token, le milieu un token sur r. Un seul entraînement par raccourci.

**Fidélité sur des textes relus** (part des tokens sautés où le premier choix est celui du modèle complet, textes du même corpus que l’entraînement) :

| Modèle et raccourci | r = 2 | r = 4 | r = 8 |
| --- | --- | --- | --- |
| SmolLM2, sortie anticipée | 39,8 % | 39,8 % | 39,7 % |
| SmolLM2, saut simple | 51,1 % | 48,3 % | 46,3 % |
| **SmolLM2, avec l’état du milieu** | **53,5 %** | **49,3 %** | **45,6 %** |
| Monad, sortie anticipée | 39,0 % | 39,2 % | 39,3 % |
| Monad, saut simple | 45,3 % | 43,9 % | 42,9 % |
| **Monad, avec l’état du milieu** | **48,2 %** | **45,4 %** | **42,8 %** |

Le critère fixé d’avance (2 points de plus que la sortie anticipée à coût égal) est rempli sur les deux modèles. Mais l’essentiel du gain vient du simple fait de garder les dernières couches. L’état du milieu n’ajoute que 1 à 3 points à r = 2 et r = 4, et rien à r = 8. Sur Wikipédia, Monad perd presque tout l’avantage.

**Génération libre** (16 débuts de texte, 160 tokens chacun). La perplexité est celle du texte produit, relu par le modèle complet. Elle vaut 2,15 pour SmolLM2 complet et 1,68 pour Monad complet.

| Mode, à r = 4 | SmolLM2 ms/token | SmolLM2 perplexité | Monad ms/token | Monad perplexité |
| --- | --- | --- | --- | --- |
| Modèle complet | 26,2 | 2,15 | 52,4 | 1,68 |
| Sortie anticipée, sans vérification | 15,6 | 11,5 | 29,8 | 13,3 |
| Avec l’état du milieu, sans vérification | 15,5 | 6,25 | 30,0 | 9,67 |
| Avec l’état du milieu, vérifié (exact) | 31,5 | 2,15 | 68,7 | 1,68 |

Sans vérification, les deux horloges vont 1,7 fois plus vite. Elles produisent un texte nettement meilleur que la sortie anticipée à vitesse égale, mais encore loin de celui du modèle complet. Avec vérification, le texte est identique au modèle complet, mais ce mode n’est jamais plus rapide, quelle que soit la valeur de r. Le brouillon n’est accepté que pour 0,4 à 1,1 token par cycle, ce qui est trop peu.

Verdict : l’idée tient face à la sortie anticipée, mais elle ne suffit pas sans réentraîner le modèle. La version exacte demanderait un brouillon bien meilleur, ce que LayerSkip obtient justement en réentraînant le modèle. Les tableaux complets sont dans le dossier [deux-horloges](../deux-horloges/).

## Sources

- [SNLP, calcul des couches en parallèle](https://huggingface.co/papers/2605.17842)
- [Ghosted Layers, réparation des couches supprimées](https://arxiv.org/html/2605.15491)
- [LoRA-Drop, réutilisation d’un token à l’autre](https://arxiv.org/html/2601.02569v1)
- [LayerSkip, brouillon par les premières couches puis vérification en lot](https://arxiv.org/abs/2404.16710)
- [AdaDecode, couches sautées rattrapées en parallèle](https://arxiv.org/abs/2506.03700)
- [SymTorch, équations PySR dans un modèle de langage](https://arxiv.org/html/2602.21307v1)
- [Étude des couches du milieu sur Pythia](https://arxiv.org/html/2602.05970v1)
- [LLMCache, réutilisation d’activations](https://arxiv.org/html/2512.16843v1)
- [Expérience PySR sur Monad du 23 décembre](../monad-pysr/rapport.md)

Article voisin : [le calcul de couches en parallèle appliqué à l’inférence chiffrée](https://arxiv.org/html/2607.04819). Toutes les couches y sont calculées, donc il ne recouvre pas les stations.
