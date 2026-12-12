# System 1 · apprendre une représentation avant de décider

[Notebook JEPA Bitcoin sur quatre heures](jepa-bitcoin-4h.ipynb) · [États cachés](../concepts/latent-space.md) · [Expérience supervisée OHLCV](../decoder-from-scratch/gpt2-bitcoin-ohlcv-4h.ipynb)

Deux bougies peuvent clôturer au même prix après des volumes et des oscillations très différents. Peut-on apprendre à anticiper ces différences avant de préciser ce que l’on voudra en faire ? Ce premier notebook étudie la prédiction de représentations. Le [troisième notebook](jepa-bitcoin-decision-4h.ipynb) ajoute une règle de décision par analogie.

## Reproduire l’expérience

Dans Jupyter ou Colab, exécutez les cellules dans l’ordre avec PyTorch 2.4 ou ultérieur, pandas, matplotlib et requests. Le notebook cherche le CSV OHLCV dans le dossier des décodeurs. En son absence, il télécharge 24 pages de données publiques Bitstamp sans clé. Le CPU est le choix par défaut.

Le jeu de données comporte 23 923 clôtures BTC/USD du 1er janvier 2016 au 1er décembre 2026 à 00 h UTC. Sept entraînements indépendamment réinitialisés précèdent les sept tests annuels de 2020 à 2026. Pour chaque année, les 180 jours précédant le test sont réservés au choix des sondes. Les années partagent une partie de leur historique.

Chaque exécution conserve les poids auto-supervisés dans `btc-usd-4h-jepa-ANNÉE-42.pt` et les scores par observation dans `btc-usd-4h-jepa-42.csv`. Les fichiers restent locaux. Pour explorer un checkpoint déjà calculé, rejouez les étapes 1 à 5 puis l’étape 10.

## Suivre une prévision

1. **Observer.** À 20 h, huit bougies terminées forment un tenseur de taille (1, 8, 3). Chaque ligne donne les classes du rendement, de l’étendue haut-bas rapportée à l’ouverture et du volume relatif. Ce dernier dépend aussi des sept jours précédents.
2. **Résumer.** Les trois embeddings et la position alimentent deux blocs Transformer. L’encodeur renvoie le vecteur de 32 coordonnées à la dernière position.
3. **Anticiper.** Un petit MLP transforme ce contexte en un vecteur de 32 coordonnées destiné à représenter la bougie de minuit.
4. **Comparer.** Une fois la bougie disponible, l’encodeur cible la traite isolément. L’erreur quadratique mesure la distance entre sa représentation et celle anticipée à 20 h.
5. **Apprendre.** Pendant le préentraînement, le gradient ajuste l’encodeur du contexte et le prédicteur. L’encodeur cible suit lentement les poids du premier par moyenne mobile exponentielle. Pendant le test, les trois réseaux restent figés.

Cette adaptation pédagogique du principe JEPA (*Joint Embedding Predictive Architecture*) utilise une cible future unique. Le modèle apprend à partir des observations. Les étiquettes de direction et d’amplitude ne servent qu’ensuite pour évaluer ce que les vecteurs permettent de lire.

## Vérifier que les représentations restent informatives

Si tous les vecteurs étaient identiques, les prédire serait trivial. On encourage donc la dispersion des coordonnées de l’encodeur sur chaque lot. Deux contrôles complètent cette précaution.

- La moyenne historique des vecteurs cibles est une prévision constante. Le JEPA réduit l’erreur quadratique de **11,2 % à 24,0 %** selon l’année, et dépasse aussi la copie de la dernière bougie sur les sept périodes.
- Le rang effectif indique sur combien de directions la variation des vecteurs se répartit. Il est proche de 6 pour les cibles et de 2 pour les prédictions, malgré leurs 32 coordonnées. Les prédictions se concentrent donc sur peu de directions. L’expérience ne permet pas de leur attribuer un sens économique précis.

## Que peut lire une couche linéaire ?

On bloque les poids du réseau et on entraîne des classifieurs simples appelés sondes. Les références utilisent les fréquences d’apprentissage, les huit triplets de catégories directement ou les vecteurs du même encodeur avant tout apprentissage. Les pertes logarithmiques plus faibles indiquent de meilleures probabilités sur les classes observées.

| Entrée de la sonde ou référence | Perte amplitude | Amplitude correcte | Perte direction | Direction correcte |
| --- | ---: | ---: | ---: | ---: |
| Fréquences historiques | 1,2919 | 38,62 % | 0,6928 | 51,54 % |
| Indicateurs directs | 1,2188 | 42,98 % | 0,6964 | 53,09 % |
| Encodeur aléatoire figé | 1,2239 | 42,90 % | 0,6895 | 53,77 % |
| Contexte JEPA | 1,2147 | 43,42 % | 0,6909 | 53,92 % |
| Prédiction JEPA | 1,2119 | 43,37 % | 0,6909 | 53,43 % |

Les 15 157 prévisions servent à mesurer l’amplitude absolue du rendement entre clôtures. Les 13 213 mouvements d’au moins 0,10 % servent à mesurer la direction. On ne sait pas à l’avance lesquels auront cette amplitude.

Pour l’amplitude, la sonde du vecteur prédit améliore la perte face à l’encodeur aléatoire sur sept périodes, et face aux indicateurs directs sur cinq. Pour la direction, le contexte obtient le meilleur taux de réponses exactes mais l’encodeur aléatoire reste meilleur en perte logarithmique. Le préentraînement n’apporte donc pas de gain clair sur le sens des mouvements.

Ces résultats proviennent d’une seule graine. Les périodes ont déjà servi à explorer plusieurs architectures. La suite logique consiste à tester quelles informations persistent quand on retire le volume, puis à étudier une tâche de décision avec des actions et des objectifs explicites sur de nouvelles données.

## Explorer les états du modèle

[Ouvrir le tableau de bord JEPA](jepa-bitcoin-exploration.ipynb)

Dans Jupyter, installez aussi `scikit-learn`, `ipywidgets` et `umap-learn` puis exécutez les cellules. Le notebook recharge le checkpoint 2026 ou le crée si nécessaire. Pour un parcours rapide, choisissez `use_umap = False`. La PCA et toutes les mesures restent disponibles. Pour explorer une autre année entre 2020 et 2026, modifiez `year` et relancez le notebook.

### Une première manipulation

À l’étape 11, sélectionnez **Prédiction**, puis **PCA**. Déplacez le curseur UTC de quatre heures en quatre heures. L’étoile indique la clôture choisie, le trait noir suit les observations précédentes et les cercles rouges désignent les analogues historiques. Changez la couleur pour passer de la volatilité au volume, à la tendance ou au groupe. Passez ensuite à **Contexte** pour voir ce que la transformation du prédicteur conserve.

Les analogues sont choisis parmi les états de la tranche d’apprentissage, dans les 32 coordonnées originales. Ils sont espacés de 50 bougies au minimum. La colonne « Suite 4 h » décrit ce qui leur est arrivé ensuite. Elle ne sert jamais à les sélectionner. Le résultat de la date examinée reste caché. Si les widgets ne sont pas disponibles, exécutez par exemple `explore(space='Contexte', color='Groupe', step=0)`.

### Résultats avec le checkpoint 2026

| Mesure sur les 20 829 états historiques | Contexte | Prédiction |
| --- | ---: | ---: |
| Variance conservée par les deux premiers axes PCA | 54,2 % | 90,8 % |
| Rang effectif | 8,07 | 2,28 |
| Silhouette des cinq groupes | 0,189 | 0,323 |

Dans la prédiction, les deux premiers axes résument une grande partie de la dispersion. La première composante présente une corrélation de rang de 0,842 avec la volatilité passée, contre −0,001 avec la tendance sur 32 heures. À l’étape 12, la coordonnée z5, sélectionnée sur la référence pour son association avec la volatilité, conserve une corrélation de −0,763 sur la période 2026. Pour le volume relatif, z28 atteint 0,817 sur cette même période.

Ces associations concernent des informations observées avant la prédiction. Elles ne démontrent aucune capacité à anticiper le sens du prochain mouvement. Le nombre de groupes est un choix pédagogique. Leur numérotation suit la volatilité médiane de la référence et les frontières restent floues. La carte UMAP complète la PCA en privilégiant les voisinages locaux.

## Décider par analogie avec une mémoire d’épisodes

[Ouvrir le notebook de décision](jepa-bitcoin-decision-4h.ipynb)

Le JEPA apprend une représentation. La mémoire lui associe des conséquences historiques. La politique convertit ces observations en une action simulée. Pour comprendre la différence entre ces trois rôles, partez de la cellule `explain` de l’étape 10 après avoir exécuté les définitions.

### Que savait le modèle à cet instant ?

Prenons une décision à 04 h UTC. L’encodeur lit les huit bougies qui viennent de se terminer. Son prédicteur anticipe la représentation de la bougie qui se terminera à 08 h. On laisse passer ces quatre heures avant l’exécution simulée. Le résultat est le rendement entre 08 h et 12 h. La bougie de 08 h ne fait donc pas partie des informations utilisées à 04 h.

Pour chaque année, le réseau réencode le passé avec les mêmes poids que le contexte examiné. On recherche 25 voisins par distance euclidienne sur les 32 coordonnées. Une séparation minimale de 52 bougies limite le recouvrement dû aux huit entrées, aux 42 bougies de référence du volume et aux deux pas entre observation et résultat. Les conséquences sont consultées après sélection. Un troisième modèle choisit simplement 25 épisodes espacés de 52 pas en remontant le temps, sans utiliser les vecteurs.

### Pourquoi la position actuelle change-t-elle la décision ?

Supposons que les 25 épisodes similaires aient rapporté en moyenne 0,06 % et qu’une conversion coûte 0,10 %. Pour un capital de 100 USD, voici les montants attendus à la prochaine échéance.

| Départ | Choisir USD | Choisir BTC | Décision |
| --- | ---: | ---: | --- |
| USD | 100,00 | 99,96 | Garder les dollars |
| BTC | 99,90 | 100,06 | Conserver le bitcoin |

Le mouvement attendu est le même. Les frais changent le choix car ils s’appliquent seulement lors d’une conversion. La politique compare les deux valeurs à un pas. Elle ne modélise ni les futures sorties ni le risque de pertes extrêmes.

### Résultats de la simulation CPU

Le portefeuille démarre avec 100 USD et reste continu entre les sept périodes. Les 15 157 résultats vont du 1er janvier 2020 au 1er décembre 2026 à 00 h UTC. Les comptes incluent la liquidation finale. Les colonnes brute et nette utilisent les mêmes positions.

| Règle | Temps en BTC | Conversions | Capital brut USD | Capital net USD | Recul maximal net |
| --- | ---: | ---: | ---: | ---: | ---: |
| Voisins du contexte | 58,47 % | 4 846 | 411,33 | 3,23 | −96,98 % |
| Voisins de la prédiction | 59,09 % | 4 510 | 779,54 | 8,55 | −97,19 % |
| Mémoire chronologique | 54,33 % | 4 696 | 477,88 | 4,35 | −98,15 % |
| Acheter et conserver | 100 % | 2 | 833,10 | 831,43 | −77,07 % |
| Conserver les dollars | 0 % | 0 | 100,00 | 100,00 | 0 % |

Avec 4 510 conversions, le facteur cumulé des frais vaut environ `0,999 ** 4510 = 0,01097`. Le capital final net représente donc environ 1,1 % du capital brut. Même avant frais, aucune règle à mémoire ne dépasse ici l’achat suivi de conservation. Cette dernière stratégie subit elle aussi un recul considérable.

L’étape 12 garde les décisions fixes pour isoler l’effet comptable des frais. Modifier `fee` en amont et rejouer les étapes 9 à 12 constitue une autre expérience puisque la politique changera aussi ses décisions. Le journal local `btc-usd-4h-decisions-42.csv` conserve les horodatages, les estimations, les positions et les capitaux.

Ces dates ont servi aux expériences précédentes. Les coûts sont hypothétiques et l’exécution à la clôture est idéalisée. Les observations voisines peuvent rester corrélées. Les résultats décrivent une simulation rétrospective avec une seule graine.

## Décision V2 · s’abstenir ou changer de position ?

[Ouvrir le notebook V2](jepa-bitcoin-decision-v2-4h.ipynb)

La V1 a montré que les frais pouvaient absorber presque tout le capital. Pour savoir si une décision mérite une conversion, la V2 examine le rendement des 25 analogues à 4, 12 et 24 heures après l’exécution simulée. La position reste réévaluée toutes les quatre heures. On ne cumule donc jamais trois fois le même rendement dans le portefeuille.

### Deux façons de choisir

**Règle explicite.** Une perte de 1 % compte comme −1,1 % dans le score. On moyenne les trois horizons pour chacun des 25 voisins. La dispersion de ces 25 valeurs sert à calculer une marge égale à leur écart-type divisé par cinq. Cette approximation ne constitue pas un intervalle de confiance garanti. On déduit du score de l’action qui change la position 10 points de base de frais et 5 de pénalité supplémentaire. Seuls les 10 points de frais sortent du portefeuille.

**Réseau de valeurs.** Pour chaque horizon, on résume les analogues par la moyenne, l’écart-type, la fréquence des hausses et la moyenne des pertes comptées positivement avec zéro pour les gains. Ces 12 nombres et la position actuelle alimentent un MLP de 13 entrées, 16 neurones cachés et deux sorties. Les deux valeurs apprises représentent les utilités des choix USD et BTC. Le réseau apprend sur des résultats observés, sans recopier la règle explicite.

Dans les deux cas, on garde la position si l’écart entre les valeurs reste dans la marge. Par exemple, avec une marge de 30 points de base, un avantage BTC de 20 points ne déclenche aucun achat. Si le portefeuille est déjà en BTC, il y reste. L’abstention ne protège donc pas d’une baisse du bitcoin.

### Vérifier le calendrier

Les encodeurs annuels sont ceux du JEPA. Les 180 jours précédant chaque année de test fournissent 1 080 intervalles. On retire les six derniers pour laisser passer le délai d’exécution et observer le rendement à 24 heures avant la première décision. Le MLP apprend donc sur 1 074 situations par année, présentées avec chacune des deux positions initiales. L’apprentissage est supervisé et les fenêtres se chevauchent.

### Résultats sur CPU avec la graine 42

| Politique | Conversions | Capital brut USD | Capital net USD | Recul maximal net |
| --- | ---: | ---: | ---: | ---: |
| V1 sur les prédictions JEPA | 4 510 | 779,54 | 8,55 | −97,19 % |
| V2 explicite sans marge | 4 828 | 810,51 | 6,47 | −97,00 % |
| V2 explicite | 1 134 | 284,06 | 91,34 | −82,77 % |
| V2 avec MLP | 700 | 370,23 | 183,78 | −80,37 % |
| Acheter et conserver | 2 | 833,10 | 831,43 | −77,07 % |
| Conserver les dollars | 0 | 100,00 | 100,00 | 0 % |

La comparaison entre les deux règles explicites isole l’effet de la marge. Elle fait baisser le capital brut mais réduit assez le nombre de conversions pour améliorer le capital net. La règle explicite s’abstient dans 58,73 % des cas et le MLP dans 55,08 %. Le MLP peut décider activement de garder la position, ce qui explique pourquoi il convertit moins souvent malgré un taux d’abstention inférieur.

Avec des frais doublés à décisions identiques, le capital final du MLP tombe à 91,17 USD. La performance dépend fortement des coûts et la baisse maximale dépasse 80 %. Ces chiffres portent sur les mêmes périodes déjà explorées. Ils ne valident pas une stratégie en conditions réelles.

Pour examiner les désaccords, modifiez le numéro de pas dans `explain` à l’étape 12. Le journal local `btc-usd-4h-decisions-v2-42.csv` conserve les 15 157 observations, positions, scores, abstentions et capitaux.

## JEPA et Markov · séparer l’amplitude de la direction

[Ouvrir le notebook hybride](jepa-markov-bitcoin-4h.ipynb)

Le JEPA résume les huit dernières bougies. Sa sonde d’amplitude produit quatre probabilités. La chaîne de Markov estime comment répartir chaque masse non stable entre hausse et baisse. Le résultat est une distribution sur les sept classes du [notebook de rendements](../decoder-from-scratch/gpt2-bitcoin-returns-4h.ipynb).

### Deux manières de partager la masse

Imaginons que la sonde attribue 15 % à un mouvement fort. Dans des situations similaires, Markov estime que 55 % des mouvements non stables sont des hausses et que cette proportion atteint 60 % parmi les mouvements forts.

- La fusion simple attribue 15 % × 55 % = 8,25 % à la forte hausse.
- La fusion conditionnelle lui attribue 15 % × 60 % = 9 %.

Les autres amplitudes sont calculées en parallèle. Aucune variante ne connaît l’amplitude future. L’ordre 1 utilise le dernier token. Les ordres 2 et 3 utilisent les deux et trois derniers tokens. Aux ordres supérieurs, un contexte peu fréquent emprunte de l’information à son suffixe, avec un poids de 20 observations fictives.

### Prévoir le mouvement de 08 h à 12 h

Dans le premier parcours, la dernière observation est celle de 08 h. Dans le second, elle est celle de 04 h, pour laisser quatre heures avant l’exécution simulée à 08 h. Les sondes et les transitions sont réajustées pour cette cible décalée. La sélection des sondes diffère également car les 180 jours précédant le test sont réservés au réseau de décision dans le second parcours.

| Modèle | Perte à 08 h | Classe exacte à 08 h | Perte à 04 h | Classe exacte à 04 h |
| --- | ---: | ---: | ---: | ---: |
| JEPA | 1,81418 | 23,72 % | 1,83046 | 21,80 % |
| Markov 1 | 1,86641 | 22,43 % | 1,88294 | 19,82 % |
| Simple 1 | 1,81257 | 24,50 % | 1,83064 | 21,73 % |
| Conditionnel 1 | 1,81116 | 24,46 % | 1,83072 | 22,11 % |
| Conditionnel 2 | 1,81444 | 24,05 % | 1,83641 | 21,77 % |
| Conditionnel 3 | 1,82960 | 23,80 % | 1,85098 | 21,78 % |

Résultats CPU sur 15 157 échéances de 2020 au 1er décembre 2026, graine 42. Sur les 13 213 mouvements hors stabilité, le taux de direction correcte du Markov simple d’ordre 1 passe de 54,64 % à 51,40 % avec le décalage. Le classement dépend donc de l’information disponible au moment de la décision.

### Ajouter les probabilités à la politique V2

Le réseau de valeurs garde les 12 statistiques de la mémoire, la position actuelle et la marge d’abstention. Une projection supplémentaire de sept probabilités, initialisée à zéro, rejoint la couche cachée. Donner sept zéros reproduit exactement les 15 157 positions de la V2. Les autres variantes utilisent exclusivement les probabilités différées. Les résultats incluent la liquidation finale et des frais de 0,10 % par conversion.

| Information ajoutée | Conversions | Capital brut USD | Capital net USD | Recul maximal |
| --- | ---: | ---: | ---: | ---: |
| Aucune (V2) | 700 | 370,23 | 183,78 | −80,37 % |
| JEPA | 1 284 | 437,54 | 121,09 | −70,28 % |
| Simple 1 | 1 360 | 372,69 | 95,59 | −78,87 % |
| Conditionnel 1 | 1 388 | 704,14 | 175,61 | −68,90 % |
| Conditionnel 2 | 1 556 | 1 682,80 | 354,76 | −66,24 % |
| Conditionnel 3 | 1 980 | 938,51 | 129,45 | −71,84 % |
| Achat et conservation | 2 | 833,10 | 831,43 | −77,07 % |

L’ordre 2 conditionnel obtient le meilleur capital net des politiques apprises sur cet historique, malgré une moins bonne perte log que l’ordre 1. Il a perdu 39,04 % en 2022 et 20,12 % en 2025. En doublant les frais sans modifier les décisions, 100 USD deviennent 74,67 USD. Plusieurs variantes ont été comparées sur les mêmes périodes avec une seule graine. Il faut donc considérer ce classement comme exploratoire.

Les fichiers locaux `btc-usd-4h-hybrides-42.csv` et `btc-usd-4h-politiques-42.csv` permettent de vérifier séparément les scores et les portefeuilles.
