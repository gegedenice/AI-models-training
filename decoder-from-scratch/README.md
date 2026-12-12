# Décodeurs · observer GPT-2 de l’intérieur

[Notebook de référence](gpt2-pytorch-en.ipynb) · [Guide de l’architecture](gpt2-pytorch-en.md) · [Espace latent](../concepts/latent-space.md) · [Installation](../README.md)

## Premier essai sur CPU

Gardez `profile = 'cpu'` et exécutez toutes les cellules. Le notebook entraîne un modèle de 1 634 208 paramètres sur cinq histoires, puis mesure la perte sur deux autres. Une graine fixe facilite la comparaison sur une même machine. Le modèle apprend à partir de poids aléatoires. Le dictionnaire de GPT-2 est déjà construit.

| Réglage | CPU par défaut | GPU CUDA |
| --- | ---: | ---: |
| Corpus | Histoires intégrées | TinyStories en flux |
| Blocs / têtes | 2 / 2 | 6 / 6 |
| Largeur / dimension par tête | 32 / 16 | 384 / 64 |
| Fenêtre | 16 | 128 |
| Séquences par micro-lot | 2 | 8 |
| Micro-lots par mise à jour | 2 | 8 |
| Mises à jour / préchauffage | 200 / 15 | 1 500 / 100 |
| Positions présentées au total | 12 800 | 12 288 000 |

**12 800 positions ne correspondent pas à 12 800 tokens différents.** Le profil CPU tire de nombreux extraits parmi seulement 91 identifiants d’entraînement. Même si la perte baisse, le texte libre peut rester incohérent. Observez le tableau des candidats avant de juger les phrases générées.

Pour changer de corpus sur CPU, installez `datasets` et choisissez `use_tinystories = True` à l’étape 1. Le premier chargement parcourt 50 000 histoires d’entraînement et 500 de validation. Sur GPU, choisissez `profile = 'gpu'` avec PyTorch CUDA et gardez TinyStories car la validation miniature est plus courte que 128 tokens. Redémarrez le noyau avant de changer de profil.

## Où arrêter la lecture pour expérimenter ?

| Étapes | Manipulation | Résultat à chercher |
| --- | --- | --- |
| 1 à 3 | Comparer les lignes x et y | Le deuxième élément de x est le premier de y |
| 4 et 5 | Suivre les deux lignes de `Block.forward` | L’attention et le MLP enrichissent le vecteur en conservant sa largeur |
| 6 à 9 | Comparer le taux et les pertes | Le taux atteint son maximum après le préchauffage puis descend |
| 10 et 11 | Appeler `candidates(logits[0, -1], k=None)` | Le cumul atteint environ 100 % à la fin du vocabulaire |
| 12 et 13 | Modifier les textes et la tête observée | L’identité du token reste fixe tandis que son contexte évolue |
| 14 | Comparer les candidats après chaque bloc | Les logits de la dernière ligne retrouvent la sortie réelle |
| 15 et 16 | Varier la température et le filtrage | Certains candidats disparaissent et les autres se partagent la masse restante |

## Revenir à l’inférence

Le fichier `gpt2-en-cpu.pt` ou `gpt2-en-gpu.pt` est enregistré dans le répertoire de travail. Il contient les poids, la configuration, le nom du tokenizer, le numéro de mise à jour et la perte de validation. Conservez une copie avant un nouvel entraînement. Dans Colab, récupérez-le avant la suppression de la session.

Dans un noyau neuf, exécutez la cellule d’imports puis l’étape 4 et les étapes 10 à 16. Pour lire un checkpoint GPU sur CPU, gardez le profil CPU et modifiez seulement `checkpoint` vers le fichier GPU. Les anciens fichiers `best_model_params.pt` ne contiennent que les poids et nécessitent leur configuration d’origine.

## Lire la trace d’une décision

Prenez `trace[0]` puis `trace[1]`. Le token `chosen` du premier pas termine le contexte du second. Quand la fenêtre est pleine, le plus ancien token sort de la fenêtre. La séquence complète reste dans `result`.

- `hidden` est le dernier état normalisé. `logits` en est la projection sur le vocabulaire.
- `raw` est la distribution du modèle. `temperature` est la distribution après réglage de la température.
- `after_k` conserve au plus k candidats. `final` applique ensuite le seuil de masse top-p à cette distribution renormalisée.
- En mode glouton, le maximum est choisi directement. En mode aléatoire, `torch.multinomial` effectue le tirage.

Le notebook génère un nombre fixe de tokens, même si le séparateur de fin d’histoire apparaît. Sans trace, les distributions des étapes passées ne sont pas conservées.

## Prolonger l’entraînement

Le budget se calcule en multipliant mises à jour, accumulation, taille du micro-lot et fenêtre. Le profil GPU vise une première expérience abordable. Pour dépasser les 81 920 000 positions de l’ancien notebook avec les réglages GPU, choisissez par exemple 12 000 mises à jour, soit 98 304 000 positions. Ajustez le préchauffage avant de relancer. Surveillez la validation et la diversité des textes. Un budget supérieur ne garantit pas une meilleure généralisation.

## Expérience · un GPT qui lit les clôtures du bitcoin

[Ouvrir le notebook BTC/USD sur quatre heures](gpt2-bitcoin-4h.ipynb)

Dans `44586.89 44862.25 `, chaque chiffre, chaque point et chaque espace est un token. Le zéro est indispensable pour représenter un prix comme `42000.05`. Avec 12 symboles, la matrice des embeddings ne contient que 12 × 32 poids. On garde deux blocs, deux têtes et un contexte de 96 caractères.

1. Installez PyTorch, pandas, matplotlib et requests. Exécutez le notebook sur CPU. Le premier lancement lit 1 000 bougies du marché BTC/USD de Bitstamp, sans compte ni clé. Les fichiers CSV et les poids restent dans le répertoire de travail.
2. Observez les probabilités après le dernier espace. Un chiffre plausible suffit-il pour deviner les suivants ? Comparez la génération libre avec le décodage qui impose le format décimal.
3. Examinez la différence entre le prix prédit et le prix observé. L’erreur absolue moyenne (MAE) s’exprime en dollars par bitcoin. Si la dernière clôture vaut 60 000 USD et la suivante 60 100 USD, la persistance fait une erreur de 100 USD. Une prédiction à 60 300 USD fait une erreur de 200 USD, même si elle indique la bonne direction.

La période fixe se termine le 1er décembre 2026 à 00 h UTC. Avec `recent = True`, relancez les cellules pour changer de période. Les poids sont enregistrés par date de fin. Une nouvelle exécution à date identique les remplace. La clôture d’une bougie est connue à la fin de ses quatre heures. À chaque prévision, les huit clôtures précédentes sont disponibles. La neuvième sert uniquement à noter la réponse.

Les données proviennent d’une place de marché unique. Le cours peut différer d’un indice agrégé. Une perte par caractère faible peut masquer une très grande erreur monétaire, particulièrement lorsque le modèle place le point trop tôt.

## Bitcoin · apprendre le déplacement entre deux clôtures

[Ouvrir le notebook des variations sur quatre heures](gpt2-bitcoin-deltas-4h.ipynb)

On garde les dates, les deux blocs et le budget de 600 mises à jour de la première expérience. On réentraîne le réseau depuis zéro. Le CSV est commun et le nouveau checkpoint porte le suffixe `.delta.pt`. Le vocabulaire passe de 12 à 14 caractères avec les signes plus et moins.

| Clôture en USD | Variation en USD | Texte transmis au réseau |
| ---: | ---: | --- |
| 44 586,89 | inconnue | aucun |
| 44 862,25 | +275,36 | `+00275.36 ` |
| 44 850,00 | −12,25 | `-00012.25 ` |

Pour prédire une clôture, le réseau lit huit variations calculées sur neuf cours connus. On ajoute le déplacement proposé au dernier prix. La référence la plus simple est donc une variation de zéro. La seconde référence utilise la médiane des 799 variations d’entraînement.

Le format fixe évite de décaler le point. En contrepartie, le modèle doit souvent prédire des zéros initiaux. Pour comprendre ce qu’il apprend, comparez le graphique des prix à celui des variations, puis regardez combien de fois il propose le même déplacement.

**Résultat du premier essai CPU** (graine 42, période fixe terminée le 1er décembre 2026 à 00 h UTC). Sur les 100 clôtures de test, le décodage glouton a proposé exactement +0,11 USD à chaque pas. Il a donc trouvé les 47 hausses et manqué les 53 baisses. La MAE vaut 530,4016 USD contre 530,3950 USD pour la persistance et 530,6278 USD pour la médiane fixe. Le tableau final montre que les probabilités du signe varient légèrement sans changer le choix du signe. La forte baisse d’erreur par rapport à la génération du prix brut ne démontre donc aucune capacité à anticiper ces mouvements.

## Bitcoin · un token par mouvement

[Ouvrir le notebook de discrétisation](gpt2-bitcoin-classes-4h.ipynb)

Le GPT lit huit variations de quatre heures, soit 32 heures de contexte. Pour chaque position, il prédit un mouvement entier. Les seuils en dollars sont fixes. On choisit une classe à partir de la valeur absolue, puis le signe détermine le côté de la table.

| Amplitude en USD | Baisse | Hausse |
| --- | ---: | ---: |
| Moins de 50, zéro compris | 3 | 3 |
| De 50 inclus à 250 exclu | 2 | 4 |
| De 250 inclus à 750 exclu | 1 | 5 |
| À partir de 750 inclus | 0 | 6 |

Une hausse de 275,36 USD devient le token 5. Le réseau ne peut plus distinguer ce mouvement d’une hausse de 600 USD. Pour revenir aux dollars, on utilise la médiane observée dans chaque classe pendant l’entraînement, avec zéro pour la classe centrale.

### Quelle classe choisir après le softmax ?

Supposons que trois classes ordonnées « baisse, stable, hausse » reçoivent 35 %, 25 % et 40 %. Le **mode** choisit la hausse, qui arrive en tête. La **médiane** choisit la stabilité, car la probabilité cumulée passe de 35 % à 60 %. Les deux réponses proviennent du même réseau. La première vise la classe exacte, la seconde cherche à limiter l’erreur absolue sur les montants représentatifs.

Le notebook compare le GPT à un modèle qui répète les fréquences des 799 variations d’entraînement. Il évalue la distribution entière par la perte logarithmique, la classe la plus probable par le taux de réponses exactes et les cours reconstruits par leur erreur absolue moyenne (MAE). La matrice de confusion montre en ligne les classes observées et en colonne les classes choisies.

### Résultats CPU sur les 100 clôtures de test

La période fixe se termine le 1er décembre 2026 à 00 h UTC. Pour reproduire les essais, changez `seed` dans la première cellule et relancez le notebook. Chaque graine a son propre checkpoint. Le hasard agit sur les poids initiaux, le dropout et le choix des lots.

| Graine | Perte log | Classe exacte | MAE de la médiane en USD | Prévisions différentes de la persistance |
| --- | ---: | ---: | ---: | ---: |
| 42 | 1,994 | 21 % | 527,80 | 4 |
| 43 | 1,984 | 25 % | 525,66 | 44 |
| 44 | 1,981 | 20 % | 530,14 | 14 |
| 45 | 1,962 | 20 % | 531,49 | 11 |
| 46 | 1,999 | 17 % | 526,60 | 11 |
| Fréquences fixes | 2,007 | 15 % | 530,40 | 0 |

Avec la graine 42, la classe la plus probable donne une MAE de 564,61 USD. La médiane donne 527,80 USD, mais elle reprend le dernier cours 96 fois. Sur les quatre autres pas, elle réduit l’erreur trois fois et l’augmente une fois.

La moyenne des cinq MAE vaut 528,34 USD contre 530,40 USD pour la persistance. Ces cinq entraînements partagent les mêmes 100 observations. Ils renseignent sur la sensibilité à la graine. Pour établir une capacité de généralisation, il faudrait évaluer le protocole figé sur plusieurs périodes inédites.

## Bitcoin · presque onze ans de rendements et sept tests annuels

[Ouvrir le notebook des rendements BTC/USD à quatre heures](gpt2-bitcoin-returns-4h.ipynb)

La série Bitstamp va du 1er janvier 2016 au 1er décembre 2026 à 00 h UTC. Le notebook télécharge 24 pages publiques sans clé et vérifie que les **23 923 clôtures** se suivent exactement toutes les quatre heures. Chaque paire de clôtures successives donne un rendement, soit 23 922 tokens. Le fichier CSV reste disponible localement pour les exécutions suivantes.

### Pourquoi passer aux pourcentages ?

Une hausse de 500 dollars à partir de 10 000 dollars représente 5 %. À partir de 100 000 dollars, elle ne représente plus que 0,5 %. Le nouveau tokenizer attribue les classes d’après cette amplitude relative.

| Amplitude sur quatre heures | Baisse | Hausse |
| --- | ---: | ---: |
| Moins de 0,10 %, zéro compris | 3 | 3 |
| De 0,10 % inclus à 0,50 % exclu | 2 | 4 |
| De 0,50 % inclus à 1,50 % exclu | 1 | 5 |
| Au moins 1,50 % | 0 | 6 |

### Comment éviter de lire le futur ?

Prenons le premier test, en 2020. Le modèle apprend sur 7 685 rendements depuis 2016. Les 1 080 suivants (180 jours) servent à choisir les poids. On fige ces poids puis on prédit chaque clôture de 2020 à partir des huit mouvements déjà observés. On recommence pour 2021 avec un modèle neuf et un an d’historique supplémentaire. En 2026, 20 837 mouvements sont disponibles avant validation.

La dernière étape refait ces sept entraînements en ne gardant que les **799 mouvements les plus récents avant chaque validation**. Les deux variantes disposent des mêmes fenêtres de validation, du même budget de 600 mises à jour et de la même graine (42). Elles sont jugées sur les mêmes 15 157 dates. Le GPT ne voit toujours que 32 heures à chaque prédiction. C’est la quantité de données disponibles pour apprendre ses poids qui change.

### Que mesure le gain sur les probabilités ?

Sur CPU, le GPT entraîné depuis 2016 obtient une meilleure perte logarithmique que les fréquences fixes et la chaîne de Markov sur chacune des sept périodes. La chaîne de Markov regarde uniquement la classe du dernier mouvement. Dans ce tableau, une perte plus faible est préférable.

| Modèle | Perte sur l’amplitude | Perte sur le sens sachant l’amplitude | Perte totale | Classe exacte |
| --- | ---: | ---: | ---: | ---: |
| Fréquences | 1,292 | 0,604 | 1,896 | 20,05 % |
| Markov | 1,267 | 0,599 | 1,866 | 22,43 % |
| GPT depuis 2016 | 1,238 | 0,600 | 1,838 | 22,50 % |

Pour savoir si le prochain mouvement sera important, on additionne les probabilités de forte baisse et de forte hausse. Un modèle peut bien prévoir cette somme tout en hésitant entre les deux sens. La décomposition de la perte confirme que l’avantage du GPT sur Markov vient de l’amplitude.

Pour tester la direction, on compare les probabilités totales de hausse et de baisse avant de lire la cible. Sur les 13 213 mouvements hors classe stable, Markov trouve la direction dans 54,64 % des cas, le GPT dans 52,37 % et la référence toujours haussière dans 51,54 %. Ce diagnostic exclut après coup les cas stables. Il ne donne pas une règle pour les identifier à l’avance.

La prévision médiane du GPT recopie la dernière clôture dans 81,43 % des cas. Son erreur absolue moyenne est de 378,59 USD contre 377,98 USD pour la persistance. Le gain sur les probabilités ne se traduit donc pas ici par une meilleure estimation du prix.

### Quel bénéfice peut-on attribuer à la longueur de l’historique ?

| Historique d’apprentissage | Perte log | Classe exacte | MAE en points de base | MAE en USD |
| --- | ---: | ---: | ---: | ---: |
| 799 derniers mouvements | 1,8823 | 20,64 % | 80,26 | 380,73 |
| Depuis 2016 | 1,8381 | 22,50 % | 79,62 | 378,59 |

La perte log diminue sur les sept périodes avec davantage d’historique. L’écart le plus marqué apparaît en 2022 (2,000 contre 1,870). Il s’agit d’une comparaison avec une seule graine, sur des périodes qui partagent une partie de leur historique d’apprentissage. Elle ne démontre pas que l’effet persistera sur un autre marché ou dans le futur.

Les fichiers locaux `btc-usd-4h-scores-42.csv` et `btc-usd-4h-short-42.csv` permettent de retrouver les résultats par clôture. Les rendements et erreurs relatifs y sont exprimés en points de base (100 points de base valent 1 %).

## Bitcoin multivarié · partager un état caché entre deux tâches

[Ouvrir le notebook OHLCV](gpt2-bitcoin-ohlcv-4h.ipynb)

Une bougie peut s’ouvrir à 60 000 USD, monter à 61 000, descendre à 59 000 et clôturer à 60 000. Si le cours précédent valait aussi 60 000, le rendement est nul malgré une étendue de 3,33 % du prix d’ouverture. Le notebook demande si cet écart et le volume échangé renseignent sur la bougie suivante.

### Du marché au vecteur

Chaque ligne de la séquence contient trois identifiants. Le rendement reprend les sept classes du notebook précédent. L’étendue (haut − bas) / ouverture et le volume relatif à la médiane des sept jours précédents ont chacun cinq classes. Le calcul du volume exclut la bougie courante de la médiane. Une fois la bougie clôturée, les trois informations sont disponibles.

```text
Rendement    Étendue    Volume    Position
    ↓           ↓         ↓          ↓
  vecteur  + vecteur  + vecteur  + vecteur
                   ↓
         8 positions × 32 coordonnées
                   ↓
         2 blocs causaux et LayerNorm
                   ↓
      état final de la dernière position
             ↙                 ↘
        Direction            Amplitude
       2 probabilités       4 probabilités
```

La tête d’amplitude prédit la taille du prochain rendement entre clôtures. Elle apprend aussi les cas stables. La tête de direction apprend uniquement sur les mouvements d’au moins 0,10 % en valeur absolue. Un même vecteur reçoit donc deux signaux d’apprentissage quand le marché sort de la zone stable.

Si la tête d’amplitude attribue 20 % à la stabilité et que la tête de direction attribue 60 % à la hausse hors stabilité, la probabilité totale d’une hausse d’au moins 0,10 % vaut 0,80 × 0,60 = 48 %. Les autres issues sont la baisse (32 %) et la stabilité (20 %). À l’étape 11, retrouvez ce calcul en additionnant les trois classes de hausse.

### Comparaison CPU sur la période 2020–2026

Le témoin utilise les mêmes deux têtes et reçoit uniquement les rendements. Les deux réseaux voient les mêmes lots, avec la même graine (42) et 600 mises à jour par année. Le volume relatif incorpore un passé plus long que les huit bougies du contexte. La comparaison porte sur cet enrichissement complet. Elle ne sépare pas les contributions de l’étendue et du volume.

| Mesure | Rendement seul | OHLCV |
| --- | ---: | ---: |
| Perte jointe | 1,83822 | 1,81553 |
| Perte sur l’amplitude | 1,23720 | 1,21443 |
| Perte sur la direction hors stabilité | 0,68945 | 0,68953 |
| Classe correcte sur 15 157 prévisions | 23,71 % | 24,25 % |
| Direction correcte sur 13 213 mouvements hors stabilité | 54,36 % | 53,97 % |

La perte d’amplitude diminue sur chacune des sept périodes. La direction reste difficile à anticiper et son taux de réussite baisse de 0,39 point en moyenne globale. Les dates ont déjà servi aux expériences précédentes. Il faudrait une période indépendante et plusieurs graines pour vérifier la robustesse de ce résultat.

Le notebook utilise un nouveau cache OHLCV, car les anciens CSV ne contiennent que les clôtures. Il conserve les poids par année et par modèle, ainsi que les mesures par date dans `btc-usd-4h-multi-42.csv`. Les fichiers de données et de poids restent locaux.
