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
