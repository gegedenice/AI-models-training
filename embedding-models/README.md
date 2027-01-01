# embedding-models/ — des vecteurs aux décisions

Dans [`encoder-from-scratch/01`](../encoder-from-scratch/01-bert-lecarnet.ipynb), on a pré-entraîné un BERT miniature. Il transforme un texte en **vecteurs**. Ce dossier montre **à quoi servent ces vecteurs**, en quatre variations.

Le fil conducteur : **un encodeur transforme une entrée en vecteur, et une petite tête prend une décision à partir de ce vecteur**. D'un notebook à l'autre, c'est surtout la décision qui change :

| Notebook | Entrée | Décision | Données | État |
|---|---|---|---|---|
| [`01-classifier-un-texte-allocine`](./01-classifier-un-texte-allocine.ipynb) | une critique de film | positive ou négative ? | [Allociné](https://huggingface.co/datasets/tblard/allocine) | 🧪 |
| [`02-modele-embeddings-recherche`](./02-modele-embeddings-recherche.ipynb) | une question, des extraits | quel extrait va avec la question ? | [Service-Public](https://huggingface.co/datasets/AgentPublic/service-public), [20 000 questions-réponses](https://huggingface.co/datasets/AgentPublic/sp_questions_corpus) | 🧪 |
| [`03-reranker`](./03-reranker.ipynb) | une paire (question, extrait) | l'extrait répond-il à la question ? | idem | 🧪 |
| [`04-de-la-classification-a-la-decision`](./04-de-la-classification-a-la-decision.ipynb) | une situation de jeu | quelle action jouer ? | un petit jeu, des parties enregistrées | 🧪 |

Le notebook 04 mène aux modèles de décision du dossier [`systemone-models/`](../systemone-models/).

**Ordre d'exécution** :
- `01` demande d'avoir exécuté [`encoder-from-scratch/01`](../encoder-from-scratch/01-bert-lecarnet.ipynb) avant ;
- `03` demande d'avoir exécuté `02` avant ;
- `02` et `04` sont indépendants.

Chaque notebook a deux profils, `cpu` et `gpu`, choisis automatiquement.

[`encoder.py`](./encoder.py) contient le code du BERT miniature du notebook `encoder-from-scratch/01`, avec un seul ajout : le **masque de remplissage** (voir 1.3).

---

## 1. Classifier un texte (notebook 01)

### 1.1 L'idée

Un encodeur transforme une critique en vecteur. On pose dessus une **tête** : une couche linéaire qui transforme ce vecteur en deux scores, « négatif » et « positif ». On compare trois façons de l'entraîner :

| | ce qu'on entraîne | ce que ça mesure |
|---|---|---|
| **encodeur figé** | la tête seulement (une régression logistique sur les vecteurs) | ce que le vecteur contient **déjà** |
| **encodeur réentraîné** (*fine-tuning*) | la tête et tout l'encodeur | ce qu'on peut atteindre en adaptant tout le modèle |
| **même modèle, sans pré-entraînement** | tout, depuis des poids au hasard | ce qu'apporte le pré-entraînement |

Chaque méthode est appliquée à notre BERT miniature (pré-entraîné sur des histoires pour enfants) et à [CamemBERT](https://huggingface.co/almanach/camembert-base), un BERT français de 110 M de paramètres pré-entraîné sur 138 Go de textes.

### 1.2 La référence : compter les mots

Avant tout réseau de neurones, on mesure une méthode classique : TF-IDF et régression logistique. On compte les mots de chaque critique, en donnant plus de poids aux mots rares, puis on apprend un poids par mot. Sur ce genre de tâche, cette méthode est **difficile à battre** : l'avis d'un spectateur tient souvent à quelques mots. Sa limite : elle ignore l'ordre des mots (« pas mauvais du tout »).

### 1.3 Le masque de remplissage

Les critiques n'ont pas toutes la même longueur. Pour les traiter par batchs, on complète les plus courtes avec un token `[PAD]`. Il faut alors dire à l'attention de **ne pas regarder** ces `[PAD]`. C'est le seul ajout d'[`encoder.py`](./encoder.py) par rapport au notebook 01, où tous les textes d'entraînement avaient la même longueur.

### 1.4 `[CLS]` ou moyenne ?

On résume un texte en un vecteur de deux façons : le vecteur du token `[CLS]`, placé en tête, ou la moyenne des vecteurs de tous les tokens. Avec un encodeur **figé**, la moyenne marche souvent mieux : le pré-entraînement par texte à trous ne demande rien à `[CLS]`. Avec un encodeur **réentraîné**, `[CLS]` devient utile : l'entraînement lui apprend à résumer ce qui compte pour la décision.

### 1.5 Ce qu'on observe

- Le pré-entraînement **aide**, même sur un sujet éloigné (des histoires pour enfants face à des critiques de films).
- Il aide d'autant plus que le modèle est grand et que les textes du pré-entraînement ressemblent à la tâche : CamemBERT domine.
- Le réentraînement **réorganise** l'espace des vecteurs : les critiques positives et négatives, mélangées au départ, forment deux groupes séparés (étape 7).

---

## 2. Un modèle d'embeddings pour la recherche (notebook 02)

### 2.1 L'idée

On veut que deux textes qui vont ensemble (une question et l'extrait qui y répond) aient des **vecteurs proches**. Chercher revient alors à calculer le vecteur de la question et à trouver les vecteurs d'extraits les plus proches. Les vecteurs des extraits se calculent **une fois pour toutes**, ce qui rend la recherche très rapide.

### 2.2 La comparaison

On reprend le cas du notebook RAG ([`decoder-finetuning/03`](../decoder-finetuning/03-nanochat-sft-rag-service-public.ipynb)) avec les mêmes extraits, le même nettoyage, le même moteur par mots-clés et les **mêmes questions de validation**. Sur toutes les questions, le moteur par mots-clés trouvait un extrait de la bonne fiche au premier rang dans 38 % des cas.

On compare :
- le moteur par mots-clés (TF-IDF) ;
- [`multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small), un modèle d'embeddings pré-entraîné, **tel quel** ;
- le même, **réentraîné** sur nos paires (question, bon extrait) ;
- un petit encodeur **sans pré-entraînement**, entraîné sur les mêmes paires ;
- la **fusion** des classements mots-clés et e5.

### 2.3 L'apprentissage contrastif

On prend un batch de *B* paires (question, bon extrait) et on calcule toutes les proximités question × extrait. On obtient un tableau *B* × *B* dont la diagonale contient les bonnes paires. La perte demande, pour chaque question, de **désigner son extrait parmi les *B*** : c'est une classification, avec l'entropie croisée. Les extraits des autres questions du batch servent de mauvaises réponses, sans rien coûter de plus (*in-batch negatives*). Cette perte s'appelle InfoNCE.

La **température** (τ = 0,05) divise les proximités avant l'entropie croisée, pour rendre les décisions plus tranchées.

### 2.4 Comment on mesure

Une recherche est réussie si l'un des *k* premiers extraits renvoyés appartient à une des fiches sources de la question (*recall@k*). C'est la définition du notebook RAG.

### 2.5 Ce que le notebook sauvegarde

Le dossier `recherche_service_public_{profil}/` contient le modèle e5 réentraîné, la base d'extraits, et les questions avec leurs 50 premiers candidats. Le notebook 03 les utilise.

---

## 3. Un reranker (notebook 03)

### 3.1 Bi-encodeur et cross-encodeur

| | bi-encodeur (notebook 02) | cross-encodeur, ou reranker (notebook 03) |
|---|---|---|
| ce que lit le modèle | la question **ou** un extrait | la question **et** l'extrait, ensemble |
| ce qu'il produit | un vecteur par texte | un score par paire |
| vitesse | très rapide : la base est encodée à l'avance | lent : un passage du modèle par paire |
| précision | bonne | meilleure : chaque mot de la question peut regarder chaque mot de l'extrait |

On combine les deux : le moteur rapide sélectionne 20 candidats, le reranker les remet dans l'ordre.

### 3.2 L'entraînement

On part de CamemBERT, avec une tête qui donne un score. Pour chaque question d'entraînement, on forme un groupe : le bon extrait et 7 **négatifs difficiles**. Ce sont des extraits que le moteur a jugés proches mais qui n'appartiennent pas à la bonne fiche. On demande au modèle de désigner le bon parmi les 8 : encore une classification.

### 3.3 Ce qu'on mesure

- *recall@1*, *recall@5* et **MRR** (*mean reciprocal rank*) : 1 si le bon extrait est premier, 1/2 s'il est deuxième, etc.
- Le **plafond** : le reranker ne peut pas trouver un extrait absent des 20 candidats.
- Le **coût** : quelques millisecondes par question pour le moteur, des dizaines pour le reranker.

---

## 4. De la classification à la décision (notebook 04)

### 4.1 Le jeu

Un robot doit rejoindre une gemme sur une petite grille, en contournant des rochers (infranchissables) et en évitant la lave (la partie est perdue). À chaque tour, il choisit une action parmi quatre : haut, bas, gauche, droite.

### 4.2 L'idée

Choisir une action, c'est **classer une situation** en quatre classes. On enregistre des parties d'un joueur, et on entraîne un modèle à prédire, pour chaque situation, l'action que le joueur a choisie. C'est le **clonage de comportement** (*behavior cloning*), la forme la plus simple d'apprentissage par imitation.

Le modèle est **le même encodeur** que dans les notebooks précédents. Chaque case de la grille devient un token, avec un vocabulaire de quelques « mots » (vide, rocher, lave, gemme, robot, hors de la grille), et la tête posée sur `[CLS]` donne un score par action. On centre la vue sur le robot : une même situation locale se ressemble alors d'un niveau à l'autre.

### 4.3 Les joueurs

| Joueur | Stratégie |
|---|---|
| **expert** | calcule le plus court chemin (carte des distances à la gemme) |
| **distrait** | joue comme l'expert, mais 30 % du temps au hasard |
| **pressé** | fonce vers la gemme sans planifier, et se bloque derrière les obstacles |
| **hasard** | une action au hasard à chaque tour |

### 4.4 Les limites de l'imitation

- **On imite aussi les défauts.** Les erreurs **au hasard** du joueur distrait se compensent : le modèle retient l'action la plus fréquente, qui est celle de l'expert. Les erreurs **systématiques** du joueur pressé sont apprises comme le reste : le clone ne fait pas mieux que lui.
- **Les erreurs s'accumulent.** Avec peu de parties d'entraînement, le modèle se trompe parfois, et arrive alors dans des situations que l'expert ne rencontrait jamais. Il n'a aucun exemple pour en sortir. Il peut être d'accord avec l'expert sur la plupart des situations enregistrées, et pourtant perdre beaucoup de parties.

### 4.5 Et après ?

Pour faire **mieux** que les parties qu'on imite, il faut savoir lesquelles sont **bonnes**. On peut conditionner le modèle sur le score qu'on vise : c'est l'idée du *Decision Transformer* (notebook à venir dans [`systemone-models/`](../systemone-models/)). On peut aussi laisser le modèle jouer et apprendre de ses résultats : c'est l'apprentissage par renforcement.

---

## Glossaire

| Terme | Définition |
|---|---|
| **embedding** | vecteur qui représente un texte (ou une image, une situation…) de façon que des entrées proches par le sens aient des vecteurs proches |
| **tête** (*head*) | petite couche posée sur un encodeur, qui transforme son vecteur en décision (classes, score) |
| **fine-tuning** | réentraîner un modèle pré-entraîné sur une nouvelle tâche |
| **encodeur figé** | encodeur dont on ne modifie pas les poids : on n'entraîne que la tête |
| **[CLS]** | token placé en tête du texte, dont le vecteur sert souvent de résumé |
| **apprentissage contrastif** | apprendre des vecteurs en rapprochant les paires qui vont ensemble et en éloignant les autres |
| **in-batch negatives** | utiliser les exemples des autres paires du batch comme mauvaises réponses |
| **négatif difficile** | mauvaise réponse qui ressemble beaucoup à la bonne |
| **bi-encodeur** | modèle qui encode séparément la question et le document |
| **cross-encodeur / reranker** | modèle qui lit la question et le document ensemble et donne un score de pertinence |
| **recall@k** | part des questions pour lesquelles un bon document est parmi les *k* premiers résultats |
| **MRR** | moyenne de 1/rang du premier bon résultat |
| **RRF** | *reciprocal rank fusion* : fusion de classements par la somme des 1/(60 + rang) |
| **behavior cloning** | apprendre à imiter les actions d'un joueur à partir de parties enregistrées |

## Références

- Devlin et al. (2018), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*.
- Martin et al. (2020), *CamemBERT: a Tasty French Language Model*.
- Reimers et Gurevych (2019), *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*.
- van den Oord et al. (2018), *Representation Learning with Contrastive Predictive Coding* (perte InfoNCE).
- Karpukhin et al. (2020), *Dense Passage Retrieval for Open-Domain Question Answering*.
- Wang et al. (2024), *Multilingual E5 Text Embeddings: A Technical Report*.
- Nogueira et Cho (2019), *Passage Re-ranking with BERT*.
- Bonifacio et al. (2021), *mMARCO: A Multilingual Version of the MS MARCO Passage Ranking Dataset*.
- Cormack et al. (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*.
- Pomerleau (1989), *ALVINN: An Autonomous Land Vehicle in a Neural Network* (premier clonage de comportement).
- Ross et al. (2011), *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger, accumulation des erreurs).
- Chen et al. (2021), *Decision Transformer: Reinforcement Learning via Sequence Modeling*.
- Données : [Allociné](https://huggingface.co/datasets/tblard/allocine) (MIT), [Service-Public.fr](https://huggingface.co/datasets/AgentPublic/service-public) (Licence Ouverte Etalab 2.0), [sp_questions_corpus](https://huggingface.co/datasets/AgentPublic/sp_questions_corpus) (MIT).
