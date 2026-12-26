# Encodeurs *from scratch*

Les modèles du dossier [`decoder-from-scratch/`](../decoder-from-scratch/) **écrivent** : ils devinent le mot suivant. Ce dossier construit l'autre grande famille de Transformers, les **encodeurs** (BERT et ses descendants), qui **comprennent** : ils transforment un texte en vecteurs, pour classer, chercher ou comparer.

| Notebook | Idée | Statut |
|---|---|---|
| [`01-bert-lecarnet`](./01-bert-lecarnet.ipynb) | pré-entraîner un BERT miniature au texte à trous, sur le même corpus que le GPT | 🧪 |
| `02` classifier un texte | une petite tête sur le vecteur `[CLS]` ; ce qu'apporte le pré-entraînement | 🔜 |
| `03` un modèle d'embeddings | rapprocher une question et sa réponse, et chercher par le sens | 🔜 |
| `04` un reranker | classer des paires (question, extrait) | 🔜 |
| `05` de la classification à la décision | choisir une action, c'est classer une situation | 🔜 |

---

## 1. Le notebook 01 : un BERT miniature

### 1.1 Deux changements par rapport au GPT

Le notebook reprend presque mot pour mot [`decoder-from-scratch/01-gpt2-lecarnet`](../decoder-from-scratch/01-gpt2-lecarnet.ipynb) : même corpus (LeCarnet), même tokenizer, même taille de modèle, même boucle d'entraînement. Seules deux choses changent :

| | GPT (décodeur) | BERT (encodeur) |
|---|---|---|
| Ce que voit chaque mot | les mots **précédents** (masque causal) | **tous** les mots, avant et après |
| L'exercice d'entraînement | deviner le mot **suivant** | deviner les mots **cachés** (texte à trous) |
| Usage | écrire du texte | représenter du texte par des vecteurs |

Dans le code, la différence d'architecture tient en un drapeau, `causal`. Le notebook le prouve en chargeant le GPT du notebook décodeur dans **la même classe**, avec `causal=True`.

### 1.2 Les tokens spéciaux

Le tokenizer BPE du GPT (8 192 tokens) reçoit quatre tokens de plus :
- `[MASK]` : le trou du texte à trous ;
- `[CLS]` : placé au début de chaque séquence ; son vecteur final servira à résumer la phrase (notebook 02) ;
- `[SEP]` : sépare deux textes (une question et une réponse, plus tard) ;
- `[PAD]` : remplissage.

Les numéros des autres tokens ne changent pas : les données tokenisées par le notebook GPT sont réutilisées telles quelles si elles sont présentes.

### 1.3 Le texte à trous (*Masked Language Modeling*)

On choisit 15 % des positions au hasard. Parmi elles : 80 % deviennent `[MASK]`, 10 % un mot au hasard, 10 % restent inchangées (sinon le modèle n'apprendrait à travailler que là où il voit `[MASK]`, un token absent des vrais textes). La cible est le mot d'origine à ces positions, `-1` ailleurs : la perte ne porte que sur les mots cachés. Conséquence : un encodeur apprend sur 15 % des tokens lus, contre 100 % pour un GPT.

### 1.4 Ce que montre le notebook

- **Le texte à trous** : « Le petit [MASK] aboie dans le jardin. » Pour trouver « chien », il faut lire « aboie », qui vient **après** le trou.
- **La comparaison avec le GPT**, qui ne voit que « Le petit » et propose donc la même chose pour « … aboie » et « … miaule ».
- **Les cartes d'attention** : un carré plein pour BERT, un triangle pour le GPT.
- **Un mot qui change de sens selon ce qui suit** : « Léo regarda la glace et la mangea / la lécha / s'y vit. » Pour le GPT, le vecteur de « glace » est identique dans les trois phrases (le début est le même) ; pour BERT, il dépend de la fin.
- **Une phrase, un vecteur** : le vecteur `[CLS]` et la moyenne des vecteurs des mots. Les deux donnent des similarités toutes élevées, même entre phrases sans rapport : le modèle n'a jamais appris à comparer des phrases. C'est le point de départ des notebooks suivants.

### 1.5 Durée

Profil `cpu` : environ 5 M de paramètres, 15 à 30 minutes. Profil `gpu` : environ 14 M de paramètres, 30 à 60 minutes sur un NVIDIA A2. Sans le notebook GPT exécuté au préalable, il faut ajouter le temps de tokenisation du corpus, et la comparaison de l'étape 9 est sautée.

---

## 2. Glossaire

- **Encodeur** : Transformer sans masque causal ; chaque token voit toute la séquence. Il produit un vecteur par token.
- **Décodeur** : Transformer avec masque causal ; chaque token ne voit que les précédents. Il sert à générer du texte.
- **Masque causal** : matrice triangulaire qui interdit à un token de regarder les tokens suivants.
- **MLM** (*Masked Language Modeling*) : entraînement au texte à trous ; on cache des tokens et le modèle doit les retrouver.
- **`[CLS]`, `[SEP]`, `[MASK]`, `[PAD]`** : tokens spéciaux des encodeurs (résumé de la séquence, séparateur, trou, remplissage).
- **Représentation contextuelle** : le vecteur d'un mot après les couches du modèle, qui dépend des autres mots de la phrase.
- ***Mean pooling*** : faire la moyenne des vecteurs des tokens pour obtenir un vecteur par phrase.
- **Similarité cosinus** : le cosinus de l'angle entre deux vecteurs ; 1 s'ils pointent dans la même direction.

## 3. Références

- J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019.
- Y. Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach*, 2019.
- L. Martin et al., *CamemBERT: a Tasty French Language Model*, ACL 2020.
- K. Ethayarajh, *How Contextual are Contextualized Word Representations?*, EMNLP 2019 (les vecteurs « en cône »).
- N. Reimers, I. Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, EMNLP 2019.
- LeCarnet : jeu de données `MaxLSB/LeCarnet` sur le Hugging Face Hub.
