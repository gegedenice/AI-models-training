# Fine-tuning de décodeurs — guide

> Objectif : partir d'un **modèle de base** déjà pré-entraîné et l'adapter, d'abord à un **domaine** (pré-entraînement continu), puis à une **tâche** (suivre des instructions, SFT).

## Les notebooks de ce dossier

| Notebook | Contenu | Matériel |
|---|---|---|
| [`01-nanochat-cpt-service-public.ipynb`](./01-nanochat-cpt-service-public.ipynb) | **Pré-entraînement continu** du modèle nanochat généraliste (notebook 03) sur les fiches Service-Public.fr : apprentissage du domaine, mesure de l'oubli, rejeu, comparaison avec le Llama spécialisé du notebook 02. | GPU (par défaut) ou CPU |
| [`02-nanochat-sft-service-public.ipynb`](./02-nanochat-sft-service-public.ipynb) | **Fine-tuning supervisé (SFT)** sur ~20 000 questions-réponses Service-Public : format de conversation, masque de perte, *packing* ; SFT depuis le modèle généraliste et depuis le modèle spécialisé, pour mesurer ce qu'apporte le pré-entraînement continu. | GPU (par défaut) ou CPU |
| [`03-nanochat-sft-rag-service-public.ipynb`](./03-nanochat-sft-rag-service-public.ipynb) | **SFT avec contexte (RAG)** : le modèle apprend à répondre à partir d'extraits de fiches fournis dans la question (méthode RAFT : bon extrait + distracteur) ; moteur de recherche TF‑IDF, évaluation dans quatre conditions, mesure de l'ancrage des réponses dans les sources. | GPU |

**Prérequis** : avoir exécuté [`decoder-from-scratch/03-nanochat-fr.ipynb`](../decoder-from-scratch/03-nanochat-fr.ipynb), qui produit le code nanochat, le tokenizer et le checkpoint utilisés ici (dossier `decoder-from-scratch/nanochat_runs/`). Pour la comparaison de l'étape 5, le checkpoint et le tokenizer du notebook 02 sont aussi lus dans `decoder-from-scratch/`.

---

## Sommaire

1. [Trois façons d'entraîner un modèle de langage](#1-trois-façons-dentraîner-un-modèle-de-langage)
2. [Le notebook 01 : pré-entraînement continu](#2-le-notebook-01--pré-entraînement-continu)
   - 2.1 [Les données](#21-les-données)
   - 2.2 [Ce qui change dans la boucle d'entraînement](#22-ce-qui-change-dans-la-boucle-dentraînement)
   - 2.3 [L'oubli catastrophique et le rejeu](#23-loubli-catastrophique-et-le-rejeu)
   - 2.4 [Comparer des modèles qui n'ont pas le même tokenizer](#24-comparer-des-modèles-qui-nont-pas-le-même-tokenizer)
   - 2.5 [Profils et durées](#25-profils-et-durées)
   - 2.6 [Résultats obtenus](#26-résultats-obtenus)
3. [Le notebook 02 : fine-tuning supervisé (SFT)](#3-le-notebook-02--fine-tuning-supervisé-sft)
   - 3.1 [Les données](#31-les-données)
   - 3.2 [Le format de conversation](#32-le-format-de-conversation)
   - 3.3 [Le masque de perte](#33-le-masque-de-perte)
   - 3.4 [Packing](#34-packing)
   - 3.5 [L'expérience : partir du généraliste ou du spécialisé ?](#35-lexpérience--partir-du-généraliste-ou-du-spécialisé-)
   - 3.6 [Utiliser le modèle et limites](#36-utiliser-le-modèle-et-limites)
   - 3.7 [Résultats obtenus](#37-résultats-obtenus)
4. [Le notebook 03 : SFT avec contexte (RAG)](#4-le-notebook-03--sft-avec-contexte-rag)
   - 4.1 [De la mémoire à la lecture](#41-de-la-mémoire-à-la-lecture)
   - 4.2 [Le moteur de recherche](#42-le-moteur-de-recherche)
   - 4.3 [Construire les exemples : bon extrait et distracteur](#43-construire-les-exemples--bon-extrait-et-distracteur)
   - 4.4 [Évaluer : quatre conditions](#44-évaluer--quatre-conditions)
   - 4.5 [Mesurer l'ancrage](#45-mesurer-lancrage)
5. [Glossaire](#5-glossaire)
6. [Références](#6-références)

---

## 1. Trois façons d'entraîner un modèle de langage

| | Pré-entraînement | Pré-entraînement continu | Fine-tuning supervisé (SFT) |
|---|---|---|---|
| Point de départ | poids aléatoires | modèle de base | modèle de base (ou spécialisé) |
| Données | énorme corpus brut et varié | corpus brut d'un **domaine** | paires **instruction → réponse** |
| Objectif | token suivant, sur tout le texte | token suivant, sur tout le texte | token suivant, **seulement sur les réponses** |
| Ce que le modèle apprend | la langue, des connaissances générales | le vocabulaire, les tournures et les faits du domaine | un **comportement** : répondre, suivre un format |
| Exemple dans ce dépôt | `decoder-from-scratch/03` | `decoder-finetuning/01` | `decoder-finetuning/02` |

Le pré-entraînement continu (*continued pretraining*, ou *domain-adaptive pretraining*, DAPT) est donc un pré-entraînement, mais qui ne part pas de zéro. Techniquement, rien ne le distingue d'un pré-entraînement : même modèle, même perte, même optimiseur. Ce qui change, ce sont les **réglages** : point de départ, taille du corpus, taux d'apprentissage.

## 2. Le notebook 01 : pré-entraînement continu

### 2.1 Les données

- **Domaine** : les fiches Service-Public.fr, reconstruites exactement comme au notebook 02 (même nettoyage, même graine pour le découpage). Les fiches de validation sont donc identiques dans les deux notebooks. Environ 9 M tokens avec le tokenizer de nanochat.
- **Rejeu** : quelques milliers de documents d'entraînement de FineWeb‑2, relus dans les fichiers du notebook 03.
- **Mesure de l'oubli** : la validation FineWeb‑2 du notebook 03.

On garde le **tokenizer du modèle de base**. Il découpe le vocabulaire administratif en plus de morceaux qu'un tokenizer spécialisé, mais en changer obligerait à réapprendre les embeddings. (Certains projets ajoutent des tokens de domaine au vocabulaire et n'apprennent que leurs embeddings ; ce n'est pas fait ici.)

Les fiches étant plus longues que le contexte, on tire des **fenêtres au hasard** dans le flux de tokens plutôt que d'utiliser le *dataloader* de nanochat, qui range des documents entiers par ligne et jetterait la fin des fiches longues.

### 2.2 Ce qui change dans la boucle d'entraînement

La boucle est écrite dans le notebook (une quarantaine de lignes) avec les briques de nanochat : modèle, optimiseur Muon + AdamW (`model.setup_optimizer`), métrique bpb (`evaluate_bpb`), sauvegarde (`save_checkpoint`).

| Réglage | Pré-entraînement (notebook 03) | Pré-entraînement continu |
|---|---|---|
| Poids de départ | aléatoires | modèle de base |
| Taux d'apprentissage | warmup, plateau, descente | **re-warmup** court (5 %) vers **50 %** du taux de référence, puis descente linéaire à 0 |
| *Weight decay* | oui | non |
| Optimiseur | neuf | neuf (ses moyennes mobiles se reconstituent pendant le re-warmup) |
| Durée | ~200 M tokens vus une fois | ~9 M tokens vus 1 à 2 fois |

**Pourquoi un re-warmup ?** Le modèle de base a terminé son entraînement avec un taux d'apprentissage presque nul. Lui appliquer d'un coup un taux élevé provoque un pic de perte et un oubli brutal. On remonte donc progressivement, et pas jusqu'au maximum.

**Pourquoi pas de *weight decay* ?** Le *weight decay* tire les poids vers zéro. Ici on veut au contraire qu'ils restent **proches de ceux du modèle de base**. L'étape 6.2 du notebook montre pourtant qu'ils bougent nettement (~25 % d'écart relatif pour les matrices) : avec Muon, chaque mise à jour a une norme fixe, quelle que soit la taille du gradient.

### 2.3 L'oubli catastrophique et le rejeu

Un réseau entraîné sur une nouvelle distribution de données a tendance à dégrader ses performances sur l'ancienne : c'est l'**oubli catastrophique**. Le notebook le rend visible en mesurant, pendant tout l'entraînement, **deux** bpb : celui des fiches Service-Public (il baisse) et celui du français généraliste (il remonte).

Deux leviers le limitent :
- un **taux d'apprentissage modéré**, qui garde le modèle près de son point de départ ;
- le **rejeu** (*replay*) : une partie de chaque batch (ici 25 %) reprend des textes du pré-entraînement. Le modèle est ainsi « rappelé » à l'ancienne distribution pendant qu'il apprend la nouvelle.

Les deux variantes du notebook (domaine seul / domaine + rejeu) ont le **même nombre d'itérations** : la variante avec rejeu voit 25 % de tokens de domaine en moins, pour le même calcul.

### 2.4 Comparer des modèles qui n'ont pas le même tokenizer

Le Llama du notebook 02 a été entraîné uniquement sur Service-Public, avec un tokenizer spécialisé de 8 192 tokens, et sa perte est exprimée en nats par token. Le modèle nanochat utilise un tokenizer généraliste de 32 768 tokens. Les pertes par token ne sont pas comparables : un tokenizer qui fait des tokens plus longs a mécaniquement une perte par token plus élevée.

Le **bpb** (*bits per byte*) ramène tout au nombre d'octets de texte :

$$\text{bpb} = \frac{\text{perte par token (nats)}}{\ln 2 \times \text{octets par token}}$$

Le notebook mesure le nombre d'octets par token du tokenizer du notebook 02 sur les mêmes fiches de validation, convertit sa meilleure perte, et compare. La comparaison reste approximative (fenêtres d'évaluation différentes, prise en compte des tokens de fin de document), mais l'ordre de grandeur est fiable.

### 2.5 Profils et durées

| Profil | Contexte | Batch | Époques | Itérations (≈) | Durée indicative |
|---|---|---|---|---|---|
| `gpu` (A2, modèle `fr_d6`) | 1 024 | 32 768 tokens | 2 | ~600 par variante | ~30‑45 min pour les deux variantes |
| `cpu` (modèle `fr_d4`) | 256 | 8 192 tokens | 1 | ~1 100 par variante | ~30‑60 min pour les deux variantes |

Le nombre d'itérations est calculé à partir de la taille réelle du corpus. Les checkpoints sont sauvegardés au format nanochat dans `decoder-from-scratch/nanochat_runs/base_checkpoints/fr_dN_sp` et `fr_dN_sp_rejeu`, et se rechargent avec `load_model("base", device, phase="eval", model_tag=...)`.

### 2.6 Résultats obtenus

Exécution sur un NVIDIA A2, à partir du modèle `fr_d6` du notebook 03 (492 itérations par variante, ~12 min chacune) :

| Modèle | bpb Service-Public | bpb FineWeb‑2 |
|---|---|---|
| Llama, domaine seul depuis zéro (notebook 02, 31 M paramètres) | 0,677 (converti) | — |
| nanochat de base (notebook 03) | 0,816 | 1,133 |
| A : pré-entraînement continu, domaine seul | **0,538** | 1,366 (+0,233) |
| B : pré-entraînement continu + 25 % de rejeu | 0,547 | **1,111** (−0,022) |

- **Le domaine s'apprend vite** : l'essentiel du gain est acquis en 50 itérations ; la seconde époque n'apporte presque plus rien.
- **Le modèle généraliste, avant spécialisation, est moins bon sur les fiches que le petit Llama spécialisé** (0,816 contre 0,677), mais **après** spécialisation il le dépasse nettement (0,538) : la langue apprise sur 200 M tokens se combine au domaine appris sur 8 M.
- **Sans rejeu, l'oubli est important et continu** : le bpb généraliste remonte pendant tout l'entraînement.
- **Avec 25 % de rejeu, l'oubli disparaît** (le bpb généraliste baisse même légèrement, le modèle de base étant sous-entraîné), pour un coût minime sur le domaine. La variante B est le meilleur point de départ pour le SFT.
- **Les générations changent de nature** : le modèle de base parle de banques et de référencement pour une carte grise ; les modèles spécialisés citent la mairie, la préfecture, les conditions de ressources, et reprennent les formules des fiches (« Voici une liste de différentes questions… »). Les faits restent souvent faux : le modèle a appris le **style** et le **vocabulaire** du domaine bien plus que son contenu exact.
- Pour « vous devez vous rendre à la… », la probabilité de « mairie » passe de 11 % à 62 % (A) ou 52 % (B).

Le bpb FineWeb‑2 du modèle de base mesuré ici (1,13) diffère de celui du notebook 03 (1,07) parce que le protocole n'est pas le même (fenêtres coupées n'importe où dans les documents, contre des lignes qui commencent toutes au début d'un document dans nanochat). Seules les mesures d'un même protocole sont comparables entre elles.

---

## 3. Le notebook 02 : fine-tuning supervisé (SFT)

### 3.1 Les données

[`AgentPublic/sp_questions_corpus`](https://huggingface.co/datasets/AgentPublic/sp_questions_corpus) (licence MIT) : ~20 000 paires question-réponse sur les fiches Service-Public.fr, **générées par GPT** à partir des fiches. Ce sont des **données synthétiques** : le petit modèle apprend à imiter le style de réponse d'un grand modèle (une forme de *distillation*), erreurs comprises. Le fichier est un tableur Excel ; le notebook détecte les colonnes question et réponse (on peut les forcer avec `QUESTION_COL` et `ANSWER_COL`). Après nettoyage et dédoublonnage, 1 000 paires sont réservées à la validation.

### 3.2 Le format de conversation

nanochat réserve depuis le pré-entraînement des tokens spéciaux pour les conversations. `tokenizer.render_conversation` transforme une paire en :

```
<|bos|> <|user_start|> question <|user_end|> <|assistant_start|> réponse <|assistant_end|>
```

Pour générer, `tokenizer.render_for_completion` produit le même début jusqu'à `<|assistant_start|>` inclus ; le modèle écrit la réponse, et l'`Engine` de nanochat s'arrête dès qu'il produit `<|assistant_end|>`. Avant le SFT, le modèle n'a jamais vu ces tokens et ne sait pas quoi en faire ; après, il a appris à répondre **et à s'arrêter** (le notebook trace la probabilité de `<|assistant_end|>` le long d'une réponse).

### 3.3 Le masque de perte

`render_conversation` renvoie aussi un **masque** : 1 pour les tokens de la réponse et le `<|assistant_end|>` final, 0 pour le reste. Les cibles des positions masquées valent `-1`, la valeur que `cross_entropy(..., ignore_index=-1)` ignore. Le modèle **voit** la question (elle conditionne la réponse) mais n'est **pas entraîné à la produire**. C'est la différence essentielle avec le pré-entraînement, où chaque token est une cible.

La métrique de validation est donc le **bpb des réponses** : `evaluate_bpb` ignore aussi les cibles `-1`.

### 3.4 Packing

Les conversations sont plus courtes que le contexte (1 024 tokens). Le notebook en range plusieurs à la suite dans chaque ligne (*packing*), puis complète la fin de la ligne avec des tokens de remplissage dont la cible est `-1`. Les conversations sont remélangées à chaque époque. (Comme dans nanochat, l'attention n'est pas coupée entre deux conversations d'une même ligne : chaque conversation commence par `<|bos|>`, et le modèle apprend à ne pas tenir compte de ce qui précède.)

### 3.5 L'expérience : partir du généraliste ou du spécialisé ?

Le même SFT (même données, mêmes réglages, même boucle qu'au notebook 01 : re-warmup vers 50 % du taux de référence, descente linéaire, pas de *weight decay*) est fait deux fois :
- à partir du modèle **généraliste** du notebook 03 (`fr_d6`) ;
- à partir du modèle **spécialisé avec rejeu** du notebook 01 (`fr_d6_sp_rejeu`).

L'écart de bpb des réponses à la fin mesure ce qu'apporte le pré-entraînement continu, à SFT identique.

### 3.6 Utiliser le modèle et limites

Les modèles sont sauvegardés dans `decoder-from-scratch/nanochat_runs/chatsft_checkpoints/` (`fr_d6_sft`, `fr_d6_sp_rejeu_sft`), là où les outils de chat de nanochat les cherchent :

```bash
cd decoder-from-scratch/nanochat
NANOCHAT_BASE_DIR=../nanochat_runs python -m scripts.chat_cli -i sft -g fr_d6_sp_rejeu_sft
```

**Limites** : avec ~23 M de paramètres « de calcul », le modèle répond au bon format et avec le bon vocabulaire, mais **invente** souvent les faits (délais, montants, organismes). Un assistant fiable s'appuierait sur la **recherche documentaire** (RAG) et sur un modèle bien plus grand. Pistes proposées dans le notebook : SFT sans masque, SFT avec un extrait de fiche dans la question, LoRA.

### 3.7 Résultats obtenus

Exécution sur un NVIDIA A2 : 19 636 conversations d'entraînement (4,8 M tokens, dont 4,3 M supervisés), *packing* en 5 426 lignes de 1 024 tokens (remplissage 86 %), 339 itérations par SFT (2 époques), environ 1 minute d'entraînement chacun.

| Point de départ | bpb des réponses avant SFT | après SFT |
|---|---|---|
| généraliste (`fr_d6`, notebook 03) | 0,642 | 0,421 |
| spécialisé avec rejeu (`fr_d6_sp_rejeu`, notebook 01) | **0,577** | **0,406** |

- **Le pré-entraînement continu aide**, mais l'écart se resserre : 0,065 bpb avant le SFT, 0,015 après. Les 4,3 M tokens de réponses sont eux-mêmes du texte du domaine : le SFT rattrape une partie de ce que le pré-entraînement continu avait appris.
- **Le format s'apprend en quelques dizaines d'itérations** : dès le step 25, les deux modèles ont perdu l'essentiel de leur écart au format ; la suite améliore lentement le contenu.
- **Avant le SFT**, le modèle spécialisé ne sait pas quoi faire des tokens de conversation : il répète la question, ou se met à écrire un message de forum (« Bonjour à tous, j'ai un problème avec la perte de ma carte grise… »).
- **Après le SFT**, les réponses ont le style des réponses de GPT du jeu de données (« Pour faire une demande de passeport, il est nécessaire de suivre certaines démarches administratives. Tout d'abord… ») et le vocabulaire du domaine (ANTS, préfecture, mairie, Caisse d'allocations familiales). Le modèle spécialisé est un peu plus précis (perte de carte grise : préfecture et sous-préfecture), mais **les deux inventent** : un congé de maternité de « 8 jours », une demande de passeport « par courrier recommandé », un extrait d'acte de naissance envoyé à la « maison départementale des personnes handicapées ». On observe aussi des boucles de répétition (« à temps partiel, à temps partiel… »).
- **Le modèle sait s'arrêter**, mais tard : les réponses du jeu de données font ~300 tokens, et les générations coupées à 150 tokens dans le notebook ne vont pas jusqu'au `<|assistant_end|>`.

**Une piste offerte par le jeu de données.** La colonne `prompt` contient, pour chaque question, les **extraits de fiches** que GPT avait reçus pour rédiger sa réponse (« Voici plusieurs références sur un même thème… »). On peut donc refaire le SFT en mettant ces extraits dans le message de l'utilisateur : le modèle apprend alors à **répondre à partir d'un document fourni** plutôt que de mémoire, c'est-à-dire le principe du RAG.

---

## 4. Le notebook 03 : SFT avec contexte (RAG)

### 4.1 De la mémoire à la lecture

| | SFT classique (notebook 02) | SFT avec contexte (notebook 03) |
|---|---|---|
| Message de l'utilisateur | la question | des extraits de fiches + la question |
| Ce que le modèle apprend | répondre de mémoire | répondre en **lisant** les extraits |
| Ce qu'il faut à l'utilisation | le modèle seul | le modèle **et un moteur de recherche** (RAG) |

C'est une forme classique de SFT : les jeux d'instructions généraux contiennent des tâches avec contexte (le champ `input` d'Alpaca, la catégorie *closed QA* de Dolly), et des méthodes y sont consacrées, comme **RA-DIT** (Meta, 2023) et **RAFT** (2024). Recopier et reformuler une information présente dans le contexte est beaucoup plus facile que de la mémoriser : c'est ce qui rend le RAG efficace même avec un petit modèle.

Le masque de perte ne change pas : seule la réponse est supervisée ; les extraits et la question sont lus, pas appris.

### 4.2 Le moteur de recherche

Les fiches Service-Public sont déjà découpées en **extraits** (*chunks*). Le notebook les indexe avec **TF‑IDF** (`scikit-learn`) : un mot pèse d'autant plus qu'il est fréquent dans l'extrait et rare dans l'ensemble. Pour une question, on renvoie les extraits dont le vecteur a le meilleur cosinus avec celui de la question.

On mesure d'abord le **recall@k** : la part des questions pour lesquelles un extrait d'une des fiches sources (colonne `urls_contexts` du jeu de questions) figure parmi les *k* premiers résultats. C'est le plafond du système : un passage non retrouvé ne peut pas être lu.

Les systèmes réels utilisent plutôt des **embeddings denses** (le jeu Service-Public fournit des vecteurs `bge-m3`), souvent combinés à TF‑IDF ou BM25 : c'est une des pistes proposées.

### 4.3 Construire les exemples : bon extrait et distracteur

Pour chaque question du jeu de données :
- **bon extrait** (*oracle*) : parmi les extraits de la première fiche source, celui qui ressemble le plus à la question et à la réponse ;
- **distracteur** : l'extrait le mieux classé par le moteur pour la question qui appartient à **une autre fiche**. Il parle du même sujet sans contenir la réponse.

Les deux sont présentés dans un ordre aléatoire (méthode RAFT). Chaque extrait est limité à 280 tokens : avec deux extraits, il reste ~400 tokens pour la question et la réponse dans le contexte de 1 024 tokens. Les exemples trop longs sont écartés, et les questions dont la fiche source a disparu depuis 2023 aussi.

Le SFT part du même modèle que le notebook 02 (`fr_d6_sp_rejeu`), avec les mêmes réglages ; il est sauvegardé dans `chatsft_checkpoints/fr_d6_sp_rejeu_sft_rag`.

### 4.4 Évaluer : quatre conditions

On mesure le bpb des **mêmes réponses de référence**, pour le modèle du notebook 02 et celui du notebook 03, dans quatre conditions :

| Condition | Contexte fourni | Ce que ça teste |
|---|---|---|
| sans contexte | aucun | la mémoire |
| oracle + distracteur | bon extrait + distracteur | la lecture, comme à l'entraînement |
| mauvais extraits | distracteur + extrait au hasard | la résistance à un contexte trompeur |
| moteur de recherche | les 2 premiers résultats TF‑IDF | le système RAG complet |

Pour que la comparaison soit juste, la validation ne garde que les questions qui tiennent dans le contexte **dans toutes les conditions**.

Autre précaution, plus importante encore : la validation reprend **exactement les questions de validation du notebook 02** (même nettoyage, même mélange aléatoire), et elles sont exclues de l'entraînement. Sinon, une partie des questions de validation aurait servi à entraîner le modèle du notebook 02, qui en aurait mémorisé les réponses : c'est une **fuite de données** (*data leakage*). Une première version du notebook tirait sa propre validation au hasard : le modèle du notebook 02 y obtenait 0,34 bpb sans contexte, contre 0,41 sur sa vraie validation, et paraissait meilleur que le modèle RAG avec le bon extrait. La règle générale : **on ne compare des modèles que sur des données qu'aucun d'eux n'a vues**.

### 4.5 Mesurer l'ancrage

Sur quelques dizaines de questions, on génère une réponse avec chaque modèle et on calcule, par rapport aux extraits trouvés par le moteur :
- la part des **trigrammes** (suites de 3 mots) de la réponse présents dans les extraits ;
- la part des **nombres** de la réponse (délais, montants…) présents dans les extraits ou la question. Un nombre absent des sources est probablement inventé.

Le notebook surligne aussi, dans les réponses, les passages repris des extraits. Ces mesures sont grossières (une bonne reformulation ne reprend pas les mots), mais elles montrent clairement le changement de comportement.

**Ce notebook demande le profil GPU** : le contexte de 256 tokens des modèles du profil CPU est trop court pour des extraits, une question et une réponse.

### 4.6 Résultats obtenus

Exécution sur un NVIDIA A2 : 34 814 extraits issus de 3 563 fiches ; 20 393 questions dont une fiche source existe encore. Validation : 983 questions (celles du notebook 02) ; entraînement : 19 322 exemples, *packés* en 16 314 lignes (en pratique un exemple par ligne), 1 020 itérations (2 époques), **moins de 3 minutes**.

**Le moteur de recherche** est le maillon faible : un extrait d'une des fiches sources n'est en tête des résultats que pour 38 % des questions.

| *k* | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| recall@k | 37,8 % | 48,3 % | 62,1 % | 72,1 % |

**bpb des réponses de référence** selon ce qu'on donne au modèle :

| Modèle | sans contexte | bon extrait + distracteur | mauvais extraits | moteur de recherche |
|---|---|---|---|---|
| SFT sans contexte (notebook 02) | 0,405 | 0,403 | 0,420 | 0,413 |
| SFT avec contexte (notebook 03) | 0,422 | **0,383** | 0,415 | 0,402 |

- **Le modèle du notebook 03 lit les extraits** : avec le bon extrait, il passe de 0,422 à 0,383 ; c'est le meilleur score du tableau. Celui du notebook 02 n'en tire rien (0,405 → 0,403) : savoir **utiliser** un document fourni est une compétence qui s'apprend.
- **Les mauvais extraits ne le trompent pas beaucoup** (0,415, à peine moins bien que sans contexte) : les distracteurs de l'entraînement ont joué leur rôle.
- **Sans contexte, il est un peu moins bon** que le modèle du notebook 02 (0,422 contre 0,405) : il a appris à s'appuyer sur les extraits plutôt qu'à mémoriser.
- **Avec le moteur de recherche** (0,402), le gain sur le notebook 02 reste faible : une fois sur deux, le bon extrait n'est pas trouvé. Améliorer la recherche est le levier principal.
- **Le gain reste modeste en valeur absolue** : les réponses de référence ont été écrites par GPT à partir de trois fiches entières, dont deux extraits de 280 tokens ne couvrent qu'une partie.

**Les générations** reprennent davantage les sources (7 % de trigrammes repris, contre 3 % pour le notebook 02), avec le vocabulaire exact des extraits (« s'absenter pour participer à une campagne électorale », « reconnaissance du caractère professionnel de l'accident »). Mais un modèle de 6 couches **recopie mal** : il tourne en boucle sur la même phrase, mélange les sujets (un « règlement de copropriété » dans une question de droit du travail) et invente toujours. La part de nombres sourcés (14 %, sur 40 questions seulement) ne montre pas d'amélioration : ces modèles sont trop petits pour reporter fidèlement un délai ou un montant. Le SFT avec contexte change le **comportement** (aller chercher dans les extraits) ; la **fidélité** demande un modèle plus gros.

---

## 5. Glossaire

| Terme | Définition |
|---|---|
| **Modèle de base** | modèle issu du pré-entraînement : il continue du texte, mais ne suit pas d'instructions. |
| **Pré-entraînement continu (DAPT)** | poursuite du pré-entraînement d'un modèle de base sur un corpus de domaine. |
| **Oubli catastrophique** | dégradation des performances sur les anciennes données quand on entraîne sur de nouvelles. |
| **Rejeu (*replay*)** | mélange de données de l'ancienne distribution dans les batchs du nouvel entraînement, pour limiter l'oubli. |
| **Re-warmup** | remontée progressive du taux d'apprentissage au début d'un entraînement qui repart d'un modèle déjà entraîné. |
| **bpb** | perte exprimée en bits par octet de texte, comparable entre tokenizers différents. |
| **SFT** | fine-tuning supervisé sur des paires instruction → réponse, la perte n'étant calculée que sur les réponses. |
| **Masque de perte** | indique, token par token, si la perte est calculée (1) ou ignorée (0, cible `-1`). |
| **Packing** | rangement de plusieurs exemples courts à la suite dans une même ligne du batch, pour limiter le remplissage. |
| **Données synthétiques** | données d'entraînement produites par un autre modèle (ici, des questions-réponses générées par GPT). |
| **Distillation** | entraînement d'un petit modèle à imiter les sorties d'un plus grand. |
| **RAG** | génération augmentée par la recherche : on fournit au modèle des documents pertinents dans sa requête. |
| **Extrait (*chunk*)** | passage de quelques centaines de mots d'un document, unité de recherche en RAG. |
| **TF‑IDF** | pondération des mots d'un texte : fréquents dans le texte, rares dans le corpus. Base des moteurs de recherche lexicaux. |
| **Recall@k** | part des requêtes pour lesquelles un passage pertinent figure parmi les *k* premiers résultats. |
| **Distracteur** | extrait proche du sujet mais qui ne contient pas la réponse, ajouté à l'entraînement pour apprendre au modèle à trier. |
| **Ancrage** | fait qu'une réponse s'appuie sur les sources fournies plutôt que sur la mémoire du modèle. |
| **LoRA** | méthode de fine-tuning qui n'apprend qu'une correction de faible rang des matrices, au lieu de les modifier entièrement. |

## 6. Références

- Gururangan et al., 2020, *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*.
- Gupta et al., 2023, *Continual Pre-Training of Large Language Models: How to (re)warm your model?*
- Ibrahim et al., 2024, *Simple and Scalable Strategies to Continually Pre-train Large Language Models*.
- McCloskey & Cohen, 1989, *Catastrophic Interference in Connectionist Networks*.
- Ouyang et al., 2022, *Training language models to follow instructions with human feedback* (InstructGPT : SFT puis RLHF).
- Zhou et al., 2023, *LIMA: Less Is More for Alignment*.
- Lin et al., 2023, *RA-DIT: Retrieval-Augmented Dual Instruction Tuning*.
- Zhang et al., 2024, *RAFT: Adapting Language Model to Domain Specific RAG*.
- Lewis et al., 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*.
- AgentPublic, [*sp_questions_corpus*](https://huggingface.co/datasets/AgentPublic/sp_questions_corpus).
- Hu et al., 2021, *LoRA: Low-Rank Adaptation of Large Language Models*.
- A. Karpathy, [nanochat](https://github.com/karpathy/nanochat).
- AgentPublic / DILA, [*Service-Public.fr practical sheets dataset*](https://huggingface.co/datasets/AgentPublic/service-public).
