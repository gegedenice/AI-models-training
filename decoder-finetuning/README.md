# Fine-tuning de décodeurs — guide

> Objectif : partir d'un **modèle de base** déjà pré-entraîné et l'adapter, d'abord à un **domaine** (pré-entraînement continu), puis à une **tâche** (suivre des instructions, SFT).

## Les notebooks de ce dossier

| Notebook | Contenu | Matériel |
|---|---|---|
| [`01-nanochat-cpt-service-public.ipynb`](./01-nanochat-cpt-service-public.ipynb) | **Pré-entraînement continu** du modèle nanochat généraliste (notebook 03) sur les fiches Service-Public.fr : apprentissage du domaine, mesure de l'oubli, rejeu, comparaison avec le Llama spécialisé du notebook 02. | GPU (par défaut) ou CPU |
| `02-nanochat-sft` *(à venir)* | Fine-tuning supervisé (SFT) : transformer le modèle spécialisé en assistant qui répond à des questions. | GPU ou CPU |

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
3. [Glossaire](#3-glossaire)
4. [Références](#4-références)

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

## 3. Glossaire

| Terme | Définition |
|---|---|
| **Modèle de base** | modèle issu du pré-entraînement : il continue du texte, mais ne suit pas d'instructions. |
| **Pré-entraînement continu (DAPT)** | poursuite du pré-entraînement d'un modèle de base sur un corpus de domaine. |
| **Oubli catastrophique** | dégradation des performances sur les anciennes données quand on entraîne sur de nouvelles. |
| **Rejeu (*replay*)** | mélange de données de l'ancienne distribution dans les batchs du nouvel entraînement, pour limiter l'oubli. |
| **Re-warmup** | remontée progressive du taux d'apprentissage au début d'un entraînement qui repart d'un modèle déjà entraîné. |
| **bpb** | perte exprimée en bits par octet de texte, comparable entre tokenizers différents. |
| **SFT** | fine-tuning supervisé sur des paires instruction → réponse, la perte n'étant calculée que sur les réponses. |
| **LoRA** | méthode de fine-tuning qui n'apprend qu'une correction de faible rang des matrices, au lieu de les modifier entièrement. |

## 4. Références

- Gururangan et al., 2020, *Don't Stop Pretraining: Adapt Language Models to Domains and Tasks*.
- Gupta et al., 2023, *Continual Pre-Training of Large Language Models: How to (re)warm your model?*
- Ibrahim et al., 2024, *Simple and Scalable Strategies to Continually Pre-train Large Language Models*.
- McCloskey & Cohen, 1989, *Catastrophic Interference in Connectionist Networks*.
- Hu et al., 2021, *LoRA: Low-Rank Adaptation of Large Language Models*.
- A. Karpathy, [nanochat](https://github.com/karpathy/nanochat).
- AgentPublic / DILA, [*Service-Public.fr practical sheets dataset*](https://huggingface.co/datasets/AgentPublic/service-public).
