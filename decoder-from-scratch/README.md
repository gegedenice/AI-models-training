# Pré-entraîner un petit modèle de langage (SLM) *from scratch* — guide pas à pas

> Objectif : comprendre **chaque ligne** d'un pré-entraînement de type GPT‑2, des données brutes jusqu'à la génération de texte, puis **regarder à l'intérieur du modèle** pendant l'inférence.

## Les notebooks de ce dossier

| Notebook | Contenu | Matériel |
|---|---|---|
| [`00-gpt2-tinystories-en.ipynb`](./00-gpt2-tinystories-en.ipynb) | Version d'origine, conservée telle quelle avec ses résultats : anglais, TinyStories, tokenizer GPT‑2, ~30 M de paramètres. | GPU |
| [`01-gpt2-lecarnet.ipynb`](./01-gpt2-lecarnet.ipynb) | **Notebook de référence du dépôt** : même architecture, en français (LeCarnet), tokenizer BPE entraîné sur le corpus, corrections du §11, et une section complète d'inspection (probabilités du prochain token, hidden states, logit lens, attention, espace latent). | CPU (par défaut) ou GPU |
| [`02-llama-service-public.ipynb`](./02-llama-service-public.ipynb) | Architecture dense moderne de type Llama (RMSNorm, RoPE, SwiGLU, GQA, KV-cache), pré-entraînée sur un **domaine spécialisé** : les fiches pratiques Service-Public.fr. | CPU (par défaut) ou GPU |
| [`03-nanochat-fr.ipynb`](./03-nanochat-fr.ipynb) | Les scripts de [nanochat](https://github.com/karpathy/nanochat) (Karpathy) pilotés depuis un notebook pour pré-entraîner un *base model* **français généraliste** sur FineWeb‑2 : tokenizer, architecture moderne (QK-norm, ReLU², *value embeddings*…), optimiseur Muon, métrique bits par octet. | CPU ou GPU (profil calibré pour un NVIDIA A2) |

Les sections 0 à 11 décortiquent le code du notebook 00 (l'architecture est **identique** dans le notebook 01). La [section 12](#12-le-notebook-01--en-français-corrigé-et-instrumenté) décrit ce qui change dans le notebook 01 et explique les outils d'inspection. La [section 13](#13-le-notebook-02--un-llama-spécialisé-sur-service-publicfr) présente l'architecture Llama du notebook 02, et la [section 14](#14-le-notebook-03--nanochat-en-français) le notebook 03 (nanochat).

---

## Sommaire

0. [Vue d'ensemble : que fait-on exactement ?](#0-vue-densemble--que-fait-on-exactement-)
1. [Les données : TinyStories](#1-les-données--tinystories)
2. [La tokenisation : du texte aux entiers](#2-la-tokenisation--du-texte-aux-entiers)
3. [Fabriquer des batchs entrée → cible](#3-fabriquer-des-batchs-entrée--cible)
4. [L'architecture, brique par brique](#4-larchitecture-brique-par-brique)
   - 4.1 [`LayerNorm`](#41-layernorm--remettre-les-valeurs-à-léchelle)
   - 4.2 [`CausalSelfAttention`](#42-causalselfattention--faire-communiquer-les-tokens)
   - 4.3 [`MLP`](#43-mlp--faire-réfléchir-chaque-token-individuellement)
   - 4.4 [`Block`](#44-block--assembler-attention--mlp-avec-des-connexions-résiduelles)
   - 4.5 [`GPTConfig` et `GPT`](#45-gptconfig-et-gpt--le-modèle-complet)
5. [La configuration choisie et le nombre de paramètres](#5-la-configuration-choisie-et-le-nombre-de-paramètres)
6. [La fonction de perte](#6-la-fonction-de-perte--prédire-le-token-suivant)
7. [La configuration d'entraînement](#7-la-configuration-dentraînement)
8. [La boucle d'entraînement](#8-la-boucle-dentraînement)
9. [Lire les courbes de perte](#9-lire-les-courbes-de-perte)
10. [Générer du texte (inférence)](#10-générer-du-texte-inférence)
11. [Points d'attention et pistes d'amélioration](#11-points-dattention-et-pistes-damélioration)
12. [Le notebook 01 : en français, corrigé et instrumenté](#12-le-notebook-01--en-français-corrigé-et-instrumenté)
    - 12.1 [Données et tokenizer](#121-données-et-tokenizer)
    - 12.2 [Profils CPU / GPU](#122-profils-cpu--gpu)
    - 12.3 [Corrections apportées](#123-corrections-apportées)
    - 12.4 [Regarder dans le modèle : hidden states et espace latent](#124-regarder-dans-le-modèle--hidden-states-et-espace-latent)
13. [Le notebook 02 : un Llama spécialisé sur Service-Public.fr](#13-le-notebook-02--un-llama-spécialisé-sur-service-publicfr)
    - 13.1 [Pourquoi un corpus de domaine ?](#131-pourquoi-un-corpus-de-domaine-)
    - 13.2 [Préparer le corpus](#132-préparer-le-corpus)
    - 13.3 [Les six changements d'architecture](#133-les-six-changements-darchitecture)
    - 13.4 [Ce qui change dans l'inspection](#134-ce-qui-change-dans-linspection)
14. [Le notebook 03 : nanochat en français](#14-le-notebook-03--nanochat-en-français)
    - 14.1 [Pourquoi nanochat, et pourquoi ce n'est plus GPT‑2](#141-pourquoi-nanochat-et-pourquoi-ce-nest-plus-gpt2)
    - 14.2 [Brancher un corpus français sans modifier nanochat](#142-brancher-un-corpus-français-sans-modifier-nanochat)
    - 14.3 [Ce que l'architecture ajoute](#143-ce-que-larchitecture-ajoute)
    - 14.4 [Entraînement : Muon, planning WSD, bits par octet](#144-entraînement--muon-planning-wsd-bits-par-octet)
    - 14.5 [Profils et durées](#145-profils-et-durées)
15. [Glossaire](#15-glossaire)
16. [Et ensuite ? Situer ce notebook parmi les autres familles de modèles](#16-et-ensuite--situer-ce-notebook-parmi-les-autres-familles-de-modèles)

---

## 0. Vue d'ensemble : que fait-on exactement ?

Un modèle de langage **décodeur** (famille GPT) apprend une seule chose :

> **étant donné une suite de tokens, prédire le token suivant.**

Tout le reste (écrire une histoire, répondre à une question…) découle de cette tâche répétée en boucle. Le *pré-entraînement* consiste à faire cette prédiction des millions de fois sur un grand corpus de texte, en ajustant les poids du réseau à chaque erreur.

Le pipeline du notebook :

```
 Texte brut (TinyStories)
        │  Étape 1 : chargement HF datasets
        ▼
 Tokenisation BPE GPT-2 (tiktoken)          "Once upon a time" → [7454, 2402, 257, 640]
        │  Étape 2 : écriture dans train.bin / validation.bin
        ▼
 Batchs (x, y) décalés d'un token          x = [7454, 2402, 257]   y = [2402, 257, 640]
        │  Étape 3 : get_batch()
        ▼
 Modèle GPT (embeddings → 6 blocs Transformer → tête de prédiction)
        │  Étape 4 : architecture
        ▼
 Perte d'entropie croisée  ── rétropropagation ──►  mise à jour des poids (AdamW)
        │  Étapes 5 à 8 : boucle d'entraînement
        ▼
 Génération auto-régressive : on prédit un token, on l'ajoute, on recommence
        Étape 10 : inférence
```

Le code est largement inspiré de [nanoGPT](https://github.com/karpathy/nanoGPT) d'Andrej Karpathy, simplifié.

---

## 1. Les données : TinyStories

```python
from datasets import load_dataset
ds = load_dataset("roneneldan/TinyStories")
```

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) est un corpus **synthétique** d'environ 2,1 millions d'histoires courtes (train) + 22 000 (validation), générées par GPT‑3.5/GPT‑4 avec un vocabulaire d'enfant de 3‑4 ans.

**Pourquoi ce choix ?** Parce que le langage y est simple et répétitif : un tout petit modèle peut y apprendre une grammaire correcte et une cohérence narrative minimale en quelques heures de GPU. Sur du texte « adulte » (Wikipedia, web), le même modèle produirait une bouillie beaucoup moins lisible. C'est l'idée centrale de l'article *TinyStories* (Eldan & Li, 2023) : **réduire la complexité des données permet d'étudier les modèles de langage à petite échelle**.

---

## 2. La tokenisation : du texte aux entiers

Un réseau de neurones ne manipule que des nombres. On découpe donc le texte en **tokens** (morceaux de mots) et on remplace chaque token par son identifiant dans un vocabulaire.

```python
enc = tiktoken.get_encoding("gpt2")

def process(example):
    ids = enc.encode_ordinary(example['text'])
    return {'ids': ids, 'len': len(ids)}
```

- **`tiktoken` / encodage `gpt2`** : le tokenizer BPE (*Byte Pair Encoding*) d'origine de GPT‑2, avec un vocabulaire de **50 257 tokens**. On ne l'entraîne pas : on réutilise celui d'OpenAI.
- **`encode_ordinary`** : encode le texte sans interpréter les tokens spéciaux (comme `<|endoftext|>`).
- **BPE en une phrase** : on part des octets, puis on fusionne itérativement les paires les plus fréquentes. Les mots courants deviennent un seul token (`" time"`), les mots rares sont découpés en plusieurs sous-mots.

### Stockage sur disque avec `np.memmap`

```python
dtype = np.uint16   # 50 256 < 2^16 = 65 536 → chaque id tient sur 2 octets
arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
```

Toutes les histoires tokenisées sont **concaténées bout à bout** dans un seul grand tableau d'entiers, écrit dans `train.bin` et `validation.bin`.

- `uint16` divise par 4 la place occupée par rapport à `int64`.
- `memmap` (*memory-mapped file*) permet de lire le fichier comme un tableau NumPy **sans le charger entièrement en RAM** : seules les portions lues sont chargées.
- L'écriture se fait par **1 024 shards** pour aller plus vite qu'exemple par exemple.

> 💡 Les histoires sont collées sans séparateur (`encode_ordinary` n'ajoute pas `<|endoftext|>`). Le modèle voit donc parfois la fin d'une histoire enchaîner sur le début d'une autre — on le remarque dans les générations (« …loved playing with his toys.Once upon… »).

---

## 3. Fabriquer des batchs entrée → cible

```python
def get_batch(split):
    data = np.memmap('train.bin' if split == 'train' else 'validation.bin', dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    ...
```

C'est **le cœur de l'apprentissage auto-supervisé** : aucune annotation humaine, la cible est le texte lui‑même **décalé d'un cran**.

1. On tire `batch_size` (32) positions aléatoires `i` dans le corpus.
2. `x` = les `block_size` (128) tokens à partir de `i`.
3. `y` = les 128 tokens à partir de `i+1`.

Exemple avec `block_size = 4` :

| position | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| `x` | Once | upon | a | time |
| `y` | upon | a | time | there |

Une seule séquence fournit en fait **128 exemples d'entraînement** en parallèle : « après *Once*, prédire *upon* », « après *Once upon*, prédire *a* », etc. C'est le masque causal de l'attention (§4.2) qui garantit que la position `t` ne « triche » pas en regardant les positions suivantes.

Détails techniques :
- `.astype(np.int64)` : PyTorch attend des indices `long` pour `nn.Embedding`.
- `pin_memory()` + `non_blocking=True` : sur GPU, rend la copie CPU → GPU asynchrone (petit gain de vitesse).
- Le `memmap` est recréé à chaque appel pour éviter une fuite mémoire connue.

---

## 4. L'architecture, brique par brique

Vue d'ensemble du modèle et **des formes des tenseurs** (B = taille du batch, T = longueur de séquence, C = `n_embd` = 384, V = taille du vocabulaire = 50 257) :

```
idx  (B, T)  entiers
  │
  ├─ wte : Embedding(V, C)  ──► tok_emb (B, T, C)   "quel mot ?"
  ├─ wpe : Embedding(T_max, C) ► pos_emb (T, C)     "à quelle position ?"
  ▼
x = dropout(tok_emb + pos_emb)        (B, T, C)
  │
  ▼  ┌──────────────── Block × n_layer (6) ────────────────┐
     │  x = x + Attention( LayerNorm(x) )   ← communication │
     │  x = x + MLP( LayerNorm(x) )         ← calcul        │
     └──────────────────────────────────────────────────────┘
  ▼
x = LayerNorm final (ln_f)            (B, T, C)
  │
  ▼
lm_head : Linear(C, V)  ──► logits (B, T, V)   un score par mot du vocabulaire
```

Les classes du notebook s'emboîtent ainsi :

```
GPT
├── transformer.wte          (Embedding des tokens)
├── transformer.wpe          (Embedding des positions)
├── transformer.drop         (Dropout)
├── transformer.h  = [Block, Block, …]   ← n_layer fois
│     └── Block
│         ├── ln1  : LayerNorm
│         ├── attn : CausalSelfAttention
│         ├── ln2  : LayerNorm
│         └── mlp  : MLP
├── transformer.ln_f         (LayerNorm final)
└── lm_head                  (Linear → vocabulaire, poids partagés avec wte)
```

### 4.1 `LayerNorm` : remettre les valeurs à l'échelle

```python
class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)
```

**Rôle** : pour chaque token, on prend son vecteur de 384 valeurs et on le **normalise** (moyenne 0, variance 1), puis on applique une échelle `weight` (γ) et un décalage `bias` (β) appris :

$$
\text{LN}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta
$$

**Pourquoi ?** Au fil des couches, les activations peuvent exploser ou s'effondrer, ce qui rend l'apprentissage instable. La normalisation garde les valeurs dans une plage raisonnable.

**Pourquoi réécrire la classe alors que `nn.LayerNorm` existe ?** Uniquement pour pouvoir **désactiver le biais** (`bias=False`), option qui n'existait pas dans les anciennes versions de PyTorch. Ici `bias=True`, donc c'est équivalent à `nn.LayerNorm(384)`.

> 📌 Contrairement à la *BatchNorm* (vision), la *LayerNorm* normalise **chaque token indépendamment** sur sa dimension de features, pas sur le batch. Elle se comporte donc pareil à l'entraînement et à l'inférence.

### 4.2 `CausalSelfAttention` : faire communiquer les tokens

C'est la pièce maîtresse du Transformer : **le seul endroit où les tokens échangent de l'information entre eux**.

#### L'intuition : requêtes, clés, valeurs

Chaque token produit trois vecteurs :
- **Query (q)** — « qu'est-ce que je cherche ? »
- **Key (k)** — « qu'est-ce que je contiens / à quoi je réponds ? »
- **Value (v)** — « quelle information je transmets si on me choisit ? »

Le token à la position `t` compare sa *query* aux *keys* de tous les tokens précédents (produit scalaire = similarité). Ces scores, passés dans un softmax, donnent des **poids d'attention** qui servent à faire une **moyenne pondérée des values**.

$$
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + \text{masque}\right) V
$$

Exemple : dans « *The dragon grabbed the lion. Then **it*** … », le token *it* peut apprendre à porter une forte attention sur *dragon*.

#### Le code, ligne par ligne

```python
self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
```
Une **seule** couche linéaire calcule q, k et v d'un coup (384 → 3×384 = 1 152), plus efficace que trois couches séparées.

```python
B, T, C = x.size()
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)       # 3 tenseurs (B, T, 384)
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # (B, 6, T, 64)
```
**Multi-têtes** : les 384 dimensions sont découpées en `n_head = 6` têtes de **64 dimensions** chacune. Chaque tête calcule sa propre attention indépendamment, ce qui permet au modèle de suivre plusieurs types de relations en parallèle (syntaxe, coréférence, proximité…). Le `transpose(1, 2)` place l'axe des têtes avant l'axe du temps pour que les calculs se fassent tête par tête.

```python
if self.flash:
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=None,
            dropout_p=self.attn_dropout.p if self.training else 0.0, is_causal=True)
```
Version rapide : PyTorch ≥ 2.0 fournit un noyau optimisé (*FlashAttention*) qui fait tout le calcul en une fois. `is_causal=True` applique le masque causal.

```python
else:
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))   # (B, 6, T, T)
    att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
    att = F.softmax(att, dim=-1)
    att = self.attn_dropout(att)
    y = att @ v                                                         # (B, 6, T, 64)
```
Version « à la main », **très instructive** — c'est exactement la formule ci-dessus :

1. `q @ kᵀ` : matrice T×T des similarités entre chaque paire de tokens.
2. `/ √64` : sans cette division, les produits scalaires deviennent grands, le softmax sature (une seule valeur ≈ 1) et les gradients s'annulent.
3. **Masque causal** : `self.bias` (mal nommé, c'est le masque !) est une matrice triangulaire inférieure de 1 créée par `torch.tril`. Les cases « futures » reçoivent `-inf`, qui devient **0 après softmax** :

   ```
           Once upon  a  time        (clés)
   Once  [  1    0    0    0  ]
   upon  [  1    1    0    0  ]
   a     [  1    1    1    0  ]
   time  [  1    1    1    1  ]
   (requêtes)
   ```
   Le token *a* peut regarder *Once*, *upon* et lui-même, jamais *time*. **C'est ce qui fait de GPT un modèle *causal* / *décodeur*** — et c'est la différence majeure avec un encodeur type BERT (voir §13).
4. `softmax` : chaque ligne devient une distribution de probabilités (somme = 1).
5. `att @ v` : moyenne pondérée des *values*.

```python
y = y.transpose(1, 2).contiguous().view(B, T, C)   # on recolle les 6 têtes → (B, T, 384)
y = self.resid_dropout(self.c_proj(y))             # projection de sortie 384 → 384
```
On concatène les sorties des 6 têtes, puis une projection linéaire `c_proj` les mélange.

### 4.3 `MLP` : faire « réfléchir » chaque token individuellement

```python
class MLP(nn.Module):
    def __init__(self, config):
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd)   # 384 → 1536
        self.gelu   = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)   # 1536 → 384
        self.dropout = nn.Dropout(config.dropout)
    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))
```

Après l'attention (où les tokens ont **échangé** de l'information), le MLP (aussi appelé *feed-forward network*, FFN) **traite chaque token séparément**, avec les mêmes poids pour toutes les positions.

- **Expansion ×4** (384 → 1 536) puis **compression** (1 536 → 384) : on projette dans un espace plus grand où il est plus facile de séparer/combiner des caractéristiques, puis on revient à la dimension du flux résiduel.
- **GELU** : la non-linéarité. Sans elle, empiler des couches linéaires reviendrait à une seule couche linéaire. GELU est une version « douce » de ReLU.
- On considère souvent que c'est dans les MLP que le modèle **stocke une grande partie de ses « connaissances »** (associations factuelles, motifs fréquents). Ils représentent ici ~2/3 des paramètres de chaque bloc.

> Formule mnémotechnique de Karpathy : **l'attention, c'est la communication ; le MLP, c'est le calcul.**

### 4.4 `Block` : assembler attention + MLP avec des connexions résiduelles

```python
class Block(nn.Module):
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
```

Deux idées essentielles en trois lignes :

**1. Les connexions résiduelles (`x = x + …`)**
Chaque sous-couche ne remplace pas `x`, elle **ajoute une correction**. On peut imaginer un « flux résiduel » (*residual stream*) qui traverse tout le réseau et dans lequel chaque couche lit et écrit. Avantages :
- le gradient circule directement de la sortie vers l'entrée (autoroute du gradient), ce qui permet d'empiler beaucoup de couches ;
- au début de l'entraînement, chaque bloc est proche de l'identité, donc le réseau est stable.

**2. La pré-normalisation (*Pre-LN*)**
La `LayerNorm` est appliquée **avant** l'attention et le MLP, à l'intérieur de la branche (`attn(ln1(x))`), et non après l'addition comme dans le Transformer original de 2017 (*Post-LN*). C'est le choix de GPT‑2 : l'entraînement est nettement plus stable, et il faut alors une `LayerNorm` finale (`ln_f`) en sortie de la pile.

```
        x ─────────────┬──────────────────────►(+)──► x'
                       │                        ▲
                       └─► LayerNorm ─► Attn ───┘
       x' ─────────────┬──────────────────────►(+)──► x''
                       │                        ▲
                       └─► LayerNorm ─► MLP ────┘
```

Un bloc **conserve la forme** `(B, T, C)` : on peut donc en empiler autant qu'on veut. Le « deep » de *deep learning*, c'est `n_layer`.

### 4.5 `GPTConfig` et `GPT` : le modèle complet

#### La configuration

```python
@dataclass
class GPTConfig:
    block_size: int     # longueur max du contexte (fenêtre de contexte)
    vocab_size: int     # taille du vocabulaire du tokenizer
    n_layer: int        # nombre de blocs Transformer empilés (profondeur)
    n_head: int         # nombre de têtes d'attention par bloc
    n_embd: int         # dimension des vecteurs (largeur du modèle)
    dropout: float = 0.0
    bias: bool = True   # biais dans les Linear et LayerNorm
```

Une `dataclass` regroupe tous les hyperparamètres d'**architecture**. Changer ces 5 nombres suffit à passer d'un jouet à GPT‑2 complet :

| Modèle | `n_layer` | `n_head` | `n_embd` | `block_size` | Paramètres |
|---|---|---|---|---|---|
| **Ce notebook** | 6 | 6 | 384 | 128 | ~30 M |
| GPT‑2 small | 12 | 12 | 768 | 1 024 | 124 M |
| GPT‑2 medium | 24 | 16 | 1 024 | 1 024 | 350 M |
| GPT‑2 large | 36 | 20 | 1 280 | 1 024 | 774 M |
| GPT‑2 XL | 48 | 25 | 1 600 | 1 024 | 1,5 Md |

Contrainte : `n_embd` doit être divisible par `n_head` (d'où l'`assert` dans l'attention). Ici 384 / 6 = 64 dimensions par tête, comme dans GPT‑2.

#### Le constructeur

```python
self.transformer = nn.ModuleDict(dict(
    wte=nn.Embedding(config.vocab_size, config.n_embd),   # word token embedding
    wpe=nn.Embedding(config.block_size, config.n_embd),   # word position embedding
    drop=nn.Dropout(config.dropout),
    h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
    ln_f=LayerNorm(config.n_embd, config.bias),
))
self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
```

- **`wte`** : une table de 50 257 lignes × 384 colonnes. Le token n° 7454 est remplacé par la ligne 7454. Ces vecteurs sont **appris** : des mots proches en sens finissent avec des vecteurs proches.
- **`wpe`** : l'attention est par nature insensible à l'ordre (c'est une moyenne pondérée). Il faut donc **injecter la position** : chaque position 0…127 a son propre vecteur appris, **additionné** à celui du token. (Les modèles récents utilisent plutôt RoPE, voir §11.)
- **`h`** : la pile de blocs.
- **`lm_head`** (*language modeling head*) : projette chaque vecteur final de 384 dimensions vers 50 257 scores, un par mot du vocabulaire.

#### Le partage de poids (*weight tying*)

```python
self.transformer.wte.weight = self.lm_head.weight
```

La matrice d'entrée (token → vecteur) et celle de sortie (vecteur → scores de tokens) sont **la même matrice**. Intuition : si deux mots ont un sens proche, ils doivent avoir des vecteurs proches **et** des probabilités proches en sortie. Gain : ~19,3 M de paramètres économisés (ici, **les 2/3 du modèle** !) et souvent une meilleure généralisation.

#### L'initialisation des poids

```python
def _init_weights(self, module):
    if isinstance(module, nn.Linear):   nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.Embedding): nn.init.normal_(module.weight, mean=0.0, std=0.02)

for pn, p in self.named_parameters():
    if pn.endswith('c_proj.weight'):
        nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
```

- Tous les poids sont tirés selon une loi normale de petit écart-type (0,02), comme dans GPT‑2.
- **Astuce** : les couches `c_proj` (celles qui **écrivent dans le flux résiduel**, en sortie d'attention et de MLP) sont initialisées encore plus petites, divisées par √(2 × n_layer). Il y a 2 × n_layer additions dans le flux résiduel ; sans cette correction, la variance du flux grossirait avec la profondeur.

#### Le `forward`

```python
def forward(self, idx, targets=None):
    pos = torch.arange(0, t, dtype=torch.long, device=device)   # [0, 1, …, T-1]
    tok_emb = self.transformer.wte(idx)        # (B, T, C)
    pos_emb = self.transformer.wpe(pos)        # (T, C) — diffusé (broadcast) sur B
    x = self.transformer.drop(tok_emb + pos_emb)
    for block in self.transformer.h:
        x = block(x)
    x = self.transformer.ln_f(x)

    if targets is not None:                     # ENTRAÎNEMENT
        logits = self.lm_head(x)                # (B, T, V) : une prédiction par position
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss
    else:                                       # INFÉRENCE
        logits = self.lm_head(x[:, [-1], :])    # (B, 1, V) : seule la dernière position compte
        return logits, None
```

Deux modes :
- **Entraînement** : on calcule les logits pour **toutes** les positions et la perte contre les cibles.
- **Inférence** : on ne calcule les logits que pour la **dernière** position (la seule dont on a besoin pour prédire le token suivant). Le `[-1]` entre crochets conserve la dimension temporelle → forme `(B, 1, V)`.

---

## 5. La configuration choisie et le nombre de paramètres

```python
config = GPTConfig(vocab_size=50257, block_size=128, n_layer=6, n_head=6,
                   n_embd=384, dropout=0.1, bias=True)
model = GPT(config)
```

Comptons les paramètres à la main (excellent exercice pour vérifier qu'on a compris l'architecture) :

| Composant | Calcul | Paramètres |
|---|---|---|
| `wte` (= `lm_head`, partagés) | 50 257 × 384 | 19 298 688 |
| `wpe` | 128 × 384 | 49 152 |
| **Par bloc :** | | |
| ‣ `ln1` + `ln2` | 2 × (384 + 384) | 1 536 |
| ‣ `attn.c_attn` | 384 × 1 152 + 1 152 | 443 520 |
| ‣ `attn.c_proj` | 384 × 384 + 384 | 147 840 |
| ‣ `mlp.c_fc` | 384 × 1 536 + 1 536 | 591 360 |
| ‣ `mlp.c_proj` | 1 536 × 384 + 384 | 590 208 |
| ‣ **total d'un bloc** | | **1 774 464** |
| 6 blocs | 6 × 1 774 464 | 10 646 784 |
| `ln_f` | 384 + 384 | 768 |
| **Total** | | **≈ 30,0 M** |

À retenir :
- **~64 % des paramètres sont dans la table d'embedding** : avec un vocabulaire de 50 k tokens et un modèle étroit, c'est le vocabulaire qui « coûte » le plus. (L'introduction du notebook vise 50‑60 M ; sans le *weight tying* on serait à ~49 M.)
- Dans un bloc, le MLP pèse 2× plus que l'attention.
- Règle approximative pour un bloc : **12 × n_embd²** paramètres.

Vérification en une ligne :
```python
sum(p.numel() for p in model.parameters())   # ≈ 29 995 392 (les poids partagés ne sont comptés qu'une fois)
```

Signification des autres choix :
- **`block_size=128`** : le modèle ne voit jamais plus de 128 tokens à la fois. Suffisant pour une histoire courte, mais c'est sa « mémoire » maximale.
- **`dropout=0.1`** : à l'entraînement, 10 % des activations sont mises à zéro aléatoirement (régularisation contre le sur-apprentissage). Désactivé automatiquement en mode `eval()`.

---

## 6. La fonction de perte : prédire le token suivant

La perte est calculée dans `GPT.forward` par **l'entropie croisée** (*cross-entropy*) :

$$
\mathcal{L} = -\frac{1}{B \cdot T}\sum_{b,t} \log p_\theta\left(y_{b,t} \mid x_{b,\le t}\right)
$$

En clair : pour chaque position, on regarde la probabilité que le modèle attribuait au **vrai** token suivant, et on pénalise selon `-log(proba)`. Proba = 1 → perte 0 ; proba ≈ 0 → perte énorme.

Le `.view(-1, …)` aplatit les dimensions batch et temps : `(B, T, V)` → `(B·T, V)`, car `F.cross_entropy` attend une liste de prédictions.

**Repères pour interpréter la valeur** :
- Modèle qui répond au hasard uniforme : perte = ln(50 257) ≈ **10,8**. C'est à peu près là que démarre l'entraînement (9,4 au pas 500).
- `exp(perte)` = **perplexité** ≈ « le modèle hésite entre combien de tokens ? ». Perte finale ≈ 2,39 → perplexité ≈ 11 : le modèle hésite en moyenne entre une dizaine de tokens au lieu de 50 257.

La fonction `estimate_loss` (Step 5 du notebook) **n'entraîne rien** : elle mesure la perte moyenne sur `eval_iters` batchs de train et de validation, en mode `model.eval()` (dropout coupé) et `torch.inference_mode()` (pas de calcul de gradient), pour avoir une estimation moins bruitée qu'un seul batch.

---

## 7. La configuration d'entraînement

```python
learning_rate = 1e-4
max_iters = 20000
warmup_steps = 1000
min_lr = 5e-4
eval_iters = 500
batch_size = 32
block_size = 128
gradient_accumulation_steps = 32
```

### Taille de batch effective et accumulation de gradient

Un GPU de Colab ne peut pas forcément traiter un gros batch d'un coup. L'**accumulation de gradient** consiste à faire plusieurs passes avant/arrière (*micro-batchs*) en **additionnant les gradients**, puis à faire **une seule** mise à jour des poids :

- taille d'un micro-batch : 32 séquences × 128 tokens = 4 096 tokens ;
- batch effectif : 32 × 32 = **1 024 séquences ≈ 131 000 tokens par mise à jour** ;
- d'où la division `loss = loss / gradient_accumulation_steps`, pour que la somme des gradients soit une moyenne.

### L'optimiseur AdamW

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                              betas=(0.9, 0.95), weight_decay=0.1, eps=1e-9)
```

- **Adam** adapte le pas d'apprentissage à chaque paramètre à partir de moyennes mobiles du gradient (`beta1 = 0.9`) et de son carré (`beta2 = 0.95`). `beta2 = 0.95` (au lieu de 0.999 par défaut) rend l'optimiseur plus réactif — c'est le réglage standard des LLM.
- **W = weight decay découplé** : à chaque pas, les poids sont légèrement ramenés vers 0 (`0.1`), une régularisation qui évite des poids trop grands.

### Le planning du taux d'apprentissage (*learning rate schedule*)

```python
scheduler_warmup = LinearLR(optimizer, total_iters=warmup_steps)
scheduler_decay  = CosineAnnealingLR(optimizer, T_max=max_iters - warmup_steps, eta_min=min_lr)
scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_decay], milestones=[warmup_steps])
```

Schéma classique des LLM :
1. **Warmup linéaire** : on part d'un LR très faible qu'on monte progressivement. Au début, les poids sont aléatoires et les gradients chaotiques ; un grand pas pourrait tout déstabiliser.
2. **Décroissance cosinus** : le LR suit une demi-cosinusoïde jusqu'à `min_lr`, pour affiner en fin d'entraînement.

> ⚠️ Ici `min_lr = 5e-4` est **plus grand** que `learning_rate = 1e-4` : la « décroissance » cosinus devient donc une **croissance** de 1e-4 à 5e-4 — on le voit dans les logs (`The current learning rate` passe de 0.00010 à 0.00050). Voir §11.

### Précision mixte (*mixed precision*)

```python
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
```

- Par défaut les calculs se font en `float32` (4 octets). Sur GPU, **`autocast`** exécute automatiquement les opérations qui le supportent (multiplications de matrices…) en 16 bits : ~2× plus rapide et moins de mémoire.
- **`bfloat16`** garde la même plage de valeurs que `float32` (moins de précision) : pas de risque de dépassement.
- **`float16`** a une plage réduite : de petits gradients peuvent s'arrondir à 0 (*underflow*). Le **`GradScaler`** multiplie la perte par un grand facteur avant la rétropropagation, puis divise les gradients d'autant avant la mise à jour. Il n'est activé qu'en `float16`.

### Divers

- `torch.set_default_device(device)` : les tenseurs créés sans précision de device iront sur le GPU.
- `torch.manual_seed(42)` : reproductibilité.

---

## 8. La boucle d'entraînement

```python
for epoch in tqdm(range(max_iters)):
    # (a) évaluation périodique + sauvegarde du meilleur modèle
    if epoch % eval_iters == 0 and epoch != 0:
        losses = estimate_loss(model)
        ...
        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            torch.save(model.state_dict(), best_model_params_path)

    # (b) un micro-batch
    X, y = get_batch("train")
    with ctx:
        logits, loss = model(X, y)                      # passe avant
        loss = loss / gradient_accumulation_steps
        scaler.scale(loss).backward()                   # passe arrière : les gradients s'ACCUMULENT

    # (c) mise à jour des poids tous les 32 micro-batchs
    if ((epoch + 1) % gradient_accumulation_steps == 0) or (epoch + 1 == max_iters):
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)           # remise à zéro pour le prochain cycle
    scheduler.step()
```

Le cycle fondamental de tout entraînement de réseau de neurones :

| Étape | Code | Ce qui se passe |
|---|---|---|
| Passe avant | `model(X, y)` | calcul des prédictions et de la perte |
| Passe arrière | `.backward()` | calcul de ∂perte/∂poids pour chaque paramètre (rétropropagation) |
| Écrêtage | `clip_grad_norm_(…, 0.5)` | si la norme globale du gradient dépasse 0.5, on la ramène à 0.5 → évite les « explosions » |
| Mise à jour | `scaler.step(optimizer)` | AdamW modifie les poids |
| Remise à zéro | `zero_grad()` | sinon les gradients continueraient de s'additionner |
| Planning | `scheduler.step()` | ajuste le learning rate |

Remarques :
- Le mot `epoch` est trompeur : il s'agit d'une **itération** (un micro-batch), pas d'un passage complet sur le dataset. 20 000 itérations × 4 096 tokens ≈ **82 M de tokens vus**, alors que TinyStories en contient plusieurs centaines de millions : le modèle ne voit qu'**une fraction** du corpus.
- Avec l'accumulation sur 32 micro-batchs, il n'y a en réalité que 20 000 / 32 = **625 mises à jour des poids**.
- On sauvegarde le modèle qui a la **meilleure perte de validation** (*checkpointing*), pas forcément le dernier.

---

## 9. Lire les courbes de perte

Extrait des logs :

| Itération | Train loss | Val loss |
|---|---|---|
| 500 | 9,40 | 9,40 |
| 2 000 | 6,64 | 6,64 |
| 5 000 | 4,27 | 4,28 |
| 10 000 | 3,17 | 3,18 |
| 15 000 | 2,68 | 2,68 |
| 19 500 | 2,39 | 2,39 |

Lecture :
- **La perte baisse encore à la fin** : le modèle n'a pas convergé, plus d'itérations l'amélioreraient.
- **Train et validation sont quasi identiques** : **aucun sur-apprentissage**. Normal, puisque le modèle ne voit qu'une fraction des données et presque jamais deux fois la même séquence. En pré-entraînement, l'écart train/val est souvent négligeable ; c'est en fine-tuning sur petit dataset qu'il faut surveiller.

> Le libellé de l'axe x du graphique (« Every 100 epochs ») devrait être « toutes les 500 itérations » (`eval_iters = 500`).

---

## 10. Générer du texte (inférence)

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
    for _ in range(max_new_tokens):
        idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
        logits, _ = self(idx_cond)
        logits = logits[:, -1, :] / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
```

La **génération auto-régressive** : le modèle ne sait produire **qu'un token à la fois**.

1. On tronque le contexte aux 128 derniers tokens (`block_size`) — le modèle n'a pas d'embedding de position au-delà.
2. Passe avant → scores (logits) pour le prochain token.
3. **Température** : on divise les logits par `T`.
   - `T < 1` → distribution plus « pointue », texte plus sûr mais répétitif ;
   - `T > 1` → plus plat, texte plus créatif mais plus incohérent.
4. **Top‑k** (optionnel) : on ne garde que les `k` tokens les plus probables, les autres sont mis à `-inf` → évite de tirer des tokens absurdes de la « longue traîne ».
5. **Échantillonnage** (`torch.multinomial`) : on **tire au sort** selon les probabilités (et non le plus probable systématiquement, ce qui serait le *greedy decoding*). D'où des résultats différents à chaque exécution.
6. On ajoute le token tiré à la séquence et on recommence.

Utilisation :
```python
model.load_state_dict(torch.load("best_model_params.pt", map_location=device))
context = torch.tensor(enc.encode_ordinary("Once upon a time there was a pumpkin.")).unsqueeze(0)
y = model.generate(context, 200)        # 200 nouveaux tokens
print(enc.decode(y.squeeze().tolist()))
```

`unsqueeze(0)` ajoute la dimension batch (B = 1).

**Ce qu'on observe** : la grammaire locale est plutôt correcte, le style « conte pour enfants » est acquis, des personnages apparaissent (Lily, Fluffy, le dragon)… mais la **cohérence à long terme** est faible (les personnages changent, la logique se perd). C'est attendu pour ~30 M de paramètres, 625 mises à jour et un contexte de 128 tokens.

> 💡 En inférence, il est préférable d'appeler `model.eval()` avant `generate` pour désactiver le dropout. Le notebook ne le fait pas : le modèle rechargé est en mode `train()`, avec 10 % de dropout actif pendant la génération.

---

## 11. Points d'attention et pistes d'amélioration

Le notebook 00 fonctionne, mais quelques détails méritent d'être connus — ce sont d'excellents exercices. **Ils sont tous corrigés dans le notebook 01** (voir §12.3).

| Constat | Effet | Piste |
|---|---|---|
| `min_lr (5e-4) > learning_rate (1e-4)` | le LR **augmente** au lieu de décroître | p. ex. `learning_rate = 6e-4`, `min_lr = 6e-5` |
| `scheduler.step()` appelé à **chaque micro-batch** (et avant le 1er `optimizer.step()`) | le planning avance 32× plus vite que les mises à jour réelles ; le warmup ne couvre que ~31 vraies mises à jour ; avertissement PyTorch dans les logs | appeler `scheduler.step()` dans le bloc `if` de mise à jour, et exprimer `warmup_steps`/`max_iters` en nombre de mises à jour |
| Pas de `model.eval()` avant la génération | dropout actif pendant l'inférence | ajouter `model.eval()` |
| Pas de token `<|endoftext|>` entre les histoires | le modèle enchaîne parfois deux histoires | `enc.encode_ordinary(text) + [enc.eot_token]` |
| `torch.cuda.amp.GradScaler` | API dépréciée (warning) | `torch.amp.GradScaler('cuda', …)` |
| Dans `CausalSelfAttention`, le masque s'appelle `self.bias` | confusion avec les biais des couches | le renommer `mask` (hérité de nanoGPT) |
| Le *weight decay* s'applique à tous les paramètres | les LayerNorm et biais sont aussi « rétrécis » | ne décayer que les matrices 2D (comme `configure_optimizers` de nanoGPT) |
| 20 000 itérations ≈ 82 M tokens | sous-entraîné (perte encore en baisse) | plus d'itérations, ou `torch.compile(model)` pour accélérer |

**Ce qui a changé dans les LLM modernes** (Llama, Mistral, Qwen…) par rapport à cette architecture GPT‑2 de 2019 — utile pour de futurs notebooks :

| GPT‑2 (ce notebook) | Architectures récentes |
|---|---|
| `LayerNorm` | `RMSNorm` (plus simple : pas de centrage ni de biais) |
| Embeddings de position appris (`wpe`) | **RoPE** (rotation des q/k selon la position), qui extrapole mieux |
| MLP + GELU | **SwiGLU** (MLP à porte) |
| Attention multi-têtes classique | **GQA** (*Grouped-Query Attention*) : les têtes partagent k/v → cache plus petit en inférence |
| Biais partout | pas de biais |
| Pas de cache | **KV-cache** en génération (on ne recalcule pas les k/v des tokens déjà vus) |

---

## 12. Le notebook 01 : en français, corrigé et instrumenté

Le notebook [`01-gpt2-lecarnet.ipynb`](./01-gpt2-lecarnet.ipynb) garde **exactement la même architecture** (sections 4 et 5) et la même logique d'entraînement. Il change les données, le tokenizer et les hyperparamètres, corrige les points du §11, et ajoute une étape 10 pour observer le modèle de l'intérieur.

### 12.1 Données et tokenizer

- **Corpus** : [LeCarnet](https://huggingface.co/datasets/MaxLSB/LeCarnet), 2 M d'histoires pour enfants **générées nativement en français** (par Mistral Large) selon la méthode de TinyStories, plus 20 000 histoires de validation. Alternative : la partie `fra` de `CausalNLP/multilingual_tinystories_data_2` (TinyStories traduit).
- **Tokenizer** : au lieu de réutiliser celui de GPT‑2, appris sur un corpus anglais, on entraîne un **BPE au niveau des octets** (même algorithme que GPT‑2) sur LeCarnet avec la bibliothèque `tokenizers`, avec un vocabulaire de **8 192** tokens. Deux bénéfices :
  1. les mots français sont découpés en moins de morceaux, donc la fenêtre de contexte contient plus de texte ;
  2. la table d'embedding passe de 50 257 × C à 8 192 × C : les paramètres vont aux blocs Transformer plutôt qu'à des tokens anglais inutiles.
- Un token spécial **`<|endoftext|>`** est ajouté à la fin de chaque histoire. Le modèle apprend où une histoire se termine, et `generate` s'arrête quand il le produit.

### 12.2 Profils CPU / GPU

Tous les hyperparamètres sont regroupés dans un dictionnaire `PROFILES` et le profil est choisi automatiquement selon le matériel :

| | `cpu` | `gpu` |
|---|---|---|
| Données | 100 000 histoires (un seul fichier parquet téléchargé) | 2 M d'histoires |
| Architecture | 4 couches, 4 têtes, `n_embd` = 256, contexte 128 | 6 couches, 6 têtes, `n_embd` = 384, contexte 256 |
| Paramètres | ≈ 5,3 M | ≈ 13,9 M |
| Batch effectif | 32 × 128 = 4 096 tokens | 64 × 256 × 4 = 65 536 tokens |
| Steps | 2 000 (≈ 8 M tokens) | 5 000 (≈ 330 M tokens) |
| Durée indicative | 15‑30 min | ~1 h 10 (GPU Colab, mesuré) |

Le profil CPU ne vise pas la qualité : il sert à **tout parcourir et tout inspecter** sans GPU. Les générations sont déjà en français correct localement, mais les histoires restent peu cohérentes.

### 12.3 Corrections apportées

| Point du §11 | Correction dans le notebook 01 |
|---|---|
| `min_lr` > `learning_rate` | `min_lr = learning_rate / 10` |
| `scheduler.step()` à chaque micro-batch | le planning est une fonction `get_lr(step)` du **numéro de mise à jour**, tracée avant l'entraînement |
| boucle `for epoch` sur les micro-batchs | boucle sur les *steps* (mises à jour), avec une boucle interne d'accumulation de gradient |
| pas de `model.eval()` en inférence | `model.eval()` après le rechargement du checkpoint |
| pas de séparateur entre histoires | `<|endoftext|>` en fin d'histoire |
| `torch.cuda.amp.GradScaler` déprécié | `torch.amp.GradScaler(device_type)` |
| écrêtage de gradients encore multipliés par le facteur du `GradScaler` (fp16) | `scaler.unscale_(optimizer)` avant `clip_grad_norm_` |
| masque nommé `bias` | renommé `mask` (et non sauvegardé dans le `state_dict`) |
| weight decay sur tous les paramètres | deux groupes : matrices avec decay, biais et LayerNorm sans |
| seuls les poids sont sauvegardés | le checkpoint contient poids **+ configuration + chemin du tokenizer**, pour le recharger dans les notebooks suivants |

On vérifie aussi, avant l'entraînement, que la perte du modèle non entraîné vaut bien ≈ ln(vocab_size) (§6).

### 12.4 Regarder dans le modèle : hidden states et espace latent

Pendant l'inférence, un modèle de langage transforme une suite de tokens en une distribution de probabilités. Entre les deux, tout est observable :

```
 tokens ─► wte+wpe ─► h₀ ─► Block 1 ─► h₁ ─► … ─► h_L ─► ln_f ─► lm_head ─► logits ─► softmax ─► probabilités
             │         └──────────── hidden states ───────────┘                          │
     espace latent                cartes d'attention                       distribution du prochain token
```

**Vocabulaire :**
- **Logits** : le vecteur de sortie, un score par token du vocabulaire (forme `(B, 1, V)` en inférence, puisque seule la dernière position est calculée). Le softmax le transforme en probabilités qui somment à 1.
- **Hidden state** (état caché) : le vecteur de dimension `n_embd` qui représente un token à une couche donnée. $h_0$ = embedding de token + embedding de position ; $h_l$ = sortie du bloc *l*. C'est le **flux résiduel** du §4.4 : chaque bloc y lit, puis y **ajoute** sa contribution.
- **Espace latent** : l'espace vectoriel (ici à 256 ou 384 dimensions) où vivent ces représentations. On ne l'a jamais défini explicitement : il émerge de l'entraînement, et des tokens ou contextes proches en sens y occupent des positions proches.

**Les outils de l'étape 10 du notebook :**

| § notebook | Outil | Ce qu'on apprend |
|---|---|---|
| 10.1 | `next_token_table` : top‑k des probabilités, logits, proba cumulée, **entropie** ; effet de la **température** ; distribution complète en log‑log | le modèle ne prédit pas *un* mot mais une distribution ; l'entropie (en bits) mesure son hésitation ; la « longue traîne » montre pourquoi on utilise top‑k |
| 10.2 | `generate_verbose` : `generate` pas à pas | à chaque étape, le token tiré, sa probabilité, son rang et les alternatives : le modèle ne choisit pas toujours le plus probable (échantillonnage) |
| 10.3 | `get_hidden_states` (via des **hooks** PyTorch) | forme `(n_layer+1, T, n_embd)` ; la norme du flux résiduel grandit couche après couche ; certaines couches transforment plus que d'autres |
| 10.4 | **Logit lens** : appliquer `ln_f` + `lm_head` à chaque hidden state | la prédiction se construit progressivement : les premières couches « recopient » le token courant, les suivantes prédisent le suivant |
| 10.5 | **Cartes d'attention** (drapeau `save_attn`) | le triangle causal ; des têtes « token précédent », des têtes qui se concentrent sur le premier token (*attention sink*), des liens entre un pronom et son référent |
| 10.6 | Voisins cosinus et **PCA** des embeddings `wte` | l'espace latent des tokens : animaux, couleurs, prénoms, lieux forment des groupes (d'autant plus nets que l'entraînement est long) |
| 10.7 | Même mot (« glace ») dans plusieurs contextes | les embeddings sont **statiques**, les hidden states deviennent **contextuels** couche après couche |

**Les hooks en deux lignes.** Un *forward hook* est une fonction que PyTorch appelle automatiquement à la sortie d'un module. Il permet d'espionner n'importe quelle couche de n'importe quel modèle (y compris ceux de Hugging Face) sans toucher à son code :

```python
handle = model.transformer.h[2].register_forward_hook(lambda module, inp, out: saved.append(out))
model(idx); handle.remove()   # toujours retirer le hook après usage
```

Pour l'attention, c'est un peu différent : la version optimisée (`scaled_dot_product_attention`) ne renvoie pas les poids d'attention. Le drapeau `save_attn` force donc le calcul explicite du §4.2, qui conserve la matrice `softmax(QKᵀ/√d)`.

> Ces outils serviront dans tous les notebooks suivants : comparer les hidden states d'un modèle GPT‑2 et d'un modèle Llama, ceux d'un encodeur bidirectionnel, ou ceux d'un modèle avant et après fine-tuning.

---

## 13. Le notebook 02 : un Llama spécialisé sur Service-Public.fr

Le notebook [`02-llama-service-public.ipynb`](./02-llama-service-public.ipynb) garde le **squelette** du notebook 01 (flux résiduel, pré-normalisation, pile de blocs, tête de sortie liée aux embeddings, même boucle d'entraînement) et remplace les briques par celles des modèles récents (Llama 2/3, Mistral, Qwen, SmolLM…).

### 13.1 Pourquoi un corpus de domaine ?

À l'échelle de ce dépôt (5 à 30 M de paramètres, quelques dizaines de millions de tokens), un corpus web généraliste comme FineWeb‑2 donnerait un modèle qui maîtrise la syntaxe locale mais dont les textes partent dans toutes les directions. Un corpus de **domaine**, au style homogène, est beaucoup plus « apprenable » : c'est la leçon de TinyStories, appliquée à un vrai usage.

Les grands modèles spécialisés suivent une autre recette : **pré-entraînement généraliste**, puis **pré-entraînement continu** sur le domaine, puis **SFT**. Le dépôt reproduira ce parcours : le notebook 03 (nanochat) produira un modèle généraliste, et `decoder-finetuning/` le spécialisera puis l'alignera.

Le corpus choisi : [`AgentPublic/service-public`](https://huggingface.co/datasets/AgentPublic/service-public) (licence Etalab 2.0), ~36 000 extraits de fiches pratiques Service-Public.fr, avec leur thème et leur public. AgentPublic publie aussi des corpus de questions d'usagers sur le même domaine, utiles pour le futur SFT.

> Le modèle obtenu imite le **style** des fiches ; il n'a aucune fiabilité sur le **fond** (montants, délais, articles de loi). C'est un excellent support pour parler d'hallucination.

### 13.2 Préparer le corpus

Trois étapes de préparation, typiques d'un vrai pipeline de pré-entraînement :

1. **Lecture sélective** : le fichier Parquet (~200 Mo) contient surtout des vecteurs d'embedding pré-calculés. Parquet stocke les données par colonnes : `pd.read_parquet(..., columns=[...])` ne lit que les colonnes de texte.
2. **Reconstitution des documents** : les extraits ont été découpés sans chevauchement pour la recherche sémantique ; on les recolle par fiche (`doc_id`, dans l'ordre de `chunk_index`), précédés du titre et du chapeau. Le modèle apprend ainsi la structure complète d'une fiche.
3. **Nettoyage** : l'extraction HTML a collé des intertitres au texte qui suit (« …justificativesLe dossier… ») ; deux expressions régulières réinsèrent un saut de ligne ou une espace.

Deux points de méthode :
- la séparation entraînement/validation se fait **par document**, pas par extrait, pour éviter qu'une même fiche se retrouve des deux côtés (**fuite de données**) ;
- le corpus est petit : le profil GPU le parcourt **plusieurs fois** (époques). On surveille alors l'écart entre perte d'entraînement et perte de validation, signe de **mémorisation**. Le checkpoint retenu est celui de la meilleure perte de validation.

Le tokenizer BPE (8 192 tokens) est entraîné sur ce corpus : les mots du domaine (` préfecture`, ` justificatif`…) deviennent des tokens uniques. Deux tokens spéciaux sont **réservés** pour le futur SFT (`<|user|>`, `<|assistant|>`).

### 13.3 Les six changements d'architecture

| | GPT‑2 (notebook 01) | Llama (notebook 02) | Pourquoi |
|---|---|---|---|
| **Normalisation** | `LayerNorm` : centrer, réduire, γ et β | **RMSNorm** : diviser par la moyenne quadratique, γ seulement | contrôler l'échelle suffit ; une statistique au lieu de deux, moitié moins de paramètres |
| **Position** | vecteur appris `wpe` ajouté à l'entrée | **RoPE** : rotation de $q$ et $k$ dans chaque couche d'attention | le score $q_m \cdot k_n$ ne dépend que de la distance $m - n$ ; extensible à des contextes plus longs |
| **MLP** | `c_proj(GELU(c_fc(x)))`, largeur 4C | **SwiGLU** : `w2(SiLU(w1 x) ⊙ w3 x)`, largeur ≈ 8/3 C | à paramètres égaux, meilleure perte ; la porte module le contenu dimension par dimension |
| **Attention** | MHA : une paire K/V par tête | **GQA** : `n_kv_head` < `n_head`, K/V partagées par groupes | divise la taille du KV-cache par `n_head / n_kv_head` |
| **Biais** | partout | **aucun** | apportent peu une fois les normalisations en place |
| **Génération** | recalcul complet du contexte à chaque token | **KV-cache** : on ne traite que le nouveau token | génération beaucoup plus rapide, résultat identique |

Chaque brique est accompagnée dans le notebook d'une **vérification chiffrée** :
- RMSNorm vs LayerNorm sur un même vecteur, et identité avec `F.rms_norm` de PyTorch ;
- RoPE : la rotation conserve la norme, et le score entre une requête et une clé est **identique** pour les paires de positions (5, 2), (15, 12) et (60, 57), qui sont toutes à distance 3 ;
- SwiGLU : même nombre de paramètres qu'un MLP GELU grâce à la largeur 8/3 C ;
- GQA : paramètres d'attention et taille du cache pour MHA / GQA / MQA ;
- KV-cache : les logits avec et sans cache coïncident (écart ~1e‑7), puis mesure de l'accélération, croissante avec la longueur générée (×3 à ×4 sur 250 tokens en test CPU), et calcul de la taille du cache pour Llama 3 8B et 70B.

**RoPE en une image.** Chaque vecteur $q$ ou $k$ (de dimension `head_dim`) est vu comme `head_dim / 2` aiguilles d'horloge. À la position $m$, l'aiguille $i$ a tourné de $m \cdot \theta_i$, avec $\theta_i = 10000^{-2i/d}$ : les premières aiguilles tournent vite (sensibles aux tokens voisins), les dernières lentement (sensibles aux longues distances). Comparer deux vecteurs tournés revient à comparer l'**écart** de leurs rotations, d'où la dépendance à la seule distance relative.

**Le KV-cache en une image.**

```
sans cache, étape n :  [t1 t2 … t(n-1)]  → passe avant sur n-1 tokens → K, V recalculés pour tous
avec cache, étape n :  [t(n-1)]          → passe avant sur 1 token   → K, V ajoutés au cache
                                            la requête de t(n-1) regarde K, V de tout le cache
```

Avec le cache, il y a moins de requêtes que de clés : le masque causal devient rectangulaire (`tril(diagonal = T_k - T)`). Quand le cache atteint `block_size`, le notebook repart de la seconde moitié du contexte ; c'est légitime avec RoPE, qui ne dépend que des positions relatives.

### 13.4 Ce qui change dans l'inspection

Les outils du notebook 01 sont repris (distribution du prochain token, hidden states, logit lens, attention, voisins et PCA des embeddings), avec deux différences :
- **le hidden state de la couche 0 ne contient aucune position** (pas de `wpe`) : deux occurrences d'un même token y sont identiques, et ne se distinguent qu'après la première attention ;
- **les cartes d'attention sont regroupées par groupe GQA** : les têtes d'une même ligne partagent leurs clés et leurs valeurs mais ont des requêtes différentes.

Un nouvel outil apparaît : l'**espace latent des documents**. On représente chaque fiche par la moyenne des hidden states de sa dernière couche (*mean pooling*), puis on projette ces vecteurs par PCA en les colorant par thème (une information que le modèle n'a jamais vue). C'est le principe des modèles d'embeddings utilisés en RAG, qui sont eux spécifiquement entraînés pour cette tâche, souvent avec un encodeur.

---

## 14. Le notebook 03 : nanochat en français

### 14.1 Pourquoi nanochat, et pourquoi ce n'est plus GPT‑2

[nanochat](https://github.com/karpathy/nanochat) est le successeur de nanoGPT (dont dérive le notebook 00) : une chaîne complète, de l'entraînement du tokenizer jusqu'à une interface de chat, en quelques milliers de lignes. Son objectif de référence est de **dépasser GPT‑2** (le *speedrun* « GPT‑2 pour moins de 100 $ »), et sa classe de modèle s'appelle toujours `GPT`. Mais l'architecture **n'est plus celle de GPT‑2** : elle a absorbé RoPE, RMSNorm, QK-norm et toutes les astuces trouvées par la communauté dans le *speedrun* [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). Elle est même plus moderne que le Llama du notebook 02.

La chaîne complète de nanochat est : `tok_train` (tokenizer) → `base_train` (pré-entraînement) → `chat_sft` (SFT) → `chat_rl` (RL) → `chat_web` (interface). Le notebook 03 n'utilise que les deux premières étapes, avec du **français généraliste** à la place des données anglaises. Les étapes suivantes viendront dans `decoder-finetuning/`.

Changement de posture par rapport aux notebooks 01 et 02 : on ne réécrit pas le modèle, on **pilote les scripts** (`python -m scripts.base_train …`) comme dans un vrai projet, en lisant leur code et leurs journaux. Le dépôt nanochat est cloné à un commit fixé pour que le notebook reste reproductible.

### 14.2 Brancher un corpus français sans modifier nanochat

Le *dataloader* de nanochat lit tous les fichiers `*.parquet` du dossier `$NANOCHAT_BASE_DIR/base_data_climbmix/`, colonne `text`, et réserve le **dernier** (ordre alphabétique) à la validation. Le notebook :

1. lit [FineWeb‑2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `fra_Latn` **en flux** (`streaming=True`) : les fichiers sources font ~5 Go chacun, on s'arrête au nombre de documents voulu ;
2. écrit des *shards* `shard_00000.parquet`, `shard_00001.parquet`… (par groupes de 1 024 lignes) ;
3. écrit la validation, tirée du split `test` de FineWeb‑2, dans `shard_99999.parquet`, qui est bien le dernier.

Le tokenizer (`tok_train`) est un BPE au niveau des octets, entraîné en Rust (`rustbpe`) et utilisé via `tiktoken`, avec un pré-découpage par expression régulière « à la GPT‑4 » et des tokens spéciaux réservés pour le chat (`<|bos|>`, `<|user_start|>`, `<|assistant_start|>`…).

### 14.3 Ce que l'architecture ajoute

| | GPT‑2 (01) | Llama (02) | nanochat (03) |
|---|---|---|---|
| Normalisation | LayerNorm | RMSNorm (γ appris) | RMSNorm **sans paramètre**, aussi après l'embedding |
| Position | `wpe` appris | RoPE (base 10⁴) | RoPE (base 10⁵) |
| Attention | MHA | GQA | MHA (GQA possible) + **QK-norm** + fenêtres glissantes optionnelles |
| MLP | GELU ×4 | SwiGLU ×8/3 | **ReLU²** ×4 |
| Entrée / sortie | liées | liées | **non liées** |
| Logits | bruts | bruts | **softcap** `15·tanh(z/15)` |
| Optimiseur | AdamW | AdamW | **Muon** + AdamW |

Plus quelques mécanismes très légers en paramètres :

| Mécanisme | Ce qu'il fait | Intuition |
|---|---|---|
| `resid_lambdas`, `x0_lambdas` | avant le bloc *i* : `x = λ_resid[i]·x + λ_x0[i]·x0` | chaque couche peut relire l'embedding d'entrée et doser le flux résiduel |
| *value embeddings* | une couche sur deux ajoute aux valeurs *v* un second embedding du token, modulé par une porte | l'identité du token reste disponible dans les couches profondes |
| *smear* | ajoute à chaque position une part (apprise) de l'embedding du token précédent | une information de bigramme quasi gratuite |
| *backout* | soustrait, avant la tête de sortie, une fraction du flux résiduel du milieu du réseau | retire des informations utiles en cours de route mais parasites pour la prédiction finale |
| projections de sortie initialisées à zéro | chaque bloc commence par être l'identité | entraînement plus stable au départ |

Conséquence visible dans le décompte : sur un petit modèle, **la majorité des paramètres sont des tables** (embeddings d'entrée, de sortie, *value embeddings*). nanochat distingue donc les paramètres « de calcul » (matrices des blocs + tête de sortie) pour ses lois d'échelle.

### 14.4 Entraînement : Muon, planning WSD, bits par octet

- **Muon** (matrices des blocs) : momentum puis **orthogonalisation** de la mise à jour par itérations de Newton-Schulz, pour que toutes les directions de la matrice soient modifiées de façon équilibrée. Les embeddings et les scalaires restent sous AdamW, avec chacun leur taux d'apprentissage.
- **Planning WSD** (*warmup, stable, decay*) : montée courte, plateau, puis descente linéaire sur les 65 % finaux. Contrairement au cosinus, on peut décider de prolonger l'entraînement tant qu'on est sur le plateau.
- **Mise à l'échelle automatique** : la profondeur (`--depth`) fixe la largeur (`64 × depth`) ; les taux d'apprentissage et le *weight decay* sont ajustés à partir d'un modèle de référence (idée de μP), ce qui évite de les rechercher à chaque taille.
- **Durée** : par défaut 12 tokens par paramètre « de calcul » (`--target-param-data-ratio`). Le notebook fixe plutôt `--num-iterations` pour maîtriser le temps : ses modèles sont volontairement sous-entraînés.
- **Dataloader *best-fit*** : chaque ligne du batch commence par `<|bos|>` et y range des documents entiers ; un document n'est coupé que si aucun ne rentre plus.
- **Bits par octet (bpb)** : perte totale divisée par le nombre d'octets de texte et par ln 2. Indépendante du tokenizer, elle permet de comparer des modèles qui ne découpent pas le texte de la même façon (ce que la perte par token ne permet pas).

Les évaluations intégrées en anglais (*CORE metric*, échantillons « The capital of France is ») sont désactivées ; le notebook génère ses propres exemples en français.

### 14.5 Profils et durées

| Profil | Profondeur / largeur | Paramètres (dont « de calcul ») | Contexte | Batch | Itérations | Tokens vus | Vocabulaire | Durée indicative |
|---|---|---|---|---|---|---|---|---|
| `cpu` | 4 / 256 | 11,5 M (5,3 M) | 256 | 8 192 | 1 500 | 12 M | 8 192 | ~30‑60 min |
| `gpu` (A2) | 6 / 384 | 73,5 M (23,2 M) | 1 024 | 65 536 | 3 000 | 197 M | 32 768 | ~2‑3 h |

Sur l'A2, `device_batch_size = 8` laisse de la marge si une partie des 16 Go est occupée par un autre processus ; en cas de `CUDA out of memory`, la diviser par 2 (l'accumulation de gradient compense). L'A2 ne figure pas dans la table de puissance de crête de nanochat, d'où une MFU affichée à 0 %.

L'inspection reprend les outils des notebooks précédents (distribution du prochain token, où l'on voit l'effet du *softcap* sur les logits ; logit lens ; voisins et PCA des embeddings) et en ajoute deux propres à nanochat : la lecture des **scalaires appris** (`resid_lambdas`, `x0_lambdas`, *smear*, *backout*) et la comparaison des **deux espaces d'embeddings** (entrée `wte` et sortie `lm_head`), possible parce qu'ils ne sont pas liés.

---

## 15. Glossaire

| Terme | Définition |
|---|---|
| **Token** | unité de texte (mot, sous-mot, caractère) manipulée par le modèle, représentée par un entier. |
| **Embedding** | vecteur de nombres appris représentant un token (ou une position). |
| **Logits** | scores bruts (non normalisés) en sortie du modèle, un par token du vocabulaire ; le softmax les transforme en probabilités. |
| **Block size / fenêtre de contexte** | nombre maximal de tokens que le modèle peut voir à la fois. |
| **Attention causale** | attention où chaque token ne voit que les tokens précédents (masque triangulaire). |
| **Tête d'attention** | sous-espace dans lequel une attention indépendante est calculée ; plusieurs têtes = plusieurs « points de vue ». |
| **Flux résiduel** | le vecteur de chaque token qui traverse le réseau et auquel chaque sous-couche ajoute sa contribution. |
| **Pré-entraînement** | apprentissage auto-supervisé sur un grand corpus brut (prédire le token suivant). |
| **Entropie croisée** | perte mesurant `-log(probabilité du bon token)`. |
| **Perplexité** | `exp(perte)` ; nombre « effectif » de choix entre lesquels le modèle hésite. |
| **Accumulation de gradient** | sommer les gradients de plusieurs micro-batchs avant de mettre à jour les poids, pour simuler un gros batch. |
| **Warmup** | phase initiale où le learning rate augmente progressivement. |
| **Weight tying** | partage de la même matrice pour l'embedding d'entrée et la projection de sortie. |
| **Précision mixte** | calculs en 16 bits quand c'est possible, pour aller plus vite et économiser la mémoire. |
| **Auto-régressif** | qui génère un élément à la fois en se conditionnant sur les éléments déjà générés. |
| **Hidden state** | vecteur de dimension `n_embd` représentant un token à une couche donnée du modèle. |
| **Espace latent** | espace vectoriel appris dans lequel vivent embeddings et hidden states ; la proximité y a un sens. |
| **Entropie** | mesure (en bits) de l'incertitude d'une distribution ; 2^entropie ≈ nombre de choix équiprobables. |
| **Température** | diviseur des logits avant le softmax : < 1 rend la distribution plus pointue, > 1 plus plate. |
| **Hook** | fonction attachée à un module PyTorch, appelée automatiquement lors de la passe avant, pour en lire les sorties. |
| **Logit lens** | technique qui applique la tête de sortie aux hidden states intermédiaires pour voir la prédiction se former. |
| **RMSNorm** | normalisation qui divise par la moyenne quadratique, sans centrage ni biais. |
| **RoPE** | encodage de position par rotation des requêtes et des clés, qui rend l'attention dépendante des distances relatives. |
| **SwiGLU** | MLP à porte : `w2(SiLU(w1 x) ⊙ w3 x)`. |
| **GQA** | attention dont plusieurs têtes de requêtes partagent les mêmes clés et valeurs. |
| **KV-cache** | mémoire des clés et valeurs déjà calculées, pour ne traiter que le nouveau token à chaque étape de génération. |
| **Prefill** | première passe de génération, qui traite tout le prompt et remplit le KV-cache. |
| **Époque** | un passage complet sur le corpus d'entraînement. |
| **Tokenizer BPE** | tokenizer construit en fusionnant itérativement les paires de symboles les plus fréquentes d'un corpus. |
| **QK-norm** | normalisation des requêtes et des clés avant le produit scalaire de l'attention, pour stabiliser l'entraînement. |
| **ReLU²** | activation `relu(x)²`, utilisée dans le MLP de nanochat. |
| **Softcap** | plafonnement doux des logits : `c · tanh(z / c)`. |
| **Muon** | optimiseur pour matrices qui orthogonalise la mise à jour (momentum + Newton-Schulz). |
| **WSD** | planning du learning rate en trois temps : *warmup*, plateau (*stable*), descente (*decay*). |
| **Bits par octet (bpb)** | perte exprimée en bits par octet de texte, comparable entre tokenizers différents. |
| **Paramètres « de calcul »** | paramètres impliqués dans des multiplications de matrices (par opposition aux tables d'embeddings), utilisés pour les lois d'échelle. |

---

## 16. Et ensuite ? Situer ce notebook parmi les autres familles de modèles

Ce notebook est la **brique de référence** du dépôt : la plupart des autres exemples réutiliseront exactement les mêmes composants (`LayerNorm`, attention, `MLP`, `Block`) en changeant seulement quelques lignes.

| Famille | Exemple | Dossier | Ce qui change par rapport à ce notebook |
|---|---|---|---|
| **Décodeur (ce notebook)** | GPT, Llama | `decoder-from-scratch/` | masque **causal** ; objectif « token suivant » ; génération |
| **Encodeur** | BERT, RoBERTa | `encoder-from-scratch/` | **pas de masque causal** (chaque token voit toute la phrase) ; objectif *Masked Language Modeling* (deviner des tokens masqués) ; sert à la classification, NER, embeddings — pas à la génération |
| **Encodeur‑décodeur** | T5, BART, Transformer original | — | un encodeur bidirectionnel + un décodeur causal reliés par de la *cross-attention* ; traduction, résumé |
| **Fine-tuning** | SFT, LoRA | `decoder-finetuning/` | on part de poids pré-entraînés (comme le checkpoint du notebook 01) et on continue l'entraînement sur des données ciblées, souvent avec un LR plus faible ; la perte n'est souvent calculée que sur la réponse (`ignore_index=-1` sert à ça !) |
| **Décision / RL** | Decision Transformer | `systemone-models/` | la séquence n'est plus du texte mais des triplets (retour, état, action) ; même architecture causale, autre tokenisation |

**En une phrase** : passer de GPT à BERT, c'est essentiellement **retirer le masque causal** (`is_causal=False`) et **changer la façon de construire `y`** (tokens masqués au lieu du décalage d'un cran). Le reste — embeddings, blocs, LayerNorm, MLP, boucle d'entraînement — est le même.

---

### Références

- A. Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) et la vidéo *Let's build GPT: from scratch, in code, spelled out*.
- Vaswani et al., 2017, *Attention Is All You Need*.
- Radford et al., 2019, *Language Models are Unsupervised Multitask Learners* (GPT‑2).
- Eldan & Li, 2023, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*
- Loshchilov & Hutter, 2019, *Decoupled Weight Decay Regularization* (AdamW).
- MaxLSB, *LeCarnet* : [jeu de données](https://huggingface.co/datasets/MaxLSB/LeCarnet) d'histoires courtes en français.
- nostalgebraist, 2020, *interpreting GPT: the logit lens*.
- Touvron et al., 2023, *LLaMA: Open and Efficient Foundation Language Models*.
- Zhang & Sennrich, 2019, *Root Mean Square Layer Normalization*.
- Su et al., 2021, *RoFormer: Enhanced Transformer with Rotary Position Embedding*.
- Shazeer, 2020, *GLU Variants Improve Transformer*.
- Ainslie et al., 2023, *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*.
- A. Karpathy, [nanochat](https://github.com/karpathy/nanochat).
- K. Jordan et al., [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) et [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/).
- Penedo et al., 2025, *FineWeb2: One Pipeline to Scale Them All*, [jeu de données](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2).
- AgentPublic / DILA, [*Service-Public.fr practical sheets dataset*](https://huggingface.co/datasets/AgentPublic/service-public).
