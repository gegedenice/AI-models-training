# hub/ — publier les modèles sur Hugging Face

Ce dossier rassemble les outils qui transforment un modèle entraîné dans un notebook en **dépôt Hugging Face** complet : les poids dans plusieurs formats, une fiche de présentation (README) et un script pour lancer le modèle en local.

| Fichier | Rôle |
|---|---|
| [`convert.py`](convert.py) | modèles **standard** (GPT-2) : convertit le checkpoint au format `transformers`, en plusieurs formats (FP32, BF16, FP16, ONNX, GGUF), et le publie |
| [`publish_pytorch.py`](publish_pytorch.py) | modèles **maison** (Llama Service-Public, nanochat) : publie les poids au format PyTorch avec leur code |
| [`run_gpt2.py`](run_gpt2.py) | script `uv` pour faire écrire une histoire au GPT-2 LeCarnet publié |
| [`run_llama.py`](run_llama.py) | script `uv` qui contient le code du Llama Service-Public et le lance |
| [`run_nanochat.py`](run_nanochat.py) | script `uv` qui contient le code des modèles nanochat (inférence) et les lance : continuer un texte, répondre à une question, répondre à partir d'extraits |
| [`cards/`](cards/) | modèles des fiches README des dépôts Hugging Face |

| Modèle | Notebook | Dépôt Hugging Face | Format | État |
|---|---|---|---|---|
| GPT-2 LeCarnet | [decoder-from-scratch/01](../decoder-from-scratch/01-gpt2-lecarnet.ipynb) | [`Geraldine/gpt2-lecarnet-fr`](https://huggingface.co/Geraldine/gpt2-lecarnet-fr) | `transformers` (FP32, BF16, FP16) | ✅ |
| Llama Service-Public | [decoder-from-scratch/02](../decoder-from-scratch/02-llama-service-public.ipynb) | `Geraldine/llama-service-public-fr` | PyTorch | 🧪 |
| nanochat, modèle de base | [decoder-from-scratch/03](../decoder-from-scratch/03-nanochat-fr.ipynb) | `Geraldine/nanochat-fr-d6` | PyTorch | 🧪 |
| nanochat, pré-entraînement continu | [decoder-finetuning/01](../decoder-finetuning/01-nanochat-cpt-service-public.ipynb) | `Geraldine/nanochat-fr-d6-cpt-service-public` | PyTorch | 🧪 |
| nanochat, assistant (SFT) | [decoder-finetuning/02](../decoder-finetuning/02-nanochat-sft-service-public.ipynb) | `Geraldine/nanochat-fr-d6-sft-service-public` | PyTorch | 🧪 |
| nanochat, assistant avec contexte (RAG) | [decoder-finetuning/03](../decoder-finetuning/03-nanochat-sft-rag-service-public.ipynb) | `Geraldine/nanochat-fr-d6-rag-service-public` | PyTorch | 🧪 |
| BERT LeCarnet | [encoder-from-scratch/01](../encoder-from-scratch/01-bert-lecarnet.ipynb) | `Geraldine/bert-lecarnet-fr` | à décider | 🔜 |

Les dépôts sont créés **privés**. On les rend publics depuis leur page Hugging Face (*Settings → Change visibility*).

---

## 1. Petit topo sur les formats

Un modèle, c'est une grande liste de nombres (les poids). Le **format** dit sur combien de bits on écrit chaque nombre. Moins de bits, c'est un fichier plus léger et un calcul souvent plus rapide, mais un peu moins précis.

| Format | Bits par poids | À quoi ça sert | Sur quel matériel |
|---|---|---|---|
| **FP32** | 32 | la **référence** : on entraîne et on archive dans ce format | partout |
| **BF16** | 16 | l'exécution normale sur GPU récent : deux fois plus léger, presque sans perte | GPU NVIDIA Ampere et plus récents (A2, A100, RTX 30xx…), CPU récents |
| **FP16** | 16 | même usage, pour les GPU plus anciens qui ne connaissent pas BF16 | T4, V100, GPU Apple |
| **INT8** | 8 | accélérer sur **CPU**, ou réduire la mémoire | partout |
| **INT4** (GGUF Q4, GPTQ, AWQ) | ~4 | faire tenir un **gros** modèle sur un petit matériel (portable, Ollama) | CPU, GPU |
| **FP8** | 8 | servir de très gros modèles plus vite | GPU H100, RTX 40xx et plus récents uniquement |
| **FP4** (NVFP4, MXFP4) | 4 | idem, encore plus compact | GPU Blackwell (B200, RTX 50xx) uniquement |

**BF16 ou FP16 ?** Les deux utilisent 16 bits, mais ne les répartissent pas de la même façon. FP16 est plus précis sur les petits écarts, mais ne peut pas représenter de très grands ou très petits nombres (risque de débordement). BF16 garde la même étendue que FP32, au prix d'un peu de précision : c'est le format le plus sûr sur les GPU qui le connaissent.

**Quantifier**, c'est passer à 8 ou 4 bits. On ne se contente pas d'arrondir : les poids sont regroupés par petits blocs, et chaque bloc garde son propre facteur d'échelle. C'est ce qui limite la perte de qualité.

### Le conteneur : quel logiciel lit le fichier ?

| Conteneur | Lu par | Pour |
|---|---|---|
| **safetensors** | `transformers`, PyTorch | le standard Hugging Face, sur GPU ou CPU |
| **GGUF** | llama.cpp, Ollama, LM Studio | les ordinateurs personnels, les Mac, le CPU |
| **ONNX** | ONNX Runtime, transformers.js | le CPU, et l'exécution **dans le navigateur** |

### Ce qu'on publie, et pourquoi

Nos modèles sont **minuscules** (de 3 à environ 100 millions de paramètres, soit quelques dizaines de Mo en FP32). Ils tournent vite sur n'importe quel CPU : la quantification n'y sert pas à grand-chose en pratique. Elle garde un intérêt **pédagogique** : mesurer ce que l'on perd en passant de 32 à 4 bits. Chaque dépôt contient donc :

| Dossier du dépôt | Formats | Pourquoi |
|---|---|---|
| racine | safetensors **FP32** | l'original, la référence |
| `bf16/`, `fp16/` | safetensors **BF16**, **FP16** | GPU récent (BF16) ou plus ancien (FP16) |
| `onnx/` | ONNX **FP32** et **INT8** | CPU avec ONNX Runtime, navigateur |
| `gguf/` | GGUF **F16**, **Q8_0**, **Q4_K_M** | llama.cpp et Ollama (seulement pour les architectures que llama.cpp connaît) |

On **ne publie pas** de FP8 ni de FP4 : ils demandent des GPU haut de gamme très récents, et n'apportent rien à cette taille. Pas de GPTQ ni d'AWQ non plus : ces méthodes INT4 pour GPU demandent un calibrage sur des données, pour un gain nul sur des modèles aussi petits.

Le script mesure chaque format (taille, **perplexité** sur un texte de validation, vitesse sur CPU) et met le tableau dans la fiche du modèle. Exemple sur un GPT-2 miniature d'essai :

| Format | Taille | Perplexité |
|---|---|---|
| FP32 | 13,2 Mo | 5,08 |
| BF16 | 6,6 Mo | 5,09 |
| ONNX INT8 | 3,8 Mo | 5,09 |
| GGUF Q4_K_M | 2,3 Mo | 5,08 |

Diviser la taille par 4 à 6 ne change presque rien à la qualité.

### Nos architectures et les formats standard

`transformers`, llama.cpp et ONNX reconnaissent des architectures **connues**. Nos modèles sont écrits à la main, donc tout dépend du modèle :

| Modèle | Format `transformers` standard | GGUF |
|---|---|---|
| GPT-2 LeCarnet | **oui** : notre GPT est exactement GPT-2, on renomme simplement les poids | oui |
| Llama Service-Public | possible, après une réorganisation des poids de l'attention (notre RoPE n'apparie pas les dimensions dans le même ordre). Publié pour l'instant **en PyTorch**, avec son code | — |
| BERT LeCarnet | **non** : notre BERT normalise *avant* chaque couche, le BERT de Hugging Face *après*. Le dépôt contiendra le code du modèle | non |
| nanochat | **non** : architecture trop particulière. Publié **en PyTorch**, avec son code | non |

Pour un modèle « standard », le script vérifie que le modèle converti donne **les mêmes prédictions** (logits) que le modèle du notebook avant d'aller plus loin.

---

## 2. Convertir et publier

### Depuis le notebook (le plus simple)

La dernière étape de chaque notebook concerné s'appelle **« Publier le modèle sur Hugging Face »**. Elle installe les dépendances, compile llama.cpp pour les fichiers GGUF (une seule fois), demande le token avec `notebook_login()` puis lance `convert.py`.

> **Le token ne doit jamais être écrit dans un notebook ni dans un script.** Un notebook publié sur GitHub avec un token en clair permet à n'importe qui d'écrire dans vos dépôts. Utilisez `notebook_login()`, `hf auth login` ou la variable d'environnement `HF_TOKEN`. Le token doit avoir le droit d'écriture (*write*) : <https://huggingface.co/settings/tokens>.

### En ligne de commande

Depuis le dossier du notebook, avec [uv](https://docs.astral.sh/uv/) (le script déclare lui-même ses dépendances) :

```bash
uv run ../hub/convert.py gpt2 --ckpt ckpt_gpt2_lecarnet_gpu.pt --tokenizer tokenizer_lecarnet_8192.json --eval-file eval_publication.txt --out hf_export/gpt2-lecarnet-fr --llama-cpp ~/llama.cpp --push Geraldine/gpt2-lecarnet-fr
```

On peut aussi lancer le script **directement depuis GitHub**, sans cloner le dépôt (pratique sur Colab). Il faut alors l'URL **« raw »** du fichier, et non celle de sa page GitHub (`…/blob/main/…`), qui renvoie du HTML :

```bash
uv run https://raw.githubusercontent.com/gegedenice/AI-models-training/main/hub/convert.py gpt2 --ckpt ckpt_gpt2_lecarnet_gpu.pt --tokenizer tokenizer_lecarnet_8192.json --out hf_export/gpt2-lecarnet-fr --push Geraldine/gpt2-lecarnet-fr
```

Le script télécharge alors lui-même depuis GitHub la fiche et le script de lancement dont il a besoin.

| Option | Effet |
|---|---|
| `--eval-file` | texte de validation pour mesurer la perplexité de chaque format |
| `--llama-cpp` | dossier d'un clone compilé de llama.cpp, pour les fichiers GGUF |
| `--push REPO_ID` | publie le dossier sur le Hub (privé par défaut, `--public` sinon) |
| `--no-onnx`, `--no-gguf`, `--no-bench` | sautent une étape |

Sans `--push`, rien n'est envoyé : on peut inspecter le dossier `hf_export/` avant de publier.

Pour les fichiers GGUF, il faut une copie compilée de llama.cpp :

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
```

```bash
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DLLAMA_CURL=OFF && cmake --build ~/llama.cpp/build -j --target llama-quantize llama-perplexity llama-completion
```

---

### Les modèles maison : `publish_pytorch.py`

Pour le Llama et les modèles nanochat, on ne convertit pas : on publie **les poids tels quels, avec leur code**.
- `model.safetensors` : les poids. *safetensors* est un format de fichier de poids PyTorch, comme `.pt`, mais qui ne peut pas contenir de code exécutable. C'est le format recommandé sur Hugging Face, alors qu'un `.pt` est signalé comme potentiellement dangereux.
- `config.json` : la configuration du modèle.
- le tokenizer : `tokenizer.json` pour le Llama ; `tokenizer.tiktoken` (au format texte) pour nanochat, au lieu du `tokenizer.pkl` d'origine.
- `run_llama.py` ou `run_nanochat.py` : un script `uv` autonome qui **contient le code du modèle**. Pour nanochat, c'est une réécriture courte du code d'origine, limitée à la génération, avec KV cache, et sans dépendre de nanochat.
- la fiche `README.md`.

Avec `--with-pt`, le checkpoint `.pt` d'origine est publié en plus.

Avant d'écrire quoi que ce soit, le script **vérifie** que le code du script `uv`, rechargé depuis le dossier publié, redonne les mêmes logits que le modèle d'origine. Pour nanochat, la comparaison se fait avec le code de nanochat lui-même (`--nanochat-dir`), et avec ou sans KV cache.

La dernière étape des notebooks [decoder-from-scratch/02](../decoder-from-scratch/02-llama-service-public.ipynb), [03](../decoder-from-scratch/03-nanochat-fr.ipynb) et [decoder-finetuning/01 à 03](../decoder-finetuning/) lance ce script. En ligne de commande, depuis `decoder-from-scratch/` :

```bash
uv run ../hub/publish_pytorch.py llama --ckpt ckpt_llama_service_public_gpu.pt --tokenizer tokenizer_service_public_8192.json --out hf_export/llama-service-public-fr --push Geraldine/llama-service-public-fr
```

```bash
uv run ../hub/publish_pytorch.py nanochat --variant base --checkpoint-dir nanochat_runs/base_checkpoints/fr_d6 --tokenizer-dir nanochat_runs/tokenizer --nanochat-dir nanochat --out hf_export/nanochat-fr-d6 --push Geraldine/nanochat-fr-d6
```

`--variant` vaut `base`, `cpt`, `sft` ou `rag`. Il choisit la fiche et l'exemple d'utilisation. Les checkpoints nanochat sont dans `nanochat_runs/base_checkpoints/` (base `fr_d6`, CPT `fr_d6_sp_rejeu`) et `nanochat_runs/chatsft_checkpoints/` (SFT `fr_d6_sp_rejeu_sft`, RAG `fr_d6_sp_rejeu_sft_rag`). Le script prend le dernier step du dossier.

Ce script se lance aussi directement depuis GitHub, avec l'URL raw : `https://raw.githubusercontent.com/gegedenice/AI-models-training/main/hub/publish_pytorch.py`.

## 3. Lancer un modèle publié

Chaque dépôt contient son script `uv` (par exemple `run_gpt2.py`). `uv` installe les dépendances dans un environnement temporaire : il n'y a rien à préparer.

```bash
uv run run_gpt2.py --prompt "Il était une fois"
```

```bash
uv run run_gpt2.py --format bf16 --device cuda
```

```bash
uv run run_gpt2.py --format onnx-int8
```

```bash
uv run run_llama.py --prompt "Carte d'identité"
```

```bash
uv run run_nanochat.py --repo Geraldine/nanochat-fr-d6-sft-service-public --chat "Comment faire une demande de passeport ?"
```

Pour un dépôt privé, connectez-vous d'abord avec `hf auth login`. Les fichiers GGUF se lancent avec llama.cpp (`llama-completion -m gguf/model-q8_0.gguf -p "Il était une fois" -no-cnv`) ou Ollama (voir la fiche de chaque modèle).
