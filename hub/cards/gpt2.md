---
license: apache-2.0
language:
- fr
datasets:
- MaxLSB/LeCarnet
library_name: transformers
pipeline_tag: text-generation
tags:
- gpt2
- from-scratch
- pedagogical
- tiny-stories
- gguf
- onnx
---

# GPT-2 miniature LeCarnet (français)

Un tout petit modèle de langage de type **GPT-2** ($n_params_m M de paramètres), **entraîné de zéro** sur des histoires pour enfants en français. Il complète un début d'histoire avec des phrases simples.

C'est un modèle **pédagogique**, construit pas à pas dans le notebook [`decoder-from-scratch/01-gpt2-lecarnet.ipynb`]($github/blob/main/decoder-from-scratch/01-gpt2-lecarnet.ipynb) du dépôt [AI-models-training]($github) : chaque brique (tokenizer, attention, entraînement) y est expliquée. Il n'est pas fait pour un usage réel.

*A tiny GPT-2 trained from scratch on French children's stories, for teaching purposes.*

## En bref

| | |
|---|---|
| Architecture | GPT-2 (décodeur), $n_layer couches, $n_head têtes, vecteurs de dimension $n_embd |
| Contexte | $block_size tokens |
| Vocabulaire | $vocab_size tokens, BPE au niveau des octets entraîné sur LeCarnet |
| Paramètres | $n_params_m M |
| Données | [LeCarnet](https://huggingface.co/datasets/MaxLSB/LeCarnet) : 2 millions d'histoires courtes en français |
| Entraînement | $step mises à jour, perte de validation $val_loss (perplexité $val_ppl) |
| Format | GPT-2 standard de `transformers` : aucun code supplémentaire n'est nécessaire |

## Essayer le modèle

### Avec le script `uv` (le plus simple)

Le dépôt contient [`run_gpt2.py`](./run_gpt2.py), un script autonome : [uv](https://docs.astral.sh/uv/) installe lui-même ses dépendances.

```bash
uv run https://huggingface.co/$repo_id/resolve/main/run_gpt2.py --prompt "Il était une fois"
```

Si le dépôt est privé, téléchargez d'abord le script (bouton *download* de la page du fichier), connectez-vous avec `hf auth login`, puis lancez `uv run run_gpt2.py --prompt "Il était une fois"`.

Autres formats : `--format bf16 --device cuda`, `--format fp16 --device cuda`, `--format onnx`, `--format onnx-int8`.

### Avec `transformers`

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("$repo_id")
model = AutoModelForCausalLM.from_pretrained("$repo_id")          # FP32 ; subfolder="bf16" ou "fp16" pour les autres
ids = tok("Il était une fois", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=150, do_sample=True, temperature=0.8, top_k=50)
print(tok.decode(out[0], skip_special_tokens=True))
```

### Avec llama.cpp ou Ollama (fichiers GGUF)

```bash
llama-completion -m gguf/model-q8_0.gguf -p "Il était une fois" -n 150 -no-cnv
```

Pour Ollama, créer un fichier `Modelfile` contenant `FROM ./gguf/model-q8_0.gguf`, puis `ollama create gpt2-lecarnet -f Modelfile` et `ollama run gpt2-lecarnet "Il était une fois"`.
$gguf_note
## Les formats disponibles

Le même modèle est fourni dans plusieurs formats. Chaque ligne a été mesurée lors de la conversion : la **perplexité** sur des histoires de validation (plus elle est basse, mieux le modèle prédit le texte) et la **vitesse** de lecture sur CPU.

$formats_table

- **FP32** (racine du dépôt) : les poids d'origine, sur 32 bits. La référence.
- **BF16, FP16** (`bf16/`, `fp16/`) : 16 bits, deux fois plus légers. BF16 pour les GPU récents (Ampere et plus), FP16 pour les plus anciens. La perte de qualité est négligeable.
- **ONNX** (`onnx/`) : pour ONNX Runtime, sur CPU. La version INT8 stocke les poids sur 8 bits.
- **GGUF** (`gguf/`) : pour llama.cpp et Ollama. Q8_0 : 8 bits ; Q4_K_M : environ 4 bits (certaines matrices, dont la taille ne s'y prête pas, restent en précision supérieure).

Ce modèle est si petit qu'il tourne vite dans **tous** les formats, même sur un vieux CPU : la comparaison sert surtout à voir ce que coûte, en qualité, chaque réduction de précision.

La conversion a été vérifiée : le modèle `transformers` donne les mêmes logits que le modèle du notebook (écart maximal $check_err).

## Limites

- Le modèle a appris sur des histoires **synthétiques** pour enfants, au vocabulaire volontairement simple. Hors de ce registre, il produit du texte incohérent.
- Il ne suit pas d'instructions et ne répond pas à des questions : il **continue** un texte.
- Il peut inventer, se répéter ou perdre le fil au-delà de quelques phrases.

## Licence et données

- Modèle et code : Apache-2.0.
- Données : [LeCarnet](https://huggingface.co/datasets/MaxLSB/LeCarnet) (MaxLSB, jddqd), licence ODC-By, histoires générées par Mistral-Large-Instruct-2411.

## Pour aller plus loin

- Le notebook d'entraînement et son guide : [`decoder-from-scratch/`]($github/tree/main/decoder-from-scratch).
- Le script de conversion qui a produit ce dépôt : [`hub/convert.py`]($github/blob/main/hub/convert.py).
