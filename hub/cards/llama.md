---
license: apache-2.0
language:
- fr
datasets:
- AgentPublic/service-public
library_name: pytorch
pipeline_tag: text-generation
tags:
- llama
- from-scratch
- pedagogical
- service-public
---

# Llama miniature Service-Public (français)

Un petit modèle de langage d'architecture **Llama** ($n_params_m M de paramètres), **entraîné de zéro** sur les fiches pratiques de [service-public.fr](https://www.service-public.fr). Il continue un texte dans le style de ces fiches administratives.

C'est un modèle **pédagogique**, construit pas à pas dans le notebook [`decoder-from-scratch/02-llama-service-public.ipynb`]($github/blob/main/decoder-from-scratch/02-llama-service-public.ipynb) du dépôt [AI-models-training]($github). Chaque brique y est expliquée : RMSNorm, RoPE, SwiGLU, attention groupée (GQA), KV-cache. Il n'est pas fait pour un usage réel, et **ses textes ne sont pas des informations administratives fiables**.

*A small Llama-style model trained from scratch on French public-administration pages, for teaching purposes.*

## En bref

| | |
|---|---|
| Architecture | Llama (décodeur) : $n_layer couches, $n_head têtes de requête et $n_kv_head têtes clé/valeur (GQA), vecteurs de dimension $n_embd |
| Contexte | $block_size tokens |
| Vocabulaire | $vocab_size tokens, BPE au niveau des octets entraîné sur les fiches |
| Paramètres | $n_params_m M |
| Données | [AgentPublic/service-public](https://huggingface.co/datasets/AgentPublic/service-public) |
| Entraînement | $step mises à jour, perte de validation $val_loss (perplexité $val_ppl) |
| Format | **PyTorch** : poids en safetensors et code du modèle dans `run_llama.py` |

## Pourquoi pas la classe Llama de `transformers` ?

Le modèle a la même architecture que Llama, mais il a été écrit à la main dans le notebook. Une petite différence empêche de le charger tel quel avec `transformers` : la façon de grouper les coordonnées par paires pour la rotation RoPE (paires voisines ici, moitiés chez Hugging Face). On publie donc les poids avec **leur propre code**, qui tient dans un seul fichier.

## Essayer le modèle

### Avec le script `uv` (le plus simple)

[`run_llama.py`](./run_llama.py) contient le code du modèle et télécharge les poids. [uv](https://docs.astral.sh/uv/) installe lui-même les dépendances (PyTorch, safetensors, tokenizers).

```bash
uv run https://huggingface.co/$repo_id/resolve/main/run_llama.py --prompt "Carte d'identité"
```

Sur GPU : `--device cuda --dtype bf16` (GPU récent) ou `--dtype fp16` (GPU plus ancien).

Si le dépôt est privé, téléchargez d'abord le script, connectez-vous avec `hf auth login`, puis lancez `uv run run_llama.py`.

### Depuis Python

```python
from huggingface_hub import hf_hub_download
import importlib.util, torch

path = hf_hub_download("$repo_id", "run_llama.py")
spec = importlib.util.spec_from_file_location("run_llama", path)
run_llama = importlib.util.module_from_spec(spec); spec.loader.exec_module(run_llama)

model, tok = run_llama.load_model("$repo_id")
idx = torch.tensor([tok.encode("Carte d'identité").ids])
out = model.generate(idx, 150, temperature=0.8, top_k=50, eot_id=tok.token_to_id("<|endoftext|>"))
print(tok.decode(out[0].tolist(), skip_special_tokens=True))
```

## Fichiers

- `model.safetensors` : les poids, en FP32. *safetensors* est un format de fichier de poids PyTorch, sans le code exécutable que peut contenir un `.pt`.
- `config.json` : la configuration du modèle (nombre de couches, de têtes…).
- `tokenizer.json` : le tokenizer (bibliothèque `tokenizers`).
- `run_llama.py` : le code du modèle et un script de génération.
$pt_note

La publication a été vérifiée : le code de `run_llama.py`, chargé avec ces poids, donne les mêmes logits que le modèle du notebook (écart maximal $check_err).

## Limites

- Le modèle a vu peu de données et reste petit : il imite le **style** des fiches mais invente les faits (montants, délais, conditions).
- Il ne suit pas d'instructions : il **continue** un texte.

## Licence et données

- Modèle et code : Apache-2.0.
- Données : [Service-Public.fr](https://huggingface.co/datasets/AgentPublic/service-public), Licence Ouverte Etalab 2.0 (source : DILA, service-public.fr).

## Pour aller plus loin

- Le notebook d'entraînement et son guide : [`decoder-from-scratch/`]($github/tree/main/decoder-from-scratch).
- Le script qui a produit ce dépôt : [`hub/publish_pytorch.py`]($github/blob/main/hub/publish_pytorch.py).
