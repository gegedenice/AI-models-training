---
license: apache-2.0
language:
- fr
datasets:
$datasets
library_name: pytorch
pipeline_tag: text-generation
tags:
- nanochat
- from-scratch
- pedagogical
- $variant
---

# $title

Un petit modèle de langage français ($n_params_m M de paramètres), entraîné avec [nanochat](https://github.com/karpathy/nanochat) d'Andrej Karpathy : $summary

C'est un modèle **pédagogique**, produit par le notebook [`$notebook`]($github/blob/main/$notebook) du dépôt [AI-models-training]($github), où chaque étape est expliquée. Il n'est pas fait pour un usage réel, et **ses réponses ne sont pas des informations fiables**.

*A small French language model trained with nanochat, for teaching purposes.*

## En bref

| | |
|---|---|
| Architecture | GPT de nanochat : $n_layer couches, $n_head têtes de requête, $n_kv_head têtes clé/valeur, vecteurs de dimension $n_embd |
| Contexte | $sequence_len tokens (motif de fenêtres d'attention `$window_pattern`) |
| Vocabulaire | $vocab_size tokens (BPE entraîné par nanochat sur du français) |
| Paramètres | $n_params_m M |
| Données | $data |
| Entraînement | checkpoint du step $step ; bits par octet en validation : $val_bpb |
| Format | **PyTorch** : poids en safetensors et code du modèle dans `run_nanochat.py` |

## Pourquoi pas `transformers` ?

L'architecture de nanochat ne correspond à aucune classe de `transformers`. Elle ajoute des ingrédients récents à GPT :
- des *value embeddings* : un second embedding injecté dans l'attention ;
- un mélange avec le token précédent (*smear*) ;
- des fenêtres d'attention de tailles différentes selon les couches ;
- des logits plafonnés (*softcap*).

On publie donc les poids avec **leur propre code**. Celui-ci tient dans un seul fichier, réécrit à partir de nanochat (commit `92d63d4`) pour ne garder que la génération.

## Essayer le modèle

### Avec le script `uv` (le plus simple)

[`run_nanochat.py`](./run_nanochat.py) contient le code du modèle et télécharge les poids. [uv](https://docs.astral.sh/uv/) installe lui-même les dépendances (PyTorch, safetensors, tiktoken).

```bash
uv run https://huggingface.co/$repo_id/resolve/main/run_nanochat.py --repo $repo_id $usage
```

Le script accepte trois modes :
- `--prompt "…"` **continue** un texte (modèle de base ou pré-entraînement continu) ;
- `--chat "…"` **répond** à une question (modèles SFT) ;
- `--passage "…"`, ajouté à `--chat` et répétable, fournit des extraits à utiliser comme contexte (modèle RAG).

Sur GPU : `--device cuda --dtype bf16`.

Si le dépôt est privé, téléchargez d'abord le script, connectez-vous avec `hf auth login`, puis lancez `uv run run_nanochat.py --repo $repo_id …`.

### Depuis Python

```python
from huggingface_hub import hf_hub_download
import importlib.util, sys

path = hf_hub_download("$repo_id", "run_nanochat.py")
spec = importlib.util.spec_from_file_location("run_nanochat", path)
run_nanochat = importlib.util.module_from_spec(spec); sys.modules["run_nanochat"] = run_nanochat; spec.loader.exec_module(run_nanochat)

model, tok = run_nanochat.load_model("$repo_id")
$python
```

## Fichiers

- `model.safetensors` : les poids. *safetensors* est un format de fichier de poids PyTorch, sans le code exécutable que peut contenir un `.pt`.
- `config.json` : la configuration du modèle.
- `tokenizer.tiktoken`, `tokenizer_config.json` : le tokenizer, au format texte de tiktoken.
- `run_nanochat.py` : le code du modèle et un script de génération.
$pt_note

La publication a été vérifiée : $check.

## Limites

- Le modèle est petit et a peu appris : il se trompe, invente des faits et se répète.
- Les modèles Service-Public peuvent donner des montants, des délais ou des conditions **faux** : vérifiez toujours sur [service-public.fr](https://www.service-public.fr).

## Licence et données

- Modèle et code : Apache-2.0. nanochat est distribué sous licence MIT.
- Données : $data.

## Pour aller plus loin

- Le notebook qui a produit le modèle : [`$notebook`]($github/blob/main/$notebook).
- Le script qui a produit ce dépôt : [`hub/publish_pytorch.py`]($github/blob/main/hub/publish_pytorch.py).
