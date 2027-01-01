# AI models training — des modèles *from scratch*, pas à pas

Des notebooks **très pédagogiques** pour comprendre comment on construit, entraîne et inspecte les grandes familles de modèles neuronaux, en partant d'une même brique de référence : un petit GPT‑2 écrit entièrement en PyTorch.

Chaque dossier est accompagné d'un guide `README.md` qui explique le code ligne par ligne. Les notebooks sont prévus pour tourner **sur CPU** (profil par défaut), avec un profil GPU (Colab) en option.

## Parcours

| Dossier | Notebook | Statut |
|---|---|---|
| [`decoder-from-scratch/`](./decoder-from-scratch/) | [`00-gpt2-tinystories-en`](./decoder-from-scratch/00-gpt2-tinystories-en.ipynb) — version d'origine (anglais, GPU) | ✅ |
| | [`01-gpt2-lecarnet`](./decoder-from-scratch/01-gpt2-lecarnet.ipynb) — **notebook de référence** : GPT‑2 en français, tokenizer BPE maison, inspection des hidden states et de l'espace latent | ✅ |
| | [`02-llama-service-public`](./decoder-from-scratch/02-llama-service-public.ipynb) — architecture dense moderne (RMSNorm, RoPE, SwiGLU, GQA, KV-cache), pré-entraînée sur les fiches Service-Public.fr | ✅ |
| | [`03-nanochat-fr`](./decoder-from-scratch/03-nanochat-fr.ipynb) — les scripts de nanochat (Karpathy) pour pré-entraîner un *base model* français généraliste sur FineWeb‑2 (CPU ou GPU) | ✅ |
| [`encoder-from-scratch/`](./encoder-from-scratch/) | [`01-bert-lecarnet`](./encoder-from-scratch/01-bert-lecarnet.ipynb) — un BERT miniature : le GPT du notebook 01 sans masque causal, entraîné au texte à trous | 🧪 |
| [`embedding-models/`](./embedding-models/) | [`01-classifier-un-texte-allocine`](./embedding-models/01-classifier-un-texte-allocine.ipynb) — une petite tête sur le vecteur `[CLS]` : BERT figé, réentraîné, sans pré-entraînement, CamemBERT | 🧪 |
| | [`02-modele-embeddings-recherche`](./embedding-models/02-modele-embeddings-recherche.ipynb) — apprentissage contrastif et recherche par le sens, face au moteur par mots-clés du notebook RAG | 🧪 |
| | [`03-reranker`](./embedding-models/03-reranker.ipynb) — lire la question et l'extrait ensemble pour réordonner les résultats | 🧪 |
| | [`04-de-la-classification-a-la-decision`](./embedding-models/04-de-la-classification-a-la-decision.ipynb) — imiter un joueur (*behavior cloning*) et voir les limites de l'imitation | 🧪 |
| [`decoder-finetuning/`](./decoder-finetuning/) | [`01-nanochat-cpt-service-public`](./decoder-finetuning/01-nanochat-cpt-service-public.ipynb) — pré-entraînement continu du modèle nanochat sur Service-Public.fr : apprentissage du domaine, oubli, rejeu | ✅ |
| | [`02-nanochat-sft-service-public`](./decoder-finetuning/02-nanochat-sft-service-public.ipynb) — fine-tuning supervisé (SFT) sur 20 000 questions-réponses : format de conversation, masque de perte, assistant | ✅ |
| | [`03-nanochat-sft-rag-service-public`](./decoder-finetuning/03-nanochat-sft-rag-service-public.ipynb) — SFT avec contexte : répondre à partir d'extraits de fiches retrouvés par un moteur de recherche (RAG, méthode RAFT) | ✅ |
| [`weight-space/`](./weight-space/) | [`01-arithmetique-de-taches-nanochat`](./weight-space/01-arithmetique-de-taches-nanochat.ipynb) — modifier un modèle sans entraînement : vecteurs de tâche, interpolation, négation, addition, fusion (TIES, DARE), symétrie de permutation, lien avec LoRA | ✅ |
| | [`02-orthogonalisation-qwen35`](./weight-space/02-orthogonalisation-qwen35.ipynb) — graver une direction dans les poids : réparer les boucles de raisonnement de Qwen3.5-0.8B par une mise à jour de rang 1 | ✅ |
| | [`03-rome-reecrire-un-fait`](./weight-space/03-rome-reecrire-un-fait.ipynb) — réécrire un souvenir : localiser un fait dans Qwen3.5-0.8B-Base (*causal tracing*) puis le modifier par une mise à jour de rang 1 (ROME) | 🧪 |
| | `04-chirurgie` — supprimer des couches, des têtes, des rangs | 🔜 |
| | `05-poids-ecrits-a-la-main` — construire un transformer en écrivant ses matrices | 🔜 |
| [`systemone-models/`](./systemone-models/) | `01-decision-transformer` — modèles de décision | 🔜 |
| [`inference-acceleration/`](./inference-acceleration/) | onze pistes pour accélérer l'inférence d'un petit LLM (équations symboliques, couches en parallèle, index spatiaux, SVD, UMAP, poids complexes…) : code, résultats et verdicts | 🧪 |
| [`hub/`](./hub/) | outils transversaux : convertir chaque modèle en plusieurs formats (FP32, BF16, FP16, ONNX, GGUF), le publier sur Hugging Face avec sa fiche et un script `uv` pour le lancer en local — et un [topo sur les formats](./hub/README.md#1-petit-topo-sur-les-formats) | 🧪 |

## Par où commencer ?

1. Lire le guide [`decoder-from-scratch/README.md`](./decoder-from-scratch/README.md).
2. Exécuter [`01-gpt2-lecarnet.ipynb`](./decoder-from-scratch/01-gpt2-lecarnet.ipynb) sur CPU (environ 30 minutes au total).
3. Les notebooks suivants réutilisent ses composants (`LayerNorm`, `CausalSelfAttention`, `MLP`, `Block`), son tokenizer et son checkpoint.
