# AI Models Training · comprendre un modèle en le construisant

Que se passe-t-il entre « Once upon a » et le choix du mot suivant ? Ce dépôt propose de répondre en suivant les tenseurs dans des modèles PyTorch assez petits pour être manipulés sur CPU.

**Commencer par le [parcours GPT-2](decoder-from-scratch/README.md)** ou ouvrir directement le [notebook de référence](decoder-from-scratch/gpt2-pytorch-en.ipynb). Les explications sont en français. Le suffixe `-en` indique que les textes utilisés pour apprendre sont en anglais.

[Expérience Bitcoin](decoder-from-scratch/gpt2-bitcoin-4h.ipynb) · Avec seulement douze caractères, un GPT peut-il faire mieux que recopier la dernière clôture BTC/USD à quatre heures ?

[Deuxième expérience Bitcoin](decoder-from-scratch/gpt2-bitcoin-deltas-4h.ipynb) · Prévoir la variation en dollars puis reconstruire la prochaine clôture.

[Bitcoin par classes](decoder-from-scratch/gpt2-bitcoin-classes-4h.ipynb) · Un mouvement de quatre heures devient un token. Le contexte aide-t-il à prévoir la classe suivante ?

[Bitcoin sur presque onze ans](decoder-from-scratch/gpt2-bitcoin-returns-4h.ipynb) · Quel est le bénéfice de disposer de plusieurs années de rendements pour anticiper les quatre prochaines heures ?

[Bitcoin multivarié](decoder-from-scratch/gpt2-bitcoin-ohlcv-4h.ipynb) · Comment trois embeddings alimentent-ils deux têtes qui prédisent la direction et l’amplitude du prochain mouvement ?

[JEPA temporel](systemone-models/jepa-bitcoin-4h.ipynb) · Peut-on apprendre à prévoir une représentation de la bougie suivante avant de définir une tâche de classification ?

[Explorer les états JEPA](systemone-models/jepa-bitcoin-exploration.ipynb) · PCA, UMAP, trajectoires et recherche de situations historiques proches.

[Décider par analogie](systemone-models/jepa-bitcoin-decision-4h.ipynb) · Comment les conséquences de situations passées et les frais influencent-ils une décision simulée ?

[Décision V2](systemone-models/jepa-bitcoin-decision-v2-4h.ipynb) · Comparer une règle avec abstention et un réseau qui apprend la valeur des actions à plusieurs horizons.

[JEPA et Markov](systemone-models/jepa-markov-bitcoin-4h.ipynb) · Combiner amplitude et direction, puis mesurer l’effet du délai sur les prévisions et les décisions.

## Une première séance en trois expériences

1. **Construire une question à partir d’un texte.** Comparez les deux tranches de `get_batch`. Chaque cible est déjà présente un cran plus loin. Le masque causal empêche le modèle de la lire à l’avance.
2. **Ouvrir un bloc.** L’attention combine des informations venues de plusieurs positions. Le MLP travaille ensuite sur chaque position séparément. Suivez le même token dans deux phrases et mesurez quand ses vecteurs commencent à différer.
3. **Regarder une décision.** Comparez la distribution brute et la distribution utilisée pour le tirage. Un candidat très probable après filtrage peut avoir une probabilité initiale minuscule.

[Le guide détaillé](decoder-from-scratch/gpt2-pytorch-en.md) se lit sans installer Python. Pour exécuter le notebook localement dans un environnement Python 3.11 ou 3.12, depuis la racine du dépôt, utilisez par exemple les commandes suivantes.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab "torch>=2.4" tiktoken pandas matplotlib
jupyter lab decoder-from-scratch/gpt2-pytorch-en.ipynb
```

Sous Windows PowerShell, activez l’environnement avec `.venv\Scripts\Activate.ps1`. Dans Colab, ouvrez le notebook et utilisez la cellule d’installation si nécessaire. Le premier accès au vocabulaire GPT-2 requiert Internet. Le corpus intégré suffit pour le parcours CPU. Pour TinyStories, ajoutez `python -m pip install datasets`.

## Progression du dépôt

Le décodeur GPT-2 est la première réalisation. Le premier JEPA est également disponible. Les autres familles restent à explorer. Chaque nouveau notebook reprendra les mêmes questions sur les entrées, la représentation interne, la cible et la sortie.

| Emplacement | Expérience | Question à étudier |
| --- | --- | --- |
| [decoder-from-scratch](decoder-from-scratch/) | GPT-2 en PyTorch, disponible | Comment un préfixe devient-il une distribution sur le vocabulaire ? |
| `decoder-from-scratch` | Décodeur dense inspiré de LLaMA | Que changent RoPE, RMSNorm, SwiGLU, GQA et le cache KV ? |
| `decoder-from-scratch` | nanochat sur CPU en français | Comment utiliser les scripts de Karpathy pour préentraîner la base sur un corpus français et séparer le SFT ? |
| [encoder-from-scratch](encoder-from-scratch/README.md) | Encodeur bidirectionnel | Que gagne-t-on en laissant voir les deux côtés d’un mot masqué ? |
| [finetuning](finetuning/README.md) | Adaptation supervisée | Quelles positions doivent contribuer à la perte pour apprendre à répondre à une instruction ? |
| [systemone-models](systemone-models/README.md) | JEPA temporel et décision par analogie | Comment utiliser une représentation latente pour prendre une décision rapide ? |

Les notes communes commenceront avec [l’espace latent et les états cachés](concepts/latent-space.md). Le but est de pouvoir comparer les familles de modèles en gardant les mêmes repères.
