# Des poids « complexes » dans le GPT-2 du dépôt

**Idée.** Partir du notebook [`01-gpt2-lecarnet`](../../decoder-from-scratch/01-gpt2-lecarnet.ipynb) et imposer aux matrices de l'attention et du MLP la structure `[[A, −B], [B, A]]`, équivalente à un produit de nombres complexes. Chaque matrice contient alors **deux fois moins de nombres**. Les embeddings et la couche de sortie restent réels.

**Verdict : à nombre de paramètres égal, mieux vaut un modèle réel avec moins de couches.**

| Modèle | Paramètres | Perte de validation | ms/token (contexte 128) |
|---|---|---|---|
| Réel, 4 couches × 256 (référence) | 5,29 M | 3,997 | 17,8 |
| **Complexe, 4 couches × 256** | 3,72 M | 4,048 | 14,0 à 14,1 |
| Réel plus étroit, 4 couches × 200 | 3,59 M | 4,105 | 15,2 |
| Réel moins profond, 2 couches × 256 | 3,71 M | **3,997** | **6,6** |

Le modèle complexe fait mieux que le modèle réel plus étroit, mais moins bien que le modèle réel à 2 couches, qui égale la référence.

**Limites.** Le corpus LeCarnet n'était pas accessible depuis la machine de test : l'essai utilise l'**échantillon Europarl français de NLTK** (644 000 tokens d'entraînement). 1 000 pas, une seule graine, surapprentissage visible. Latence sur CPU 4 fils, bruitée, sans cache KV.

## Fichiers

- `code/complex_linear.py` : la couche `ComplexLinear`, à coller dans le notebook. Penser à adapter l'initialisation des `c_proj`, dont les paramètres s'appellent désormais `weight_re` et `weight_im`.
- `code/prep_donnees.py ARCHIVE_ZIP SORTIE` : corpus et tokenizer.
- `code/entrainer.py NOM complexe|reel N_EMBD N_LAYER N_HEAD STEPS SEED DATA OUT` : entraînement.
- `code/latence.py` : latence (écrit dans `/tmp/exp/`, à créer).
- `resultats/resultats_europarl.csv`, `courbes_europarl.csv`, `latence_cpu.csv`.
- `resultats/tokenizer.json` : tokenizer BPE de 8 192 tokens entraîné sur ce corpus.
