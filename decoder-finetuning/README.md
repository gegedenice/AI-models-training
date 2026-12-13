# Fine-tuning de décodeurs

À venir, à partir du modèle de base français produit par [`decoder-from-scratch/03-nanochat-fr.ipynb`](../decoder-from-scratch/03-nanochat-fr.ipynb) :

1. **Pré-entraînement continu** sur un domaine (les fiches Service-Public.fr du notebook 02), pour comparer « généraliste puis spécialisé » et « spécialisé dès le départ ».
2. **Fine-tuning supervisé (SFT)** pour obtenir un modèle qui suit des instructions : format de conversation, tokens spéciaux, perte calculée uniquement sur les réponses.
