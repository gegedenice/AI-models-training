# Fine-tuning · apprendre à répondre

Parcours prévu à partir d’un checkpoint du [décodeur](../decoder-from-scratch/README.md).

Prenons une instruction « Donne une couleur » suivie de la réponse « bleu ». Le modèle reçoit le dialogue entier pendant l’apprentissage. Le masque causal continue à cacher les tokens futurs. Un second masque détermine quelles prédictions comptent dans la perte.

Pour entraîner le modèle sur les réponses de l’assistant, on ignore les cibles de l’instruction. On conserve néanmoins l’instruction dans le contexte afin que la réponse puisse en dépendre. Attention au décalage d’un token. La dernière position du préfixe prédit le premier token de la réponse.

L’expérience prévue comparera les distributions avant et après adaptation sur des instructions inédites. Pour nanochat, la phase supervisée restera séparée du préentraînement français.
