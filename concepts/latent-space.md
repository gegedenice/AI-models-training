# Espace latent, états cachés et probabilités

Dans le [notebook GPT-2](../decoder-from-scratch/gpt2-pytorch-en.ipynb), cherchez `inspect_model`. Prenez la dernière position d’une phrase. Elle a plusieurs représentations successives. Lesquelles décrivent le texte et lesquelles décrivent les choix possibles ?

| Objet | Accès pour le premier exemple | Taille CPU | Interprétation |
| --- | --- | ---: | --- |
| Embedding | `view['token_embeddings'][0, -1]` | 32 | Ligne du dictionnaire apprise pour l’identifiant |
| État initial | `view['hidden_states'][0][0, -1]` | 32 | Embedding enrichi de la position |
| État après le premier bloc | `view['hidden_states'][1][0, -1]` | 32 | Vecteur qui a pu recevoir de l’information du préfixe |
| État final normalisé | `view['final_hidden_state'][0, -1]` | 32 | Entrée de la tête de sortie |
| Logits | `view['logits'][0, -1]` | 50 257 | Un score par token possible |
| Probabilités | `probs` | 50 257 | Les scores convertis en une distribution de somme 1 |

## Pourquoi parler d’espace ?

Imaginez un vecteur de deux coordonnées, par exemple (3, 4). On peut le dessiner comme un point du plan. Avec 32 coordonnées, on sait toujours mesurer la longueur du vecteur et comparer sa direction à celle d’un autre. On appelle ici **espace latent** l’espace de ces représentations apprises à une étape donnée. Un **état caché** en est un point pour une position, une entrée et une couche précises. Une coordonnée isolée n’a pas forcément une signification que l’on peut nommer.

## Trois mesures qui répondent à trois questions

- **Norme** — Quelle est la longueur du vecteur ? Pour (3, 4), elle vaut 5.
- **Cosinus** — Les vecteurs pointent-ils dans la même direction ? (3, 4) et (6, 8) ont un cosinus de 1 malgré des longueurs différentes.
- **Norme de la différence** — De combien le point s’est-il déplacé ? Dans cet exemple, la distance vaut 5 malgré le cosinus de 1.

Dans le notebook, comparez les deux occurrences de ` ball`. À la même position, elles démarrent au même endroit. Dès le premier bloc, les préfixes différents peuvent infléchir leurs trajectoires. Essayez ensuite deux fois la même phrase. En mode évaluation, les trajectoires doivent se superposer.

## Lire les cartes sans les surinterpréter

La carte de chaleur conserve toutes les coordonnées. La PCA les résume sur deux axes communs. Si la variance conservée vaut 0,60, les axes affichés expliquent 60 % de la variation des points étudiés. Vérifiez les proximités dans l’espace complet. Deux PCA ajustées séparément peuvent avoir des axes différents.

La carte d’attention pose encore une autre question. Elle relie des **positions** entre elles. Une case à 0,8 indique le poids donné à un vecteur de valeur dans une tête. Elle ne donne aucune probabilité directe sur le mot suivant.

## Du vecteur à la décision

La tête de sortie calcule le produit scalaire entre le dernier état normalisé et chaque ligne du dictionnaire partagé. Le softmax transforme ces scores en probabilités. Pour deux scores 0 et ln(3), les exponentielles valent 1 et 3. Les probabilités sont donc 1/4 et 3/4. Avec top-k égal à 1, le deuxième candidat reçoit toute la masse de tirage.

Le **Logit Lens** applique cette même lecture à une couche intermédiaire. On teste ce que la tête finale peut y lire. Les couches suivantes peuvent encore transformer profondément le vecteur.
