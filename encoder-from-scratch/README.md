# Encodeurs · retrouver un token masqué

Parcours prévu après le [décodeur de référence](../decoder-from-scratch/README.md).

Dans « Le chat boit du lait », un décodeur doit prédire « chat » en voyant seulement « Le ». Un encodeur bidirectionnel peut recevoir « Le [MASK] boit du lait ». Le contexte à droite apporte alors un indice supplémentaire.

Pour transformer le notebook, il faudra modifier ensemble le masque d’attention et la cible. Si on retire seulement le masque causal en conservant la cible décalée, le réseau peut lire la réponse à la position suivante. Une première expérience consistera à cacher certains tokens et à calculer la perte sur ces positions.

La carte d’attention permettra de vérifier que la position masquée peut consulter les deux côtés. Les états cachés serviront ensuite à comparer la représentation d’un mot selon son contexte.
