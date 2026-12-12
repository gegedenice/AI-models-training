# System 1 · décider à partir d’une représentation latente

Ce parcours explorera des modèles cognitifs capables de choisir rapidement une action à partir d’observations. Le point de départ est la distinction entre [état caché et distribution de sortie](../concepts/latent-space.md).

Dans un exemple simple de navigation sur une grille, on pourrait encoder la scène courante en un vecteur, prédire la représentation de la scène suivante pour plusieurs déplacements, puis choisir un déplacement en fonction du but. Prédire une représentation permettrait d’étudier quelles informations sur la scène sont utiles à la décision.

Deux questions guideront les expériences. Le vecteur conserve-t-il les informations nécessaires pour atteindre le but ? La décision reste-t-elle correcte quand un détail sans importance, comme la couleur du fond, change ? Le choix précis de l’architecture reste ouvert.
