# weight-space — modifier un modèle sans l'entraîner

Les dossiers précédents ont **entraîné** des modèles : des données, une perte, une descente de gradient. Ce dossier explore l'autre face : **intervenir directement sur les poids**, sans gradient et sans données d'entraînement, et comprendre ce qu'on y lit.

On repart de la famille de modèles nanochat produite par [`decoder-from-scratch/03`](../decoder-from-scratch/) et [`decoder-finetuning/`](../decoder-finetuning/), puis de petits modèles Hugging Face.

| Notebook | Intervention | Modèles |
|---|---|---|
| [`01-arithmetique-de-taches-nanochat`](./01-arithmetique-de-taches-nanochat.ipynb) | additionner, soustraire, interpoler, fusionner des modèles entiers | famille nanochat `fr_d6` |
| `02-orthogonalisation` *(à venir)* | ajouter ou retirer **une direction** de l'espace des activations, gravée dans les poids | petit modèle instruct |
| `03-edition-de-faits-rome` *(à venir)* | réécrire un fait par une mise à jour de **rang 1** d'une couche MLP | GPT‑2 / Llama |
| `04-chirurgie` *(à venir)* | supprimer des couches, des têtes, des neurones, des rangs | nanochat, Llama |
| `05-poids-ecrits-a-la-main` *(à venir)* | construire un petit transformer en écrivant chaque matrice | transformer jouet |

---

## 1. L'espace des poids

Un réseau de neurones est une fonction paramétrée par une liste de nombres, ses **poids** $\theta$. Pour le nanochat `d6` : environ 73 millions de nombres (dont une grande partie dans les tables d'embeddings et le `lm_head`). On peut voir $\theta$ comme **un point dans $\mathbb{R}^{73\,000\,000}$**.

- L'**entraînement** déplace ce point, pas à pas, dans la direction qui fait baisser la perte.
- Un ***fine-tuning*** part d'un point déjà bon et le déplace un peu : la flèche du déplacement est le **vecteur de tâche** $\tau = \theta_{\text{fine-tuné}} - \theta_{\text{départ}}$ (Ilharco et al., 2023).

Toute l'idée du notebook 01 : **ces flèches se manipulent comme des vecteurs ordinaires**, tant qu'elles partent du même point.

---

## 2. Le notebook 01 : arithmétique de tâches

### 2.1 La famille de modèles

```
                              fr_d6  (généraliste)
              ┌─────────────────┬───────┴──────────────────────┐
     τ_domaine│      τ_domaine+rejeu                          │τ_SFT_gén
              ▼                 ▼                               ▼
          fr_d6_sp       fr_d6_sp_rejeu                      fr_d6_sft
                        ┌───────┴────────────┐
                τ_SFT   │                    │ τ_RAG
                        ▼                    ▼
           fr_d6_sp_rejeu_sft      fr_d6_sp_rejeu_sft_rag
```

Tous descendent de `fr_d6`. Le notebook charge les six checkpoints en float32 sur CPU (des dictionnaires `nom → tenseur`), fait les calculs sur ces dictionnaires, et copie le résultat dans un unique modèle de travail pour l'évaluer (`use(weights)`). Aucun entraînement : chaque nouveau modèle coûte une addition de tenseurs et une évaluation.

**Évaluations** (sous-ensembles fixes, identiques pour tous les modèles) : bpb sur les fiches Service-Public de validation et sur FineWeb‑2 (l'oubli), bpb des réponses de validation du SFT sans contexte et, si le notebook `decoder-finetuning/03` a été exécuté, avec contexte (bon extrait + distracteur). Les questions sont celles de validation du notebook 02 : aucun modèle ne les a vues.

### 2.2 La géométrie des vecteurs de tâche

- **Taille** : on compare $\lVert\tau\rVert$ à $\lVert\theta\rVert$, par groupe de paramètres (embeddings, attention, MLP, `lm_head`, scalaires). Un *fine-tuning* pousse le modèle, il ne le reconstruit pas.
- **Direction** : le cosinus entre deux vecteurs de tâche. Repère : deux directions au hasard dans un espace de dimension $N$ ont un cosinus de l'ordre de $1/\sqrt{N}$, soit $10^{-4}$ ici. Des vecteurs appris sur les mêmes données (le SFT fait depuis le généraliste et celui fait depuis le modèle spécialisé) sont nettement alignés.

### 2.3 Pourquoi un ancêtre commun : la symétrie de permutation

Les neurones cachés d'une couche MLP n'ont pas d'ordre : permuter les lignes de $W_{\text{fc}}$ et les colonnes de $W_{\text{proj}}$ de la même façon donne **exactement la même fonction**. Le notebook fabrique ce « jumeau » du généraliste (bpb identique) et montre que la **moyenne** des deux jumeaux s'effondre : chaque neurone moyen mélange deux neurones sans rapport.

Au contraire, le chemin en ligne droite entre le généraliste et un de ses descendants est lisse : un *fine-tuning* court reste dans la même vallée de la perte (*linear mode connectivity*, Frankle et al., 2020). D'où la règle : **l'arithmétique de tâches ne vaut qu'entre descendants d'un même modèle pré-entraîné**. Fusionner des modèles indépendants demande d'abord d'aligner leurs neurones (*Git Re-Basin*, Ainsworth et al., 2023).

### 2.4 Interpoler, extrapoler, soustraire

Le long de $\theta(\alpha) = \theta_{\text{généraliste}} + \alpha\,\tau_{\text{domaine}}$ :

| α | Opération | Usage |
|---|---|---|
| entre 0 et 1 | interpolation | un compromis réglable entre généraliste et spécialisé, sans réentraîner (WiSE-FT, Wortsman et al., 2022) |
| > 1 | extrapolation | « plus » de la tâche, jusqu'à sortir de la zone où la flèche a un sens |
| < 0 | négation | désapprendre la tâche (Ilharco et al. retirent ainsi de la toxicité) |

Une direction **au hasard** de même norme sert de témoin. Le plan « bpb FineWeb‑2 / bpb Service-Public » montre les compromis atteignables, et les compare au modèle entraîné avec rejeu.

### 2.5 Additionner deux compétences

$\theta_{\text{généraliste}} + \tau_{\text{SFT généraliste}} + \lambda\,\tau_{\text{domaine+rejeu}}$ : « savoir répondre » + « connaître le domaine », deux compétences apprises séparément. Le modèle obtenu n'a jamais été entraîné ; on le compare au modèle entraîné dans l'ordre (pré-entraînement continu puis SFT).

### 2.6 Fusionner deux modèles

`SFT` et `SFT RAG` ont le même parent. Le notebook compare quatre recettes :

- **moyenne** des poids (*model soup*, Wortsman et al., 2022) ;
- **arithmétique** : $\theta_0 + \lambda(\tau_1 + \tau_2)$ ;
- **TIES** (Yadav et al., 2023) : dans chaque vecteur, ne garder que les 20 % de coordonnées les plus grandes (*trim*), choisir pour chaque coordonnée le signe majoritaire (*elect sign*), moyenner les seules valeurs de ce signe (*disjoint merge*). Objectif : réduire les **interférences** ;
- **DARE** (Yu et al., 2024) : supprimer au hasard 90 % des coordonnées de chaque vecteur et multiplier le reste par 10. Objectif : exploiter la **redondance** des vecteurs de tâche. Le notebook teste d'abord DARE sur un seul vecteur, avec des taux de suppression croissants.

Chaque fusion est placée sur un plan « bpb sans contexte / bpb avec contexte » : l'idéal est en bas à gauche.

### 2.7 Compresser un vecteur de tâche : SVD et LoRA

Pour chaque matrice des blocs, le déplacement $\Delta W$ se décompose en valeurs singulières. Si quelques valeurs dominent, $\Delta W$ est de faible rang : c'est l'hypothèse de **LoRA** (Hu et al., 2021), qui entraîne directement $\Delta W = BA$ de rang $r$. Le notebook trace le spectre d'un déplacement et mesure ce qu'il reste du SFT quand on tronque son vecteur de tâche au rang $r$.

Particularité de nanochat : l'optimiseur **Muon** orthogonalise ses mises à jour (toutes les directions avancent de la même quantité), ce qui donne des déplacements moins concentrés qu'avec Adam.

### 2.8 Durée

Tout se passe en inférence. Sur GPU (A2), l'essentiel du temps va au chargement des données (TF‑IDF compris) ; les évaluations sont très rapides (6 modèles en 8 secondes). Sur CPU, le notebook utilise les modèles `fr_d4` ; l'évaluation avec contexte est désactivée (contexte de 256 tokens trop court).

### 2.9 Résultats obtenus

Exécution sur un NVIDIA A2, famille `fr_d6` (73,5 M de poids par modèle).

**Les vecteurs de tâche.** Chaque *fine-tuning* a déplacé les poids de 9 à 15 % de leur norme, inégalement : 18 à 32 % pour les matrices des blocs, 19 à 68 % pour le `lm_head`, 8 à 13 % pour les embeddings. Le rejeu retient surtout le `lm_head` (43 % de déplacement sans rejeu, 19 % avec).

| Cosinus (tous les poids) | τ domaine | τ domaine+rejeu | τ SFT généraliste | τ SFT | τ RAG |
|---|---|---|---|---|---|
| τ domaine | 1 | 0,63 | 0,18 | 0,07 | 0,05 |
| τ domaine+rejeu | | 1 | 0,15 | 0,03 | 0,02 |
| τ SFT généraliste | | | 1 | **0,72** | 0,46 |
| τ SFT | | | | 1 | 0,55 |

Deux SFT sur les mêmes données, partis de deux points différents, sont alignés (0,72). Le SFT fait depuis le généraliste a aussi appris un peu du domaine (0,18 avec `τ domaine`) ; celui fait depuis le modèle spécialisé, presque pas (0,03 à 0,07).

**La symétrie de permutation.** Le jumeau permuté est à 0,6 % de distance et a le même bpb ; la moyenne des deux monte à 1,56 bpb (contre 1,11). Le descendant `domaine+rejeu` est 25 fois plus loin, et le chemin vers lui est lisse, avec même un minimum à mi-chemin (1,06). Ce n'est pas la distance qui compte, c'est la direction.

**Interpoler, extrapoler, soustraire** (le long de `τ domaine`) :

| α | −1 | −0,5 | 0 | 0,25 | 0,5 | 0,75 | 1 | 1,25 | 1,5 |
|---|---|---|---|---|---|---|---|---|---|
| bpb Service-Public | 3,93 | 1,36 | 0,82 | 0,68 | 0,58 | 0,52 | **0,50** | 0,52 | 0,60 |
| bpb FineWeb‑2 | 4,30 | 1,45 | 1,11 | **1,10** | 1,14 | 1,22 | 1,33 | 1,49 | 1,70 |

- un quart du chemin donne 40 % du gain sur le domaine, sans oubli ;
- extrapoler ne rapporte rien : le *fine-tuning* s'est arrêté au fond de la vallée ;
- soustraire détruit le modèle sur les deux tableaux ;
- une direction au hasard de même norme abîme peu (0,98 sur le domaine à α = 1) : c'est la direction de τ qui fait tout ;
- l'interpolation ne remplace pas le rejeu : pour 0,52 sur le domaine, elle paie 1,22 en généraliste, contre 1,08 pour le modèle entraîné avec rejeu.

**Additionner** `τ SFT généraliste` et `τ domaine+rejeu` : le meilleur réglage est λ = 0,5 (domaine 0,68, réponses 0,435, contre 0,79 et 0,419 sans le domaine) ; à λ = 1, tout se dégrade (0,71 et 0,51). Le modèle entraîné dans l'ordre reste meilleur (0,63 et 0,405). Les deux vecteurs se recouvrent en partie, et la somme compte cette part deux fois.

**Fusionner SFT et SFT RAG** (bpb des réponses) :

| Modèle | sans contexte | avec contexte |
|---|---|---|
| parent (`domaine+rejeu`) | 0,577 | 0,558 |
| SFT (entraîné) | **0,405** | 0,401 |
| SFT RAG (entraîné) | 0,423 | **0,381** |
| **moyenne** | **0,408** | **0,381** |
| arithmétique λ = 0,7 | 0,429 | 0,400 |
| arithmétique λ = 1 | 0,546 | 0,512 |
| TIES (20 %, λ = 1) | 0,450 | 0,420 |
| DARE (90 %) + moyenne | 0,989 | 0,988 |

La simple moyenne donne un modèle aussi bon que chacun des deux dans sa spécialité. La somme compte deux fois leur partie commune (cosinus 0,55). TIES et DARE font moins bien : ils supposent des vecteurs redondants, ce que les nôtres ne sont pas. DARE seul sur `τ SFT` le montre : supprimer 90 % des coordonnées donne un modèle pire que le parent (1,107 contre 0,577).

**Compresser.** Le spectre des déplacements est indiscernable de celui d'une matrice aléatoire : aucune structure de faible rang, effet de l'optimiseur Muon. Tronquer `τ SFT` au rang 64 (25 % des nombres des blocs) garde 78 % du gain du SFT, au rang 1 encore 46 %, mais les embeddings et le `lm_head`, non tronqués, expliquent sans doute l'essentiel de ce dernier chiffre.

**Conclusion.** Interpoler et moyenner des *fine-tunings* frères marche très bien ; extrapoler, soustraire, additionner des vecteurs qui se recouvrent, TIES et DARE marchent mal. Ces recettes ont été mises au point sur de grands modèles fine-tunés avec Adam : la taille du modèle et l'optimiseur changent beaucoup leur efficacité.

---

## 3. Glossaire

- **Espace des poids** : l'espace de tous les jeux de poids possibles d'une architecture ; un modèle y est un point.
- **Vecteur de tâche** (*task vector*) : la différence entre les poids après et avant un *fine-tuning*.
- **Négation de tâche** : soustraire un vecteur de tâche pour retirer une compétence ou un comportement.
- **Model merging** (fusion de modèles) : combiner les poids de plusieurs modèles en un seul, sans entraînement.
- **Model soup** : la moyenne des poids de plusieurs *fine-tunings* d'un même modèle.
- **TIES**, **DARE** : méthodes de fusion qui réduisent les interférences (TIES) ou exploitent la redondance (DARE) des vecteurs de tâche.
- **Symétrie de permutation** : renuméroter les neurones cachés d'une couche ne change pas la fonction calculée.
- **Linear mode connectivity** : deux solutions sont reliées par un segment le long duquel la perte reste basse.
- **SVD** (décomposition en valeurs singulières) : écriture d'une matrice comme somme de matrices de rang 1, rangées par importance.
- **LoRA** : *fine-tuning* qui n'entraîne qu'un déplacement de faible rang $BA$ pour chaque matrice.

## 4. Références

- G. Ilharco et al., *Editing Models with Task Arithmetic*, ICLR 2023.
- M. Wortsman et al., *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*, ICML 2022.
- M. Wortsman et al., *Robust fine-tuning of zero-shot models* (WiSE-FT), CVPR 2022.
- P. Yadav et al., *TIES-Merging: Resolving Interference When Merging Models*, NeurIPS 2023.
- L. Yu et al., *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch* (DARE), ICML 2024.
- J. Frankle et al., *Linear Mode Connectivity and the Lottery Ticket Hypothesis*, ICML 2020.
- B. Neyshabur, H. Sedghi, C. Zhang, *What is being transferred in transfer learning?*, NeurIPS 2020.
- S. Ainsworth, J. Hayase, S. Srinivasa, *Git Re-Basin: Merging Models modulo Permutation Symmetries*, ICLR 2023.
- E. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021.
- C. Goddard et al., *Arcee's MergeKit: A Toolkit for Merging Large Language Models*, 2024.
