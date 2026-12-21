# weight-space — modifier un modèle sans l'entraîner

Les dossiers précédents ont **entraîné** des modèles : des données, une perte, une descente de gradient. Ce dossier explore l'autre face : **intervenir directement sur les poids**, sans gradient et sans données d'entraînement, et comprendre ce qu'on y lit.

On repart de la famille de modèles nanochat produite par [`decoder-from-scratch/03`](../decoder-from-scratch/) et [`decoder-finetuning/`](../decoder-finetuning/), puis de petits modèles Hugging Face.

| Notebook | Intervention | Modèles |
|---|---|---|
| [`01-arithmetique-de-taches-nanochat`](./01-arithmetique-de-taches-nanochat.ipynb) | additionner, soustraire, interpoler, fusionner des modèles entiers | famille nanochat `fr_d6` |
| [`02-orthogonalisation-qwen35`](./02-orthogonalisation-qwen35.ipynb) | retirer ou inverser **une direction** de ce qu'écrit un bloc, par une mise à jour de rang 1 : réparer les boucles de raisonnement | Qwen3.5-0.8B |
| [`03-rome-reecrire-un-fait`](./03-rome-reecrire-un-fait.ipynb) | réécrire **un fait** (la tour Eiffel à Rome) par une mise à jour de **rang 1** d'une couche MLP : ROME | Qwen3.5-0.8B-Base |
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

## 3. Le notebook 02 : graver une direction dans les poids

### 3.1 Le cas d'étude

Qwen3.5-0.8B peut raisonner avant de répondre (`enable_thinking=True`). Sur des problèmes de mathématiques, son raisonnement tourne souvent en rond : il se relance par « Wait, … » jusqu'à la limite de tokens, sans jamais répondre, alors que les réponses qui aboutissent sont presque toujours justes. Sans raisonnement, le même modèle résout une bonne partie des problèmes : la capacité existe, la boucle l'empêche de s'exprimer.

C'est le cas d'étude du *weight-space programming* (Takehi et al., MIT CSAIL, 2026) : un agent IA lit les poids et les modifie à la main. Dans WSP-Harness (J. Pacifico, 2026), une réparation tient en une ligne : `W' = W − 6 d (dᵀW)` sur la matrice de sortie du MLP de la dernière couche, avec `d` la direction « Wait contre Okay ». Le notebook refait ce raisonnement pas à pas.

### 3.2 Qui écrit dans le flux résiduel

Qwen3.5 est hybride : 18 couches d'attention linéaire (*Gated DeltaNet*) et 6 d'attention complète, chacune suivie d'un MLP SwiGLU. Mais la forme du calcul est celle de tous les transformers : chaque bloc lit le **flux résiduel** et y **ajoute** sa sortie, par une **matrice de sortie** (`out_proj`, `o_proj` ou `down_proj`). Le vecteur final est la somme de l'embedding et des 48 contributions.

### 3.3 Le diagnostic : l'attribution directe aux logits

À une position où le modèle écrit « Wait », la préférence pour « Wait » contre « Okay » vaut :

$$\text{logit}(\text{Wait}) - \text{logit}(\text{Okay}) = \frac{\delta \cdot h}{\text{rms}(h)}, \qquad \delta = g \odot (u_{\text{Wait}} - u_{\text{Okay}})$$

avec $u$ les lignes de la matrice des embeddings (partagée avec la sortie) et $g$ le gain de la normalisation finale. Comme $h$ est une somme, cette préférence se découpe exactement en une part par bloc : c'est l'**attribution directe aux logits** (Elhage et al., 2021). Le notebook capture les 48 sorties avec des *hooks*, vérifie que la somme des parts redonne l'écart réel, et désigne le bloc qui pousse le plus vers « Wait » (sur Qwen3.5-0.8B : le MLP de la couche 16, et non celui de la dernière couche, voir 3.8). $\delta$ est aussi la **direction** qu'on va retirer.

### 3.4 L'édition

$$W' = (I - \alpha\, d d^\top)\, W, \qquad y' = y - \alpha\,(d^\top y)\,d$$

La composante de la sortie le long de $d$ est multipliée par $1 - \alpha$ ; tout le reste est inchangé. $\alpha = 1$ **retire** la direction (projection orthogonale, l'*abliteration* d'Arditi et al., 2024), $\alpha = 2$ l'**inverse**, $\alpha = 6$ l'inverse en l'amplifiant. La modification est de **rang 1** : une matrice de 3,7 M de nombres, déterminée par 4 600.

Le notebook vérifie cette géométrie sur un vrai passage, puis montre qu'un *hook* de *steering* qui projette la sortie du bloc donne les mêmes logits, aux arrondis bfloat16 près : graver la direction dans les poids, c'est rendre ce *hook* permanent. Différence avec le *steering* classique (ajouter un vecteur constant) : l'orthogonalisation n'agit que proportionnellement à ce que le bloc écrit le long de $d$.

### 3.5 Régler la force sans générer

Sur les raisonnements déjà générés (*teacher forcing*), pour α de 0 à 8 : la probabilité de « Wait » et d'« Okay » aux positions de relance, et la divergence KL entre le modèle original et le modèle édité, sur les raisonnements et sur des textes neutres (les solutions rédigées de MATH-500). Retirer la direction ne suffit pas, d'autres blocs poussent aussi vers « Wait » : il faut l'inverser. Mais plus α est grand, plus le modèle change ailleurs.

### 3.6 Mesurer, dans les deux modes

Mêmes problèmes, même graine, pour α = 1 et α = 6, **avec et sans raisonnement**. Le mode sans raisonnement n'a rien à réparer : tout changement y est un effet de bord. Le notebook compte les réponses réparées et cassées, pas seulement les scores. Enfin, une démonstration des effets de bord : le modèle édité écrit-il encore « Wait » dans un dialogue où on le lui demande ?

### 3.7 Protocole et durée

Problèmes de MATH-500 de niveau 1 à 3 (64 sur GPU), réponses limitées à 4 096 tokens avec raisonnement et 1 536 sans (les études publiées vont jusqu'à 16 384 ou 32 768), correction automatique approximative (dernière expression `\boxed{}` normalisée). Avec 64 problèmes, un score a une incertitude de ±6 à 8 points. Environ 30 minutes sur un NVIDIA A2, dont 22 de génération (5,5 min avec raisonnement, 2 min sans, 7,2 min par force éditée). Les paquets optionnels `flash-linear-attention` et `causal-conv1d` accélèrent les couches DeltaNet ; sans eux, transformers affiche un avertissement et utilise une version PyTorch, plus lente mais exacte. Le profil CPU ne sert qu'à vérifier le code.

### 3.8 Résultats obtenus

Exécution sur un NVIDIA A2, 64 problèmes.

**Le défaut.** Sans raisonnement, le modèle répond juste à 50 % des problèmes (l'article de WSP-Harness mesure 46,0 % sur les 500). Avec raisonnement, 2 % seulement : 62 raisonnements sur 64 atteignent la limite de 4 096 tokens, avec en moyenne **42 « Wait » par réponse**. Les « Wait » ouvrent des **lignes**, pas des paragraphes (1,2 % des débuts de paragraphe seulement) : le décompte des paragraphes était un mauvais instrument pour voir la boucle.

**Le diagnostic.** Aux 131 positions analysées, le modèle préfère « Wait » à « Okay » de 7,65 logits ; la somme des parts des blocs donne 7,64 (décomposition exacte). Les 15 premières couches ne décident presque rien. Les blocs principaux :

| bloc | part (logits) |
|---|---|
| MLP 16 | **+3,28** (cible) |
| MLP 21 | +1,66 |
| attention 23 | +1,65 |
| MLP 18 | +0,76 |
| MLP 22 | **−3,71** (pousse vers « Okay ») |

La cible n'est **pas** celle de WSP-Harness (MLP 23, ici +0,4) : leur direction est mesurée sur les activations, la nôtre lue dans les embeddings, et l'attribution directe ne voit que les effets directs. Le long d'un raisonnement, le MLP 16 écrit vers « Wait » par à-coups, avec des pics nets aux relances.

**L'édition.** `layers.16.mlp.down_proj`, 0,43 % des poids, rang 1, taille relative 3,1 % × α. Géométrie vérifiée : $c'/c = 0, -1, -5$ pour α = 1, 2, 6, partie orthogonale inchangée à 0,3 % près (arrondi bfloat16). Le *hook* équivalent donne les mêmes logits à 0,024 près, pour un effet de 0,150 (deux arrondis bfloat16 différents).

**La force, sans générer.**

| α | P(Wait) aux relances | P(Okay) | KL raisonnements | KL textes neutres |
|---|---|---|---|---|
| 0 | 38,4 % | 0,1 % | 0 | 0 |
| 1 | 32,0 % | 0,5 % | 0,001 | 0,0005 |
| 2 | 25,3 % | 1,8 % | 0,005 | 0,0007 |
| 4 | 13,9 % | 12,6 % | 0,030 | 0,0012 |
| 6 | 8,8 % | 33,0 % | 0,082 | 0,0020 |
| 8 | 7,0 % | 50,2 % | 0,151 | 0,0033 |

Retirer (α = 1) ne suffit pas, il faut inverser. Les textes neutres ne bougent presque pas (KL 40 fois plus faible que sur les raisonnements).

**La génération.**

| modèle | mode | justes | terminées | tokens | « Wait » / réponse |
|---|---|---|---|---|---|
| original | raisonnement | 2 % | 2 % | 4 044 | 42,0 |
| α = 1 | raisonnement | 0 % | 0 % | 4 096 | 26,0 |
| α = 6 | raisonnement | 6 % | 8 % | 3 999 | 0,9 |
| original | direct | 50 % | 73 % | 800 | 0,4 |
| α = 1 | direct | 55 % | 77 % | 790 | 0,3 |
| α = 6 | direct | 48 % | 78 % | 806 | 0,0 |

Réponses réparées / cassées : α = 6 avec raisonnement 4 / 1 ; sans raisonnement 5 / 6 (le bruit).

**Ce qu'il faut en retenir.** L'édition réussit **mécaniquement** (le mot « Wait » passe de 42 à 0,9 par réponse) et échoue **fonctionnellement** : les raisonnements ne finissent toujours pas, le modèle revérifie avec d'autres mots. L'article de WSP-Harness fait le même constat dans un test court comparable (48 problèmes, 4 096 tokens : « did not get the model out of its loops ») ; son 35,7 % est mesuré avec 32 768 tokens, et ses meilleures réparations agissent sur l'**état** de boucle (un neurone à seuil, une correction dans l'attention de la couche 15), pas sur le mot. Effets de bord invisibles à notre échelle : mode direct dans le bruit, dialogues intacts (88 % contiennent « Wait » pour α = 0, 1 et 6). Mais 64 problèmes ne permettent pas d'exclure le coût de 4,7 points mesuré par l'article.

---

## 4. Le notebook 03 : réécrire un souvenir avec ROME

### 4.1 L'idée en une phrase

Un modèle « sait » que la tour Eiffel est à Paris. ROME (Meng et al., 2022) trouve **où** ce savoir est lu, puis modifie **une seule matrice** pour que le modèle croie qu'elle est à Rome. Pas de réentraînement : on modifie directement les poids.

Le modèle est [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base), la version de base (non conversationnelle) : il complète des phrases, ce qui permet de l'interroger simplement (« La tour Eiffel se trouve dans la ville de… »). Le fait à modifier est décrit dans une seule cellule (`FACT`) : on peut en choisir un autre.

### 4.2 Localiser : une « IRM » du modèle

À chaque mot, chaque couche transforme un vecteur (l'**état caché**) qui résume ce que le modèle a compris. Le ***causal tracing*** :
1. on brouille les mots du sujet (« La tour Eiffel ») avec du bruit : le modèle ne sait plus de quoi on parle, « Paris » disparaît ;
2. on remet **un seul** état caché propre (une couche, un mot) et on regarde si « Paris » revient.

Sur GPT-2, la carte montrait deux zones : le dernier mot du sujet dans les premières couches (là où le fait est **lu**) et le dernier mot de la phrase dans les dernières couches (là où il est **utilisé**). Sur Qwen3.5-0.8B, seule la seconde ressort : réparer un seul morceau de « La tour Eiffel » ne suffit pas, car les autres restent brouillés et les couches *DeltaNet* les lisent toujours. Le notebook répare donc aussi **tout le sujet** à la fois, couche par couche, et choisit la couche à éditer là où les MLP du sujet comptent le plus.

Mise en garde : cette carte dit où l'information circule, pas forcément le meilleur endroit pour la modifier (Hase et al., 2023).

### 4.3 Comprendre : le MLP est un dictionnaire

Un MLP **reconnaît** (ses neurones s'activent : c'est la **clé** $k$, 3 584 nombres) puis **écrit** (une matrice $W$ transforme la clé en une **valeur** $v = Wk$, 1 024 nombres, ajoutée au vecteur du mot). Au dernier mot de « La tour Eiffel », la clé représente la tour Eiffel, et la valeur apporte ce que le modèle sait d'elle (Geva et al., 2021). La clé est mesurée après plusieurs débuts de phrase, puis moyennée : on vérifie qu'elle change très peu d'un contexte à l'autre.

### 4.4 La forme de la correction

On ajoute à $W$ une matrice de **rang 1** :

$$W' = W + \delta\,\frac{u^\top}{u^\top k_*}$$

Le vecteur $u$ décide quelles **autres** clés sont touchées (une clé $k$ reçoit la fraction $u^\top k / u^\top k_*$ de la correction) :
- **méthode naïve**, $u = k_*$ : la plus petite modification de $W$, mais toutes les clés qui ressemblent un peu à celle de la tour Eiffel en reçoivent une part ;
- **ROME**, $u = C^{-1}k_*$, où $C$ résume les clés habituelles du MLP, mesurées sur des textes français ordinaires ([FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)) : la correction évite les clés qu'on rencontre tout le temps.

La clé de la tour Eiffel reçoit exactement $\delta$ ; une autre clé $k$ n'en reçoit que la fraction $u^\top k / u^\top k_*$, que le notebook mesure sur des textes ordinaires et sur les autres morceaux du sujet, **avant** même de choisir $\delta$.

### 4.5 Chercher $\delta$, puis l'écrire

On cherche le vecteur $\delta$ (1 024 nombres) pour que le modèle **modifié** réponde « Rome » dans plusieurs contextes. C'est une petite optimisation, mais **sur un seul vecteur** : les poids du modèle restent gelés. Deux garde-fous : $\delta$ reste petit, et « La tour Eiffel est… » garde la même suite (on change où elle est, pas ce qu'elle est). Puis on écrit $W'$ : toute l'édition tient dans deux vecteurs ($\delta$ et $u$) et se retire en une ligne.

**Différence avec l'article ROME.** ROME cherche d'abord la nouvelle valeur en l'ajoutant au **seul** dernier mot du sujet, puis l'écrit dans la matrice. Une première exécution du notebook suivait cette recette, et l'édition n'a pas pris : « Paris » restait en tête (40 %, contre 14 % pour « Rome »). Le vecteur trouvé était très grand (quatre fois ce que le MLP écrit d'habitude), et, une fois écrit dans la matrice, il agit aussi sur les autres morceaux du sujet, ce que la recherche n'avait pas vu. Le notebook cherche donc $\delta$ **à travers la correction elle-même** : ce qu'on optimise est exactement le modèle qu'on obtiendra.

### 4.6 Vérifier

- **Efficacité** : « Rome » est-il prédit, y compris pour des **reformulations** de la question ?
- **Spécificité** : les **voisins** (le Louvre, l'Arc de triomphe) restent-ils à Paris ? Les **autres faits** (le Colisée, Big Ben) bougent-ils ? Que deviennent les prédictions sur des textes ordinaires (divergence KL) ?
- **Cohérence** : la tour Eiffel est-elle maintenant en Italie ? Que raconte le modèle en texte libre ? C'est la limite connue de ces éditions : le modèle ne tire pas toujours les conséquences de son nouveau savoir.

### 4.7 Durée

Quelques minutes sur un NVIDIA A2 (le modèle est chargé en float32, pour que les petites modifications ne soient pas effacées par les arrondis). Le profil CPU ne sert qu'à vérifier le code.

---

## 5. Glossaire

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
- **Flux résiduel** : le vecteur qui représente un token tout au long du réseau ; chaque bloc y ajoute sa sortie.
- **Matrice de sortie** : la matrice par laquelle un bloc écrit dans le flux résiduel (`down_proj`, `o_proj`, `out_proj`).
- **Attribution directe aux logits** (*direct logit attribution*) : découpage d'un logit, ou d'un écart entre deux logits, en une part par bloc.
- **Orthogonalisation** (*abliteration*) : modifier une matrice de sortie pour qu'elle ne puisse plus écrire le long d'une direction : $W' = (I - dd^\top)W$.
- **Steering** : modifier les activations pendant l'inférence, avec un *hook*, pour orienter le comportement du modèle.
- ***Teacher forcing*** : faire relire au modèle un texte existant pour mesurer ce qu'il prédit à chaque position, sans rien générer.
- **Divergence KL** : mesure de l'écart entre deux distributions de probabilité ; 0 si elles sont identiques.
- **Weight-space programming** : modifier directement les poids d'un modèle, à la main ou par un agent, sans entraînement.
- **Causal tracing** : brouiller l'entrée d'un modèle, puis restaurer un seul état interne à la fois, pour voir lequel suffit à retrouver la bonne réponse.
- **Clé / valeur d'un MLP** : la clé est la liste des activations de ses neurones ; la valeur est ce que sa matrice de sortie en fait, et qu'elle ajoute au vecteur du mot.
- **ROME** (*Rank-One Model Editing*) : modifier un fait en ajoutant une matrice de rang 1 à la matrice de sortie d'un MLP.
- **MEMIT** : extension de ROME qui édite des milliers de faits à la fois, sur plusieurs couches.

## 6. Références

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
- R. Takehi, J. Teoh, A. Zhang, O. Khattab, *Sparks of Weight-Space Programming*, MIT CSAIL, 2026.
- J. Pacifico, *WSP-Harness: Fanning the Sparks of Weight-Space Programming*, 2026 (code : github.com/jpacifico/wsp-harness).
- A. Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, NeurIPS 2024.
- N. Elhage et al., *A Mathematical Framework for Transformer Circuits*, Transformer Circuits Thread, 2021.
- A. Turner et al., *Steering Language Models With Activation Engineering*, 2023.
- Qwen Team, *Qwen3.5-0.8B*, 2026.
- K. Meng, D. Bau, A. Andonian, Y. Belinkov, *Locating and Editing Factual Associations in GPT* (ROME), NeurIPS 2022.
- M. Geva, R. Schuster, J. Berant, O. Levy, *Transformer Feed-Forward Layers Are Key-Value Memories*, EMNLP 2021.
- K. Meng et al., *Mass-Editing Memory in a Transformer* (MEMIT), ICLR 2023.
- P. Hase, M. Bansal, B. Kim, A. Ghandeharioun, *Does Localization Inform Editing?*, NeurIPS 2023.
