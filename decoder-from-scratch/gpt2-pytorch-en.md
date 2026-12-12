# Construire un petit GPT en PyTorch, du premier token à la première prédiction

[Ouvrir le notebook gpt2-pytorch-en.ipynb](./gpt2-pytorch-en.ipynb)

Comment un modèle apprend-il à compléter « Once upon a » par « time » ? Et comment peut-il s’entraîner sur toute la phrase à la fois sans voir la réponse ?

Le notebook entraîne un **Transformer décodeur causal** sur les histoires courtes de TinyStories. Il reprend le tokenizer de GPT‑2 et construit le réseau en PyTorch avec des poids initialisés aléatoirement. C’est le sens de *from scratch* ici. La classe `GPTConfig` est définie dans le notebook lui-même. Aucun poids préentraîné de GPT‑2 n’est chargé.

**Convention de lecture.** Les calculs de ce guide utilisent le profil GPU à six blocs pour garder les dimensions du modèle de départ. Sur CPU, remplacez 384 par 32, six blocs par deux, six têtes par deux et 128 positions par 16. Le vocabulaire reste identique. [Comparer les profils](README.md).

Pour une première lecture, ouvrez la section **Étape 4** et cherchez `Block.forward`. Tout le cœur du modèle tient dans ces deux lignes.

```python
x = x + self.attn(self.ln1(x))
x = x + self.mlp(self.ln2(x))
```

La première permet à chaque position de recueillir de l’information dans le contexte autorisé. La seconde transforme ce que chaque position a recueilli. Pour comprendre pourquoi on additionne le résultat à `x`, suivons une phrase.

## 1. Une phrase fournit plusieurs exercices (Étapes 1 à 3)

Un **token** est un morceau de texte qui peut être un mot, une partie de mot ou un signe de ponctuation. Avec `tiktoken.get_encoding("gpt2")`, chaque token reçoit un identifiant entier. On représente ici les espaces par `·` pour les rendre visibles.

```text
Flux de tokens       Once    ·upon    ·a     ·time    ·there
Entrée x             Once    ·upon    ·a     ·time
Cible y                      ·upon    ·a     ·time    ·there
```

Dans `get_batch`, les deux tranches commencent à un indice d’écart. Si on aligne maintenant les entrées et les cibles par colonne, on voit les quatre exercices que le modèle résout en parallèle.

| Position | Token lu | Contexte accessible | Token à prédire |
| --- | --- | --- | --- |
| 0 | `Once` | Once | `·upon` |
| 1 | `·upon` | Once upon | `·a` |
| 2 | `·a` | Once upon a | `·time` |
| 3 | `·time` | Once upon a time | `·there` |

**Le point délicat** est à la position 2. La réponse figure déjà à la position 3 de l’entrée. Le masque causal empêchera la position 2 de la consulter, dans chacun des six blocs.

La fonction `tokenize` encode les histoires et insère `enc.eot_token` après chacune. On conserve deux flux en mémoire, l’un pour apprendre et l’autre pour évaluer. Une fenêtre peut traverser deux histoires. Le séparateur rend le changement visible.

## 2. Que contient x à l’entrée du premier bloc ? (Étape 4)

Dans `get_batch`, `x` contient des entiers. Dans `GPT.forward`, ces entiers s’appellent `idx` et le nom `x` désigne ensuite un tableau de vecteurs. Voici le passage de l’un à l’autre.

```python
tok_emb = self.transformer.wte(idx)
pos_emb = self.transformer.wpe(pos)
x = self.transformer.drop(tok_emb + pos_emb)
```

- `wte` est une table apprise de 50 257 lignes. L’identifiant de `·a` sélectionne une ligne de 384 nombres.
- `wpe` est une autre table apprise. Pour notre `·a`, on prend la ligne 2, qui représente la troisième place dans la fenêtre.
- On additionne les deux vecteurs coordonnée par coordonnée. Pendant l’entraînement, le *dropout* met aléatoirement certaines composantes à zéro pour limiter le surapprentissage.

Deux occurrences d’un même token partagent la même ligne de `wte`. Leur position les distingue déjà avant la première opération d’attention.

| Symbole | Signification | Notre exemple | En entraînement |
| --- | --- | ---: | ---: |
| B | Nombre de séquences du lot | 1 | 8 |
| T | Nombre de positions par séquence | 4 | 128 |
| C | Nombre de composantes par vecteur | 384 | 384 |

On passe de `idx` de forme `(B, T)` à `x` de forme `(B, T, C)`. Les six blocs conservent cette dernière forme. **Le contenu des vecteurs change à chaque bloc.**

## 3. Ouvrir un Block (Étape 4)

Voici les deux lignes du début dépliées avec des variables intermédiaires. Suivez les deux chemins qui partent de `x` et se rejoignent dans l’addition.

```python
contexte = self.attn(self.ln1(x))
apres_attention = x + contexte
transformation = self.mlp(self.ln2(apres_attention))
sortie = apres_attention + transformation
```

Chaque addition est une **connexion résiduelle**. Si la branche d’attention renvoie un vecteur nul, le vecteur initial passe intact à la suite. La branche peut donc apprendre une correction. Le second calcul reçoit déjà le résultat du premier.

### LayerNorm prépare un vecteur à la fois

Imaginez un vecteur réduit à trois composantes `[2, 4, 6]`. Sa moyenne vaut 4. En la retirant, on obtient `[-2, 0, 2]`. On divise ensuite par la racine de la variance augmentée d’un petit terme de stabilité (`1e-5`). On obtient environ `[-1,22 ; 0 ; 1,22]`.

Dans le notebook, `F.layer_norm` fait ce calcul sur les 384 composantes **d’une seule position**. Chaque composante possède ensuite un facteur appris (`weight`, initialement 1) et, si activé, un décalage appris (`bias`, initialement 0). Aucune autre position n’intervient.

`ln1` et `ln2` ont leurs propres paramètres. La normalisation précède chaque branche, une organisation appelée *pre-norm*.

### CausalSelfAttention choisit quelles positions écouter

Restons sur `·a`. Pour construire son nouveau vecteur, le modèle doit déterminer combien d’information tirer de `Once`, de `·upon` et de `·a` lui-même.

```python
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
```

Une seule projection linéaire produit 1 152 nombres par position, découpés en trois vecteurs de 384.

| Vecteur | Rôle pour la position 2 |
| --- | --- |
| Q, requête | Ce que la position 2 cherche dans le contexte |
| K, clé | Ce que chaque position propose pour la comparaison avec cette requête |
| V, valeur | L’information que chaque position peut transmettre |

Le modèle répartit ensuite chaque vecteur entre **6 têtes de 64 composantes**. Chaque tête calcule ses propres pondérations. Les opérations `view` et `transpose` font passer Q, K et V de `(B, T, 384)` à `(B, 6, T, 64)`.

Pour lire le calcul, regardez la branche `else` de `CausalSelfAttention.forward`.

1. **Comparer.** Le produit scalaire de la requête avec chaque clé donne un score. On divise par √64, soit 8, pour limiter l’amplitude des scores.
2. **Masquer.** On remplace chaque score vers le futur par moins l’infini.
3. **Pondérer.** Le *softmax* convertit chaque ligne en poids de somme 1. Les positions masquées reçoivent un poids nul.
4. **Combiner.** On applique le dropout d’attention en entraînement, puis `att @ v` calcule une somme pondérée des valeurs.

```text
                     Position consultée
                     Once   ·upon   ·a   ·time
Position qui lit
       Once            ✓      ×      ×      ×
       ·upon           ✓      ✓      ×      ×
       ·a              ✓      ✓      ✓      ×
       ·time           ✓      ✓      ✓      ✓
```

Par exemple, une tête pourrait attribuer à la troisième ligne les poids fictifs `[0.2, 0.5, 0.3, 0.0]`. Sans dropout, sa sortie serait `0.2 × V₀ + 0.5 × V₁ + 0.3 × V₂`. La réponse `·time` n’y contribue pas. La diagonale reste autorisée puisque chaque position prédit le token **suivant**.

Quand PyTorch fournit `scaled_dot_product_attention`, le notebook lui confie ce calcul avec `is_causal=True`. Les six sorties sont ensuite réunies en 384 composantes et `c_proj` les mélange. On peut enfin additionner le résultat à `x`.

### MLP transforme chaque position séparément

```text
384 composantes → c_fc → 1 536 → GELU → 1 536 → c_proj → 384 → dropout
```

La première couche élargit le vecteur. La fonction non linéaire GELU permet de moduler les activations. Sans cette non-linéarité, les deux couches linéaires avec biais pourraient se résumer à une seule transformation affine. La dernière projection revient à 384 composantes pour la seconde addition résiduelle.

Le même MLP s’applique à toutes les positions du bloc. Il peut exploiter l’information sur `Once upon` déjà présente dans le vecteur de `·a` grâce à l’attention. Il ne consulte directement aucune autre ligne.

## 4. De Block à GPTConfig et GPT (Étapes 4 et 5)

`GPTConfig` regroupe les choix d’architecture. C’est `GPT(config)` qui crée les couches à partir de ces valeurs.

| Champ | Valeur | Où le retrouver dans le réseau |
| --- | ---: | --- |
| `vocab_size` | 50 257 | Lignes de `wte` et nombre de scores de sortie |
| `block_size` | 128 | Taille de `wpe` et longueur maximale du contexte |
| `n_layer` | 6 | Nombre de blocs successifs dans `transformer.h` |
| `n_head` | 6 | Nombre de têtes en parallèle dans chaque attention |
| `n_embd` | 384 | Largeur du vecteur qui circule entre les blocs |
| `dropout` | 0,1 | Probabilité de mise à zéro pendant l’entraînement aux endroits prévus |
| `bias` | vrai | Décalages appris des normalisations et projections internes |

Les deux « 6 » sont indépendants. Avec 8 têtes, chaque tête aurait 48 composantes et on traverserait toujours 6 blocs. Avec 7 têtes, l’assertion de divisibilité échouerait.

```text
Identifiants                         (B, T)
    ↓ wte + wpe puis dropout
Vecteurs                             (B, T, 384)
    ↓ Block 1
    ↓ Block 2 à 6
    ↓ ln_f
Vecteurs contextualisés              (B, T, 384)
    ↓ lm_head, avec cibles
Scores sur le vocabulaire            (B, T, 50 257)
```

`nn.ModuleList([Block(config) for _ in range(config.n_layer)])` crée six blocs avec leurs propres poids. En revanche, `wte` et `lm_head` partagent explicitement une même matrice (*weight tying*). À l’entrée, on y lit une ligne. À la sortie, le produit scalaire du vecteur final avec chacune des lignes donne un score brut, ou *logit*, par token possible.

## 5. Comment les poids apprennent-ils ? (Étapes 5 à 9)

Avec les cibles, `GPT.forward` calcule les scores à toutes les positions. Pour `F.cross_entropy`, le notebook regroupe les axes B et T. Un lot fournit donc **8 × 128 = 1 024 prédictions**, chacune portant sur 50 257 possibilités.

Revenons à la position 2. Si le modèle attribue une probabilité de 0,1 à `·time`, la perte pour cette position vaut −ln(0,1) ≈ 2,30. À 0,8, elle tombe à 0,22. La fonction reçoit directement les logits et calcule la perte moyenne. Le décalage des cibles a déjà été fait dans `get_batch`.

1. `backward()` calcule comment les paramètres influencent cette perte.
2. La boucle divise la perte par 8 et accumule les gradients de 8 micro-lots, soit 8 192 positions par mise à jour complète.
3. Après désamplification, on limite la norme globale des gradients à 0,5. AdamW ajuste les paramètres. On efface les gradients au début de la mise à jour suivante.
4. Toutes les 100 mises à jour et à la fin, `evaluate` compare cinq micro-lots fixes de chaque flux. Le meilleur score de validation déclenche la sauvegarde de `gpt2-en-gpu.pt`.

La validation mesure la prédiction sur des histoires tenues à l’écart des mises à jour. Si la courbe d’entraînement baisse tandis que celle de validation remonte durablement, c’est un indice de surapprentissage.

Le taux monte jusqu’à `6e-4` en 100 mises à jour puis descend à `6e-5`. Le planificateur avance uniquement après une mise à jour réussie. Ainsi, accumuler huit micro-lots ne fait avancer le planning que d’un cran.

## 6. Comment écrire la suite ? (Étape 10)

Sans cibles, `GPT.forward` applique `lm_head` uniquement au dernier vecteur, avec une sortie de forme `(B, 1, 50257)`. Pour « Once upon a », c’est précisément celui de `·a`.

```text
Once upon a        → tirage possible de ·time
Once upon a time   → tirage possible de ·there
Once upon a time there → …
```

À chaque tour, `generate` conserve au plus les 128 derniers tokens comme contexte. Il divise les logits par la température, peut limiter les choix avec `top_k`, puis applique le softmax. `torch.multinomial` tire un token, qui rejoint la séquence. Le premier exemple demande 12 nouveaux tokens. La fenêtre glisse donc à mesure que le texte s’allonge.

Une température positive inférieure à 1 accentue les écarts entre les choix. Une température supérieure à 1 les atténue. Même avec des poids fixes, deux tirages peuvent donner deux histoires différentes.

Le rechargement et la génération appellent `eval()` pour désactiver le dropout. `torch.inference_mode()` évite séparément de construire le graphe des gradients. Pour suivre chaque tirage, consultez les étapes 15 et 16 du notebook et [le guide de la trace](README.md).

## 7. Trois questions pour vérifier sa compréhension

- **Si on remplace le quatrième token, la prédiction à la position 2 peut-elle changer en mode évaluation ?** À poids fixes, elle reste identique en théorie. Le masque bloque le futur dans chaque bloc, et LayerNorm comme le MLP travaillent position par position.
- **Pourquoi ne pas utiliser directement x comme cible ?** La diagonale du masque autorise la lecture du token courant. Le réseau pourrait apprendre à le recopier.
- **Peut-on doubler le contexte en changeant seulement la variable de `get_batch` ?** Non. Une entrée de 256 positions dépasserait la limite de `GPTConfig` et la taille de la table de positions.

## 8. Réutiliser cette lecture pour les prochains exemples

Pour comparer plusieurs modèles, gardons la même question de départ. **Que voit le modèle, que doit-il prédire et quels poids apprend-il ?**

| Exemple possible | Information accessible | Cible et apprentissage |
| --- | --- | --- |
| GPT de ce notebook | Préfixe jusqu’à la position courante | Prédire le prochain token à partir de poids aléatoires |
| Encodeur bidirectionnel construit en PyTorch | Contexte à gauche et à droite d’un mot masqué | Retrouver le token caché aux positions sélectionnées |
| Fine-tuning pour classer des histoires | Histoire représentée par un encodeur préentraîné | Apprendre une catégorie avec une tête de classification et ajuster tout ou partie de l’encodeur |
| Modèle de décision par imitation | Observations disponibles au moment de décider | Prédire l’action choisie dans une démonstration |

Le fine-tuning désigne une façon de poursuivre l’entraînement. On peut aussi l’appliquer au GPT de ce guide en rechargeant ses poids et en continuant la prédiction du prochain token sur un corpus spécialisé.
