# inference-acceleration — peut-on accélérer l'inférence d'un petit LLM ?

Onze pistes explorées entre le 23 et le 30 décembre 2026, avec une question commune : **peut-on générer plus vite en calculant moins, sans changer ce que dit le modèle ?** Les idées viennent souvent d'autres disciplines (météo, géomatique, recherche opérationnelle, probabilités, compression d'images).

**Bilan : aucune piste ne remplace le modèle complet sans réentraînement.** Plusieurs vont plus vite, mais la fidélité chute trop. Ces résultats négatifs sont publiés tels quels, avec leurs critères et leurs limites.

| Piste | Idée | Modèles testés | Verdict |
|---|---|---|---|
| [`monad-pysr`](./monad-pysr/) | remplacer les dernières couches par des équations symboliques (PySR) | Monad | ❌ moins fidèle qu'une projection linéaire, gain de temps annulé |
| [`bypass-stations`](./bypass-stations/) | calculer quelques couches du milieu en parallèle, sur des états prédits | jouet, Monad, SmolLM2-135M | ❌ plus rapide, mais pas plus fidèle que l'élagage réparé |
| [`deux-horloges`](./deux-horloges/) | ne calculer les couches du milieu qu'un token sur *r* | jouet, SmolLM2-135M, Monad | 🟠 bat la sortie anticipée, mais le texte dérive |
| [`or-tools`](./or-tools/) | ordonnancer les couches en groupes parallèles avec un solveur | jouet, SmolLM2-135M | ❌ bon sur le jouet, battu par les premières couches sur SmolLM2 |
| [`index-spatiaux`](./index-spatiaux/) | traiter les tokens comme des parcelles : filtre puis raffinement | jouet, SmolLM2-135M, Qwen3-0.6B, Gemma 3 270M | ❌ le filtre exact n'écarte presque rien sur les vrais modèles |
| [`galton-watson`](./galton-watson/) | propagation des erreurs, roulette russe, « jeton de renvoi » | jouet | 🟠 le jeton de renvoi saute plus de tokens, à confirmer sur un vrai modèle |
| [`fourier-laplace`](./fourier-laplace/) | prévoir les états ou remplacer des têtes par des filtres | jouet (latence aux dimensions de SmolLM2) | ❌ intérêt limité aux très longs contextes |
| [`svd-dct`](./svd-dct/) | compresser les matrices comme des images | SmolLM2-135M-Instruct 4 bits | ❌ la DCT n'apporte rien, la SVD simple détruit le modèle |
| [`svd-reentrainement`](./svd-reentrainement/) | SVD pondérée puis courte distillation | SmolLM2-135M-Instruct 4 bits | 🟠 la fidélité remonte nettement, encore insuffisante après 60 pas |
| [`umap-tsne`](./umap-tsne/) | regrouper les neurones voisins sur une carte | SmolLM2-135M-Instruct 4 bits | ❌ pas mieux que des groupes au hasard |
| [`gpt2-complexe`](./gpt2-complexe/) | poids structurés comme des nombres complexes dans le GPT-2 du dépôt | GPT-2 du notebook 01 | ❌ un modèle réel moins profond fait mieux à taille égale |

❌ critère non atteint · 🟠 résultat partiel

## Organisation

Chaque dossier contient :

- `README.md` : l'idée, les résultats, les limites, et comment relancer ;
- `code/` : les scripts ;
- `resultats/` : les tableaux CSV et autres sorties ;
- `rapport.md`, pour trois pistes : le compte rendu détaillé.

## Lire les chiffres

- **Accord (top-1)** : part des tokens pour lesquels la version accélérée choisit le même premier token que le modèle complet. Sauf mention contraire, il est mesuré sur des textes existants, sans génération libre.
- **KL** : écart entre les probabilités des deux modèles (0 = identiques).
- **ms par token** : ne se compare qu'au sein d'un même tableau, car le matériel change d'une piste à l'autre.
- **Modèle jouet** : petit transformer entraîné pour l'occasion sur du code Python. Un bon résultat dessus ne se transpose pas toujours : voir `or-tools` et `index-spatiaux`.

Presque tous les tests reposent sur **une seule graine aléatoire**. La recherche de travaux antérieurs n'est pas exhaustive.

## Relancer les scripts

Les scripts sont ceux des expériences, publiés sans refonte. Ils n'ont pas été relancés depuis leur rangement dans ce dépôt.

- **Scripts autonomes** (en-tête `# /// script`) : `uv run code/<script>.py`, de préférence sur GPU. Ils téléchargent modèles et données depuis Hugging Face et affichent leurs résultats dans le journal ; les CSV en ont été extraits. `DRY=1` sert à vérifier le code sur un modèle aléatoire, sauf pour `index-spatiaux` (voir son README).
- **Scripts sur modèle jouet** : ils lisent et écrivent dans `$CS_WORKDIR/.cache`. Définir `CS_WORKDIR` vers un dossier de travail et lancer les scripts dans l'ordre, depuis leur dossier `code/`. Le corpus est fait des fichiers Python installés sur la machine : les chiffres varieront donc un peu.
- **Scripts SVD, DCT et UMAP** : ils contiennent des chemins codés en dur (`/tmp/w/...`), à adapter dans `commun.py` et dans les lignes d'export.

Les poids des modèles jouets et les données d'entraînement ne sont pas inclus.
