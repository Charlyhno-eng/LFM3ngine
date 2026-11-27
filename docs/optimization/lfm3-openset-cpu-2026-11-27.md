# Optimisations CPU inspirées d’OpenSet LLM

27 novembre 2026. OpenSet LLM mesure son moteur sur Qwen3.8-27B avec les
poids ternaires de Bonsai. Son brouillon utilise aussi des noyaux AVX-512
VNNI pour Q4_K et Q6_K. Ils réorganisent les poids en panneaux de 16
lignes et préchargent les données à venir. L’attention traite ensemble
les requêtes qui partagent les mêmes clés et valeurs. L’étude reprend ces
idées sur LFM3 1.7B avec le GGUF Q4_K_M du projet. Ce GGUF ne contient
aucune tête de prédiction multitoken.
[Noyaux Q4_K/Q6_K](https://github.com/opensetlabs/openset-llm/blob/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/kernels/x1-q4k.inc) ·
[Attention OpenSet](https://github.com/opensetlabs/openset-llm/blob/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/kernels/attn-fast.inc)

## Conditions

Core i7-1195G7, Linux 6.8.0-147-generic, compilation Release native avec
GCC 13.3.0 et llama.cpp b11960. Le témoin est Mini Inference `d6da55b`.
Quatre threads, une conversation à la fois, GGUF chaud dans le cache de
pages. Le bureau reste actif. Le gouverneur est `powersave`, profil
`balance_performance`. Les passages d’une comparaison se succèdent en
inversant l’ordre. Le débit est mesuré du premier au dernier token, le
temps au premier token à partir de la soumission de la question après
l’ouverture du modèle. Le RSS maximal fourni par `/usr/bin/time` inclut
les pages du GGUF mappé.

## Prélecture des poids et repacking

La sonde ajoute `__builtin_prefetch` dans le parcours des poids Q4_K et
Q6_K en décodage unitaire. Elle précharge une ligne de poids entière en L2
avec une avance de une, trois ou huit lignes, dans le segment de chaque
thread. La comparaison de repacking utilise séparément le tampon
`CPU_REPACK` fourni par llama.cpp, en activant `use_extra_bufts`.

Deux passages par variante et par question, 96 tokens par passage,
contexte de 4 096 tokens et placement libre des threads. Le récit et le
code utilisent la sélection greedy. L’explication Linux utilise la
graine 2026. Les valeurs du tableau sont les médianes en tok/s.

| Charge | Témoin | Prélecture à 1 ligne | À 3 lignes | À 8 lignes | Repacking |
| --- | ---: | ---: | ---: | ---: | ---: |
| Récit sur Mars | 22,25 | 22,29 | 23,31 | 21,58 | 20,73 |
| Cache de pages Linux | 21,86 | 21,67 | 19,08 | 23,92 | 22,07 |
| Cache LRU en Python | 23,13 | 24,40 | 21,59 | 22,37 | 21,70 |

Les passages avec prélecture reproduisent les textes et les nombres de
tokens. Selon la question, le témoin varie de 20,11 à 26,15 tok/s entre
ses deux passages. Les gains de prélecture changent de sens selon la
charge et la distance. Le repacking augmente le RSS maximal médian
d’environ 680 Mio, de 1 125 à 1 805 Mio. Il produit des textes différents
dans les six comparaisons. Les deux techniques restent hors du moteur.

## Produits Q4_K par paires de lignes

Le prototype traite deux lignes adjacentes du GGUF dans les deux
moitiés d’un registre AVX-512 et réutilise les activations Q8_K. Il emploie
VNNI pour le produit entier et garde une réduction flottante par ligne.
Les poids sont lus directement dans leur disposition GGUF.

Deux paires de 96 tokens par question à 4 096 tokens, avec le processus
restreint aux CPU logiques `0-3`, soit un par cœur physique. Les écarts
donnent la médiane des rapports calculés paire par paire.

| Charge | Témoin → paire de lignes, tok/s | Écart apparié |
| --- | ---: | ---: |
| Récit sur Mars | 20,63 → 19,69 | −4,58 % |
| Cache de pages Linux | 19,73 → 19,64 | −0,38 % |
| Cache LRU en Python | 20,48 → 20,18 | −1,41 % |

Les deux binaires produisent le même texte et le même nombre de tokens
sur les six paires. La variante reste hors du moteur.

## Fusion des projections FFN et de SwiGLU

Un prototype réunit les projections `gate` et `up` et leur opération
SwiGLU. Les deux projections partagent la quantification Q8_K de leur
activation. Chaque thread calcule les deux produits dans des blocs de
128 lignes et applique la fonction SwiGLU de ggml avant d’écrire le
résultat. Ce chemin est réservé au décodage unitaire et aux formes
FFN de LFM3 1.7B. [Fusions d’opérations dans OpenSet](https://github.com/opensetlabs/openset-llm/blob/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/patches/0002-k6-decode-state-fusions.patch)

Deux paires de 112 tokens par question, contexte de 4 096 tokens et
placement libre. Le prototype a activé la fusion et reproduit les six
réponses avec le même nombre de tokens.

| Charge | Témoin → fusion, tok/s | Écart apparié |
| --- | ---: | ---: |
| Récit sur Mars | 19,48 → 19,88 | +2,18 % |
| Cache de pages Linux | 19,58 → 19,94 | +1,85 % |
| Cache LRU en Python | 19,71 → 19,94 | +1,18 % |

Le RSS maximal médian varie de moins de 0,1 Mio. Sur le récit, les
écarts des deux paires sont de +5,0 % et −0,6 %. La fusion reste
expérimentale vu le faible gain et la variabilité entre les passages.

## Attention Q8_0 groupée

LFM3 utilise quatre têtes de requête par tête de clés et valeurs. Le
noyau parcourt les positions du cache dans le même ordre pour chacune
des quatre requêtes. Il réutilise chaque clé et la valeur déquantifiée,
puis transmet au réducteur de ggml un accumulateur de softmax par tête
et par fragment de cache.

Le premier prototype partage le chargement de V et appelle le produit
scalaire de ggml pour chaque tête. Sur une paire de 96 tokens par
document, il atteint 21,77 contre 22,76 tok/s sur le document français et
21,92 contre 21,11 tok/s sur le document anglais. Cette variante reste
hors du moteur.

Le second prototype traite aussi deux requêtes à la fois pour les
produits requête-clé. Il quantifie les requêtes au format Q8_0 existant
et conserve les accumulations et l’ordre de réduction flottante par
tête. Deux paires de 96 tokens par document, contexte de 8 192 tokens,
graine 2026 et placement libre des threads.

| Document | Témoin → VNNI groupé, tok/s | Écart apparié | Premier token médian, s | RSS maximal médian, Mio |
| --- | ---: | ---: | ---: | ---: |
| Synthèse FR, 3 981 tokens | 19,99 → 20,55 | +2,82 % | 21,70 → 22,05 | 1 169,81 → 1 169,99 |
| Revue EN, 3 765 tokens | 18,73 → 19,27 | +2,94 % | 21,81 → 20,98 | 1 167,49 → 1 167,44 |

Les quatre paires reproduisent les textes et les nombres de tokens. Un
build instrumenté compare aussi bit à bit le maximum, la somme et le
vecteur d’accumulation de chaque fragment utilisé sur 48 tokens de
décodage. Pour cette sonde, l’entrée est la note sur la mémoire et une
demande de protocole pour une conversation longue.

Une seconde sonde exécute les deux chemins sur les mêmes entrées, en
alternant leur ordre à chaque appel. Sur le document français et 96
tokens générés, elle compare bit à bit 1 045 fragments par thread. Le
total chronométré par thread passe de 367–376 ms à 214–222 ms dans ce
noyau, soit environ 41 % de temps en moins. La mesure couvre le calcul
des fragments, avant les barrières et la réduction finale. Le débit de
la conversation est celui du tableau ci-dessus.

Le noyau VNNI groupé est intégré au chemin Q8_0 fractionné pour une
position, à partir de 512 cellules de cache. Il requiert des têtes de
128 valeurs par groupe de quatre, un masque commun aux têtes et un CPU
avec AVX-512F, AVX-512BW, AVX-512 VNNI et F16C. Les autres formes
utilisent les noyaux préexistants. Dans Mini Inference, le cache Q8_0
est sélectionné à l’ouverture du modèle LFM3 1.7B Q4_K_M avec quatre
threads et un budget d’au moins 8 192 tokens.

## Vérification du build intégré

Une paire de 96 tokens par document, avec ordre inversé entre le français
et l’anglais, confirme le gain lors de la première intégration. Les
réponses et les nombres de tokens coïncident avec ceux du témoin.

| Document | Témoin → intégré, tok/s | Premier token, s | Temps total, s | RSS maximal, Mio |
| --- | ---: | ---: | ---: | ---: |
| Synthèse FR | 18,08 → 18,83 (+4,15 %) | 23,67 → 23,78 | 29,22 → 29,15 | 1 170,21 → 1 170,18 |
| Revue EN | 17,93 → 18,72 (+4,41 %) | 22,57 → 22,60 | 28,19 → 27,98 | 1 167,57 → 1 167,20 |

La version retenue compile le noyau dans une unité distincte et réserve
son appel aux caches Q8_0. Une nouvelle paire par document, avec ordre
inversé entre les deux documents et placement libre des threads, donne
les résultats suivants. Les deux sorties correspondent à leur témoin.

| Document | Témoin → intégré, tok/s | Premier token, s | Temps total, s | RSS maximal, Mio |
| --- | ---: | ---: | ---: | ---: |
| Synthèse FR | 20,31 → 21,15 (+4,14 %) | 21,85 → 21,77 | 26,81 → 26,55 | 1 169,79 → 1 169,89 |
| Revue EN | 19,88 → 21,64 (+8,85 %) | 20,58 → 20,48 | 25,65 → 25,14 | 1 167,61 → 1 167,12 |

En vérification courte, trois paires de 96 tokens comparent
l’explication Linux avec des budgets de 4 096 et 8 192 tokens. Le
processus est restreint aux CPU logiques `0-3`.

| Budget | Témoin → intégré, débit médian, tok/s | Écart apparié médian | Comparaisons identiques |
| --- | ---: | ---: | ---: |
| 4 096 | 20,45 → 20,56 | −1,50 % | 3/3 |
| 8 192 | 20,89 → 19,81 | −5,46 % | 3/3 |

La sonde confirme que cette entrée courte reste sous le seuil de
déclenchement du noyau, même avec le budget de 8 192 tokens. Les écarts
appariés à ce budget vont de −9,0 à +5,2 %. Le gain établi porte sur
le décodage en contexte long.

Les builds terminal et GTK réussissent, ainsi que la compilation des
deux unités d’attention avec les options AVX2 sans AVX-512. Le lanceur
X11 compilé est identique octet pour octet à celui du build témoin. Une
sonde liée au moteur livré arrête une réponse longue après 24 tokens,
récupère un détail du texte au tour suivant et réinitialise la
conversation.

## Reproduction

Conserver le binaire témoin avant de compiler le moteur modifié. Les
entrées longues et leurs consignes sont celles des deux documents
indépendants de l’étude précédente sur le cache d’attention.
[Construction des entrées FR et EN](lfm3-cache-attention-fr-en-2026-11-27.md#mesures-sur-deux-documents-indépendants)

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --threads 4 --context 8192 \
  --runs 2 --tokens 96 --seed 2026 --prompt "$prompt"
```

Pour le récit, utiliser le prompt par défaut du script. Pour la mesure
courte du cache de pages, utiliser la consigne française de l’étude
précédente avec `--seed 2026`. Pour le code, demander un cache LRU
Python sans `OrderedDict` ni `functools`, avec annotations, docstrings,
exemple et explication des invariants et de la complexité. Les mesures
courtes emploient `--context 4096`. Préfixer un appel direct au benchmark
par `/usr/bin/time -f '%M'` pour mesurer le RSS maximal en Kio.
[Consigne courte sur le cache de pages](lfm3-cache-attention-fr-en-2026-11-27.md#reproduction)
