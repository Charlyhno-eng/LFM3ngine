# Parcours direct des projections CPU de LFM3

27 novembre 2026. L’étude compare le commit `f2fb1ed` à des variantes
du moteur pour LFM3 1.7B Q4_K_M. Le modèle reste mappé dans sa
disposition GGUF d’origine.

## Changement

Au décodage unitaire, le moteur traite les lignes contiguës Q4_K et Q6_K
avec une boucle par format. Le choix du produit scalaire se fait en
entrant dans la boucle. GCC intègre le calcul SIMD au parcours des
poids et évite un appel indirect pour chaque ligne. CMake réutilise le
corps AVX2 du noyau existant avec la même réduction flottante et le
même déroulage. La prélecture à deux lignes et la répartition des
lignes entre les threads suivent les réglages du témoin.

Ce chemin s’active avec le noyau GCC x86 construit avec AVX2 et AVX-512F,
pour une activation et une matrice de poids contiguë. Le préremplissage
en lots et les autres configurations empruntent les chemins habituels
du backend. L’intégration ne requiert aucun tampon ni repacking.

## Conditions

Core i7-1195G7, Linux 6.8.0-147-generic, GCC 13.3.0, Release natif,
llama.cpp b11960. Le portable était sur batterie, avec le gouverneur
`powersave` et la préférence `balance_power`. Le bureau restait actif.
Le GGUF était chaud dans le cache de pages. Une seule conversation
générait à la fois, avec quatre threads automatiques sans affinité
imposée. Le contexte par défaut de 4 096 tokens utilise le cache F16.
Les trois questions demandent un récit sur Mars, une explication du
cache de pages Linux et une implémentation de cache LRU en Python.
Le sampler standard utilise la graine 2026 pour chaque lancement.
[Questions de référence](reference-cpu-2026-11-27.md#reproduire-la-mesure-de-référence)

Le débit couvre l’intervalle entre les premier et dernier tokens, via
le chronomètre utilisé par le moteur. Le temps jusqu’au premier token
commence à la soumission de la question après ouverture du modèle.
Le RSS maximal provient de `/usr/bin/time`.

## Essais exploratoires

Les pourcentages sont les médianes des rapports variante/témoin par
série. Une série comprend trois réponses, et les binaires tournent
séquentiellement. L’ordre est inversé entre certaines questions et
entre les deux passages d’une même variante.

| Variante | Passages × tokens par question | Récit | Explication | Code | Décision |
| --- | ---: | ---: | ---: | ---: | --- |
| Quantification Q8_K des activations en AVX-512 | 2 × 64 | −1,25 % | −0,61 % | −1,16 % | Écartée |
| Deux lignes Q4_K avec les mêmes vecteurs d’activation | 2 × 64 | −8,45 % | −7,55 % | −8,80 % | Écartée |
| Deux lignes Q4_K et Q6_K avec les mêmes vecteurs d’activation | 2 × 64 | −9,49 % | −11,16 % | −7,36 % | Écartée |
| Barrière de graphe à deux échanges entre les quatre threads | 2 × 64 | −1,69 % | +1,49 % | +1,00 % | Écartée |
| Un thread par cœur physique, avec affinité fixe | 2 × 72 | +2,79 % | −0,89 % | +0,70 % | Écartée |
| Prélecture de 4 Kio du prochain produit pendant les attentes, indice T1 | 1 × 72 | −0,35 % | −0,04 % | +0,13 % | Écartée |
| Fusion gate/up/SwiGLU/quantification Q8_K/down par blocs de 256 lignes | 2 × 72 | −10,67 % | −15,04 % | −1,34 % | Écartée |
| Boucle de projection avec largeur fixe pour 2 048 et 7 680 entrées | 2 × 72 | −5,05 % | −6,84 % | −3,19 % | Écartée |
| Boucle directe avec largeur fournie par le tenseur | 2 × 72 | +0,84 % | +1,86 % | +1,78 % | Retestée |

Les variantes du tableau reproduisent les textes et les nombres de
tokens des témoins. Les variantes de lecture de deux régions de poids
par thread, de décompactage Q6_K avec GFNI, de conversion d’échelles F16
et de quantification locale aux threads donnent des écarts instables
ou des reculs. Sur les premiers essais exploratoires, le témoin se
situe entre 15,06 et 25,67 tok/s selon le passage. Cette dispersion motive
la série appariée dédiée au parcours direct.

OpenSet LLM organise ses projections ternaires par panneaux de 16
lignes et expérimente la prélecture pendant les attentes des workers.
La sonde de prélecture applique cette idée au GGUF Q4_K_M. `llm.asm`
enchaîne quantification des activations, lecture contiguë et prélecture
de la ligne suivante dans son noyau Q8_0 pour Qwen3-0.6B. Cela motive
l’essai d’une boucle dédiée par type de poids. Strata et Basalt
spécialisent surtout le placement des experts et l’exécution avec GPU.
Le [rapport d’architecture CPU](reference-cpu-2026-11-27.md#techniques-à-transférer)
décrit les techniques applicables au LFM3 dense.
[Noyaux OpenSet LLM](https://github.com/opensetlabs/openset-llm/tree/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/kernels) · [Noyau llm.asm](https://github.com/alesha-pro/llm.asm/blob/48feccbfd57cb669440f31ff64958d95bb8b848e/01-qwen3-inference/README.md)

## Résultat intégré

Cinq paires alternées de 144 tokens par question. Le tableau donne les
médianes par binaire et la médiane des écarts calculés dans chaque paire.

| Réponse | Témoin → intégré, tok/s | Gain apparié | Premier token, s | RSS maximal, Mio |
| --- | ---: | ---: | ---: | ---: |
| Récit sur Mars | 22,78 → 23,16 | +0,97 % | 0,81 → 0,80 | 1 124,45 → 1 124,71 |
| Cache de pages Linux | 22,71 → 22,93 | +1,51 % | 0,86 → 0,88 | 1 124,67 → 1 124,57 |
| Cache LRU en Python | 22,65 → 22,82 | +1,27 % | 0,90 → 0,91 | 1 124,71 → 1 124,61 |

Quatorze des quinze paires accélèrent, pour un gain apparié médian de
**1,27 %** et des écarts individuels de −1,49 à +7,11 %. Les quinze
paires produisent les mêmes textes et nombres de tokens. La série
mesure le gain sur batterie face au témoin du même créneau. Le résultat
à 32 tok/s de l’étude précédente appartient à une autre série de
mesures. [Prélecture et décompactage des poids](lfm3-prefetch-cpu-2026-11-27.md#mesure-finale)

Les débits individuels du témoin, puis de l’intégration, sont les
suivants dans l’ordre des cinq paires.

| Réponse | Témoin, tok/s | Intégré, tok/s |
| --- | --- | --- |
| Récit | 25,21 / 22,52 / 22,78 / 22,57 / 22,83 | 25,40 / 23,16 / 22,91 / 22,79 / 23,21 |
| Explication | 23,49 / 22,71 / 22,71 / 22,54 / 22,57 | 25,16 / 22,99 / 22,93 / 22,93 / 22,91 |
| Code | 22,26 / 22,31 / 22,82 / 22,65 / 22,77 | 22,75 / 23,02 / 22,48 / 22,82 / 23,06 |

### Contexte de 8 192 tokens

Un passage apparié de 96 tokens sur chacun de deux documents confirme
que les textes restent identiques avec le cache Q8_0. Les mesures
utilisent quatre threads et la même graine. Le premier prompt demande
un protocole expérimental sur les 10 000 premiers caractères du
[rapport VNNI et projections](lfm3-cpu-vnni-et-projection-2026-11-27.md).
Le second demande en anglais une revue de déploiement sur les 11 000
premiers caractères des deux guides concaténés.
[Architecture](../architecture.md) · [Décodage Q4_K_M](lfm3-q4-k-m-decode.md)

| Document | Témoin → intégré, tok/s | Écart | Premier token, s |
| --- | ---: | ---: | ---: |
| Protocole expérimental | 21,31 → 21,82 | +2,39 % | 25,15 → 25,18 |
| Revue du déploiement | 21,81 → 21,94 | +0,60 % | 22,56 → 22,52 |

La vectorisation de l’exponentielle dans l’attention groupée atteint
21,84 et 21,96 tok/s pour ces deux documents. Elle change les deux
textes générés avec la même graine et reste écartée.

### Vérifications

Le parcours direct est retenu dans les builds terminal et GTK. Une
sonde compare bit à bit 67 968 résultats de projection Q4_K/Q6_K au
noyau de référence, sur des largeurs de 256 à 8 192 entrées et des
plages d’une à 37 lignes. Les deux sources générées compilent aussi
pour Haswell (AVX2). Le contrôle SHA-256 du lanceur d’accueil X11 réussit.
Le module GTK interrompt une réponse à 24 tokens, poursuit la
conversation et répond après une réinitialisation. Le terminal
restitue au deuxième tour l’information donnée au premier.

## Reproduction

Construire `mini-inference-bench` depuis `f2fb1ed` et la version
modifiée avec les mêmes paramètres CMake. Utiliser `--prompt` pour
les deux autres questions de référence. Laisser le moteur choisir
le nombre de threads.

```sh
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --context 4096 --seed 2026 \
  --runs 5 --tokens 144
```
