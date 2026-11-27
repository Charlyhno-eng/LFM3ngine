# Prélecture et décompactage des poids pendant le décodage CPU

27 novembre 2026. Le témoin est le commit `2e3d7bf`. Les mesures portent
sur la génération d’une seule réponse à la fois avec LFM3 1.7B Q4_K_M.
Core i7-1195G7, Linux 6.8.0-147-generic, GCC 13.3.0, Release natif et
llama.cpp b11960. Le GGUF est mappé et chaud dans le cache de pages.
Le contexte par défaut est de 4 096 tokens. Le moteur choisit quatre
threads, avec placement libre par Linux. Le sampler standard utilise
la graine 2026. Le scénario emploie un récit sur Mars, une explication
du cache de pages Linux et une implémentation de cache LRU en Python.
[Questions de référence](reference-cpu-2026-11-27.md#reproduire-la-mesure-de-référence)

Le débit couvre l’intervalle du premier au dernier token. Le temps au
premier token démarre à la soumission de la question, après l’ouverture
du modèle. Le RSS maximal provient de `/usr/bin/time`.

## Mesure initiale

Trois passages de 128 tokens par question, avant de construire les
prototypes.

| Réponse | Débits, tok/s | Médiane, tok/s | Premier token médian, s |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 25,41 / 25,59 / 26,09 | 25,59 | 0,55 |
| Cache de pages Linux | 25,26 / 25,40 / 26,16 | 25,40 | 0,59 |
| Cache LRU en Python | 25,64 / 25,59 / 25,40 | 25,59 | 0,60 |

## Lire une ligne de cache à l’avance

Les projections parcourent les lignes Q4_K et Q6_K du GGUF par plages
contiguës. Les noyaux par panneaux d’OpenSet emploient des instructions de
prélecture pendant ce parcours. Cette étude teste une prélecture
déclenchée au franchissement d’une frontière de 4 Kio. Un worker vise
deux lignes de poids plus loin et demande la première ligne de cache
de la page correspondante si elle diffère de celle de la ligne
précédente. La version retenue utilise l’indice de faible localité
`PREFETCHNTA` sur le chemin x86 AVX-512 pour une activation. Le noyau de
produit scalaire reçoit les mêmes poids et écrit directement le résultat
dans le vecteur de sortie.
[Prélecture OpenSet](https://github.com/opensetlabs/openset-llm/blob/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/kernels/x1-q4k.inc) · [Manuel d’optimisation Intel, prélecture](https://cdrdv2-public.intel.com/671488/248966-Software-Optimization-Manual-V1-048.pdf)

## Décompacter les échelles Q4_K en SIMD

Un bloc Q4_K contient douze octets qui encodent huit échelles et huit
minima de six bits. Le noyau rassemble les nibbles et leurs bits hauts
avec des permutations d’octets, puis élargit les seize valeurs en une
instruction. Les produits scalaires gardent les mêmes opérations
entières et le même ordre d’accumulation flottante. Cette version
s’active sur le chemin GCC avec AVX-512VL. Les deux changements sont
intégrés au moteur utilisé par GTK et par le terminal.

## Essais exploratoires

Une paire de 80 ou 96 tokens par question selon la série, sauf les
noyaux 512 bits évalués sur deux séries de 96 tokens. Les écarts
comparent la variante au témoin de la même série. Chaque variante
présentée reproduit les textes et les nombres de tokens.

| Variante | Récit | Explication | Code | Décision |
| --- | ---: | ---: | ---: | --- |
| Q4_K et Q6_K calculés sur 512 bits | −0,14 % | −1,81 % | −0,97 % | Écartée |
| Q4_K et Q6_K sur 512 bits avec VNNI | −1,28 % | −1,51 % | −2,15 % | Écartée |
| Quantification Q8_K locale à chaque worker, sans barrière avant la projection | −1,25 % | −0,46 % | −0,27 % | Écartée |
| Barrière de graphe à deux niveaux | +0,54 % | +0,15 % | −1,22 % | Écartée |
| Écriture directe des projections | +0,77 % | −3,89 % | −0,08 % | Écartée seule |
| Prélecture à une ligne d’avance, localité forte | +0,30 % | +0,34 % | +0,19 % | Écartée |
| Prélecture à deux lignes d’avance, localité forte | +0,65 % | +1,22 % | +3,09 % | Écartée |
| Prélecture à deux lignes d’avance, faible localité, seule | +1,07 % | +0,80 % | +2,74 % | Retenue dans la combinaison |
| Décompactage SIMD des échelles Q4_K, seul | +1,43 % | +1,08 % | +0,96 % | Retenu dans la combinaison |
| Prélecture à deux lignes, faible localité et échelles SIMD | +2,76 % | +3,23 % | +2,25 % | Retenue après validation |

La préparation des sommes Q8_K pour Q4_K, combinée aux échelles SIMD,
a donné de +0,77 à +1,46 % sur une paire de 96 tokens par question.
Ajoutée à la prélecture dans une seconde série, la combinaison a
atteint +2,45 à +3,65 %. La préparation des sommes est écartée au vu
du faible gain supplémentaire et des deux chemins qu’elle ajoute
pour les activations Q8_K. L’extension à cinq ou six threads, le
placement sur les CPU logiques 0 à 3, les changements de taille de la
plage partagée et les variantes de déroulage ont donné des débits
variables ou inférieurs.

## Mesure finale

Cinq paires alternées de 160 tokens par question. Le débit du même
témoin a augmenté entre les essais exploratoires et cette série.
La cause de cette variation reste indéterminée. Les écarts ci-dessous
sont calculés dans chaque paire, puis présentés en médiane.

| Réponse | Témoin, tok/s | Intégré, tok/s | Gain apparié médian | Premier token, s | RSS maximal, Mio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Récit sur Mars | 31,45 | 32,36 | +2,51 % | 0,49 → 0,49 | 1 124,95 → 1 124,95 |
| Cache de pages Linux | 31,43 | 32,35 | +2,89 % | 0,53 → 0,53 | 1 124,97 → 1 125,08 |
| Cache LRU en Python | 31,45 | 32,35 | +2,61 % | 0,55 → 0,55 | 1 125,14 → 1 125,01 |

Le moteur intégré gagne dans les quinze paires, de +1,85 à +5,18 %.
Les textes et les nombres de tokens coïncident. Les médianes de temps
au premier token coïncident à 10 ms près et le RSS maximal médian varie
au plus de 0,13 Mio. La série établit le gain sur le CPU et le
compilateur testés.

Deux nouvelles questions ont chacune produit 192 tokens, sur HTTPS
en français et le dépannage d’un robot en anglais. Une explication
sur les transformateurs a produit 96 tokens à trois threads. Les
textes concordent dans les six paires correspondantes. Les débits
de cette série varient davantage au sein des paires. Ces passages
servent au contrôle des réponses.

### Vérification sur batterie

Trois paires supplémentaires de 128 tokens par question avec le même
binaire et les mêmes réglages du moteur. L’ordinateur était sur
batterie au début et à la fin de la série, avec le gouverneur
`powersave` et la préférence `balance_power`. Les neuf paires
reproduisent les textes et les nombres de tokens.

| Réponse | Témoin, tok/s | Intégré, tok/s | Gain apparié médian |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 17,61 | 18,68 | +3,60 % |
| Cache de pages Linux | 17,48 | 17,90 | +1,82 % |
| Cache LRU en Python | 17,31 | 18,18 | +5,15 % |

Le témoin s’étend de 16,70 à 20,27 tok/s selon le passage. Les médianes
appariées résument cette série plus dispersée.

## Vérifications

Les builds GTK et terminal aboutissent. Les deux sources C générées
passent aussi le contrôle de compilation pour Haswell (AVX2).
Les contrôles numériques comparent bit à bit 20 480 produits scalaires
et 180 projections Q4_K/Q6_K, dont des plages de seulement une ou deux
lignes. Le binaire d’accueil X11 conserve son empreinte SHA-256. Le
moteur CLI et le module de GTK ont tous deux interrompu une réponse
à 24 tokens, repris la conversation et réinitialisé son contexte.

## Reproduction

Conserver le binaire `mini-inference-bench` de la version témoin puis
construire la version modifiée avec les mêmes options. Rejouer la
commande pour chaque question. Employer `--prompt` pour l’explication
et le code.

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --context 4096 --seed 2026 \
  --runs 5 --tokens 160
```
