# Accumulation entière VNNI des projections CPU de LFM3

27 novembre 2026. Le témoin inclut le parcours direct Q4_K et Q6_K et la
prélecture des poids. Les mesures utilisent le même GGUF LFM3 1.7B Q4_K_M.
[Étude du parcours direct](lfm3-parcours-direct-cpu-2026-11-27.md)

## Changement retenu

Pendant une projection à une seule position, le noyau traite deux groupes
de poids dans un registre de 512 bits. `VPMADDUBSW` combine deux produits
8 bits en un entier 16 bits. Même en Q6_K, la somme est bornée en valeur
absolue par `2 × 63 × 128 = 16 128`. `VPDPWSSD` applique ensuite les
échelles entières et accumule les produits directement en 32 bits.
Le rapprochement des deux moitiés du registre précède la conversion en
flottants. Les corrections de biais, les FMA flottantes et la réduction
finale suivent le même ordre que dans le témoin. Cette variante exploite
la largeur des registres et la fusion entre le produit par les échelles
et l’accumulation. Les essais VNNI précédents avaient testé `VPDPBUSD`
pour former les produits 8 bits.
[Essais précédents](lfm3-cpu-vnni-et-projection-2026-11-27.md) ·
[Référence de l’instruction Intel](https://cdrdv2-public.intel.com/835757/325383-sdm-vol-2abcd.pdf)

Les poids sont lus dans leur disposition GGUF d’origine. Le chemin
s’active automatiquement sur les builds x86 GCC avec AVX2, AVX-512F,
AVX-512BW et AVX-512 VNNI. Les autres CPU et le préremplissage en lots
suivent les chemins existants. L’intégration se trouve dans le backend
chargé avec le moteur, après l’accueil X11.

## Recherche et essais

OpenSet LLM regroupe les produits entiers et spécialise le parcours
des poids pour ses formats. Son attention groupe aussi les requêtes
qui partagent une clé. `llm.asm` sépare le chemin de génération d’une
position du calcul en lots, avec des accumulateurs SIMD sur le noyau
Q8_0. Les essais ci-dessous adaptent ces idées aux blocs Q4_K/Q6_K et
au cache Q8_0 de LFM3.
[Noyaux OpenSet](https://github.com/opensetlabs/openset-llm/tree/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/kernels) ·
[Chemin d’inférence de llm.asm](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e/01-qwen3-inference)

Les comparaisons portent sur une conversation à la fois, sur le
Core i7-1195G7, Linux 6.8.0-147-generic, GCC 13.3, build Release natif
et llama.cpp b11960. Le portable fonctionnait sur secteur, avec le
gouverneur `powersave` et la préférence `balance_performance`. Le GGUF
était chaud dans le cache de pages. Le contexte est de 4 096 tokens
avec cache F16, sauf mention du contexte de 8 192 tokens avec cache Q8_0.
Le moteur choisit quatre threads, avec placement libre par Linux.
Toutes les réponses utilisent le sampler normal à graine 2026.
Le débit est chronométré du premier au dernier token et le RSS maximal
est relevé avec `/usr/bin/time`. Les compteurs matériels `perf` étaient
inaccessibles dans la session.

### Projections et taille du pool

Deux séries de 96 tokens par question. Le tableau donne les médianes
des variations par rapport au témoin de la même série, sur les trois
questions de référence.
Le témoin atteint entre 26,03 et 26,57 tok/s en médiane par question
dans l’essai des noyaux. Les textes et les nombres de tokens coïncident.
[Questions de référence](reference-cpu-2026-11-27.md#reproduire-la-mesure-de-référence)

| Variante | Récit sur Mars | Cache Linux | LRU en Python | Décision |
| --- | ---: | ---: | ---: | --- |
| Accumulation VNNI sur 256 bits | +0,75 % | +0,73 % | +0,62 % | Écartée |
| Accumulation sur 512 bits pour Q4_K | +2,02 % | −1,81 % | +1,77 % | Écartée seule |
| Accumulation sur 512 bits pour Q6_K | −0,92 % | +0,62 % | +0,53 % | Écartée seule |
| Accumulation sur 512 bits pour les deux formats | +2,39 % | +2,71 % | +1,25 % | Retestée en build intégré |
| Trois threads | −5,38 % | −5,98 % | −5,37 % | Écartée |
| Cinq threads | −0,91 % | −1,24 % | +0,15 % | Écartée |
| Six threads | −2,03 % | −2,29 % | −0,79 % | Écartée |

Un essai étend le parcours direct aux CPU AVX2. Les deux unités de
compilation des projections sont construites pour Haswell et liées au
reste du build natif sur le i7. Une paire de 96 tokens par question
donne 24,95 → 25,07, 24,91 → 25,03 et 24,86 → 24,91 tok/s, avec les
mêmes réponses. L’extension reste expérimentale.

### Autres pistes

Deux séries de 96 tokens par question testent une barrière de graphe
avec publication de phase en `release` et attente en `acquire`. Elle donne
−0,63 %, −0,53 % et +0,73 % de débit sur le récit, l’explication et le code
face à la référence. La fusion de la convolution courte à sept coefficients,
des deux portes et de la préparation de l’état donne +2,43 %, −0,18 % et
+0,40 % face au noyau VNNI intégré. Les deux variantes reproduisent les
textes et les nombres de tokens. Elles restent expérimentales.

Un parcours complet des 1,09 Go de tenseurs à 27 tok/s équivaut à
environ 29,5 Go/s de poids. La mesure antérieure de balayage du GGUF
mappé donnait 33,1 Go/s en médiane. Ces ordres de grandeur motivent
l’examen des techniques qui réduisent le volume lu par token.
[Inventaire des poids et balayage](reference-cpu-2026-11-27.md#coût-de-la-lecture-des-poids)

Kinetic évalue une copie compacte de la tête de sortie et borne l’erreur
logit par logit. Pour le LFM3, son rapport estime une économie d’environ
70 Mo de lecture par token et des résultats CPU variables selon les
sessions. L’essai local publié a relevé environ 141 Mio de RSS de plus.
Cette piste demanderait une disposition mappée qui permette de lire les
poids de correction à la demande tout en gardant la validation exacte
du top‑50. Le profil d’acceptation d’un brouillon entraîné pour LFM3
reste aussi déterminant. OpenSet LLM utilise la tête MTP de son modèle
ternaire. Le brouillon du même LFM3 par saut de FFN coûte trop cher face
au décodage normal sur le i7.
[Kinetic, §8.6](https://veloresearch.com/reports/kinetic-technical-report.pdf#page=20) ·
[Essais du brouillon LFM3](lfm3-speculation-cpu.md) ·
[Spéculation chez OpenSet LLM](https://github.com/opensetlabs/openset-llm#performance)

## Mesure du build intégré

Cinq paires de 144 tokens pour chacune de trois questions utilisées
après le choix du noyau. Les exécutions sont séquentielles, avec ordre
inversé selon les paires. Le gain est la médiane des rapports au témoin
calculés dans chaque paire. Le premier token est mesuré à partir de
la soumission de la question, modèle ouvert.

| Réponse | Témoin → VNNI, tok/s | Gain apparié | Premier token, s | RSS maximal, Mio |
| --- | ---: | ---: | ---: | ---: |
| Récit sur une apicultrice | 26,41 → 26,95 | +2,00 % | 0,67 → 0,67 | 1 124,84 → 1 124,71 |
| Journal de transactions d’une base de données | 26,66 → 27,00 | +1,20 % | 0,56 → 0,56 | 1 124,57 → 1 124,52 |
| File de tâches en Rust | 26,66 → 27,00 | +1,28 % | 0,56 → 0,55 | 1 124,57 → 1 124,57 |

Le texte et le nombre de tokens concordent dans les quinze paires.

Quatre autres paires de 144 tokens par question reprennent les trois
questions de référence, avec le même sampler à graine 2026.

| Réponse | Témoin → VNNI, tok/s | Gain apparié | Premier token, s | RSS maximal, Mio |
| --- | ---: | ---: | ---: | ---: |
| Récit sur Mars | 26,61 → 27,00 | +1,66 % | 0,56 → 0,55 | 1 124,49 → 1 124,56 |
| Cache de pages Linux | 26,61 → 26,84 | +0,94 % | 0,605 → 0,605 | 1 124,76 → 1 124,58 |
| Cache LRU en Python | 26,64 → 27,05 | +1,58 % | 0,61 → 0,62 | 1 124,72 → 1 124,55 |

Sur l’ensemble des 27 paires, le gain médian est de **1,57 %**.
Le moteur accélère dans 26 paires et les écarts individuels vont de
−0,04 % à +3,75 %. Le texte et le nombre de tokens concordent dans
les 27 paires. Les médianes de RSS varient d’au plus 0,19 Mio, et
celles du temps au premier token d’au plus 0,01 s.

### Contexte de 8 192 tokens

Une série de 96 tokens par document reprend les deux questions longues
de l’étude du parcours direct, avec le cache Q8_0. La variante en tuiles
sépare le calcul des scores, le softmax et l’accumulation des valeurs.
Elle traite deux tranches de 16 valeurs par bloc dans des registres
réutilisés d’une position à l’autre. Les trois binaires produisent le
même texte et le même nombre de tokens par document.
[Consignes et documents](lfm3-parcours-direct-cpu-2026-11-27.md#contexte-de-8-192-tokens)

| Réponse | Témoin, tok/s | VNNI, tok/s | VNNI et attention par tuiles, tok/s | Premier token témoin → VNNI, s |
| --- | ---: | ---: | ---: | ---: |
| Protocole expérimental, FR | 25,09 | 25,94 (+3,39 %) | 25,98 (+0,15 % face à VNNI) | 15,16 → 16,13 |
| Revue du déploiement, EN | 25,49 | 26,02 (+2,08 %) | 25,88 (−0,54 % face à VNNI) | 14,43 → 14,54 |

Un premier passage avait également comparé le regroupement des valeurs
par tuiles, avec ou sans le traitement séparé des changements de maximum,
et le précalcul du biais des requêtes Q8_0. Les trois variantes avaient
de −0,36 % à +0,48 % d’écart sur le texte français et de +6,59 % à
+7,89 % sur le texte anglais face à un témoin tombé à 23,69 tok/s sur ce
passage. Au contrôle, le témoin anglais atteint 25,49 tok/s. Les
variantes d’attention restent expérimentales.

### Vérifications

Une sonde obtient 67 968 résultats de projection Q4_K et Q6_K
identiques bit à bit au calcul AVX2, sur des vecteurs de 256 à 8 192
entrées et des plages d’une à 37 lignes. Les sources C générées compilent
pour Haswell, Skylake‑AVX512 et Ice Lake. Le désassemblage du build natif
confirme l’usage de `VPDPWSSD` sur registres ZMM.

Les builds terminal et GTK aboutissent. Le module GTK interrompt une
réponse à 24 tokens, poursuit la conversation et répond après une
réinitialisation. La conversation terminal retrouve au deuxième tour la
ville donnée au premier. Le binaire d’accueil X11 a la même empreinte
SHA‑256 qu’avant le changement.

Le benchmark compilé dans le build GTK compare le même backend avec et
sans la nouvelle accumulation, sur une paire de 96 tokens par nouvelle
question. Les débits passent de 25,66 à 26,21 tok/s pour le récit, de
25,84 à 26,25 tok/s pour le journal et de 25,96 à 26,38 tok/s pour le
code Rust (+2,14 %, +1,59 % et +1,62 %). Le texte, le nombre de tokens
et le temps au premier token à la précision mesurée concordent dans
les trois paires.

## Reproduction

Conserver le binaire `mini-inference-bench` avec le parcours direct et
construire le binaire intégré avec les mêmes options CMake.

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
prompt='Write a complete Rust example implementing a task queue with bounded concurrency, graceful shutdown and error propagation using only std. Explain the ownership and synchronization decisions.'
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --context 4096 --seed 2026 \
  --runs 5 --tokens 144 --prompt "$prompt"
```

Les deux autres questions de cette série sont les suivantes.

> Rédige une nouvelle en français sur une apicultrice qui découvre progressivement pourquoi les abeilles d’un village déserté continuent de produire du miel. Fais avancer le récit par des scènes et des dialogues.

> Explain how a write-ahead log lets a relational database recover after an unexpected shutdown. Walk through a concrete transaction, the fsync boundary, and the recovery sequence in detail.
