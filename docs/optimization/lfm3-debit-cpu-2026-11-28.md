# Débit CPU sur réponses naturelles et pistes de novembre 2026

Le témoin est le commit `39af67e`. Tous les essais de génération utilisent
LFM3 1.7B Q4_K_M, llama.cpp b11960 et quatre threads CPU sans affinité imposée.
Le build Release natif utilise GCC 13.3 sous Linux 6.8.0-147 sur un i7-1195G7.
Le portable est sur secteur, avec Intel P-state en mode `powersave` et la
préférence `balance_performance`. Le GGUF est en cache de pages.
Les essais alternent l’ordre témoin/variante. Ils utilisent le sampler
habituel à graine 2026, une conversation à la fois et le temps écoulé
entre les premier et dernier tokens. Chaque consigne demande du texte
original, sans recherche de n-grammes ni spéculation.

## Décompactage des projections Q4_K et Q6_K

Le noyau VNNI charge 32 octets de poids, chacun contenant deux valeurs
de quatre bits. L’instruction GFNI applique deux transformations binaires
dans le même registre de 512 bits. Les 32 octets de la première moitié
fournissent les nibbles bas et ceux de la seconde les nibbles hauts.
Cette instruction remplace le décalage masqué et le AND dans la boucle
interne. La disposition du GGUF, les échelles et l’ordre des calculs
flottants sont conservés. [Guide GFNI d’Intel](https://builders.intel.com/docs/networkbuilders/galois-field-new-instructions-gfni-technology-guide-1-1639042826.pdf)

Trois paires par consigne, 192 tokens par réponse, contexte de 4 096
tokens et cache F16. Toutes les sorties coïncident octet pour octet.

| Réponse | Témoin, médiane et étendue (tok/s) | GFNI, médiane et étendue (tok/s) | Écart des médianes |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 26,31 (25,84–26,43) | 26,49 (26,27–26,50) | +0,68 % |
| Explication du cache Linux | 27,19 (24,02–27,25) | 27,30 (27,23–27,36) | +0,40 % |
| Implémentation d’un LRU | 27,10 (26,89–27,24) | 27,23 (27,20–27,32) | +0,48 % |

Le passage témoin à 24,02 tok/s sur l’explication reste dans le tableau.
GFNI est devant dans huit des neuf paires, avec un écart de 0,05 à
0,43 tok/s dans les sept paires gagnantes hors de ce passage.

Le noyau Q6_K assemble quatre bits bas et deux bits hauts par poids.
GFNI déplace directement les champs hauts et extrait les nibbles
qui nécessitent un décalage. Les registres qui contiennent les deux
champs sont ensuite combinés avec une opération logique.
Deux paires supplémentaires de 192 tokens par consigne comparent
le build GFNI Q4_K au build GFNI Q4_K et Q6_K.

| Réponse | GFNI Q4_K (tok/s) | GFNI Q4_K et Q6_K (tok/s) | Écart des médianes |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 26,47 / 26,12 | 26,41 / 26,49 | +0,59 % |
| Explication du cache Linux | 26,30 / 27,24 | 26,65 / 27,23 | +0,64 % |
| Implémentation d’un LRU | 27,11 / 27,29 | 27,38 / 27,40 | +0,70 % |

Les sorties des six paires coïncident. Une sonde compare les huit
sommes entières sur 65 536 blocs chacun pour Q4_K et Q6_K, avec
octets, échelles et activations variables. Toutes les sommes
coïncident. Les deux changements sont intégrés aux builds qui ciblent
GFNI et AVX-512 VNNI. Le chemin VNNI avec décalages et masques sert
sur les cibles dépourvues de GFNI.

### Débit soutenu du build final

Une paire par réponse, avec inversion de l’ordre entre les deux
questions. Le contexte est de 4 096 tokens. Les deux réponses sont
identiques à leur témoin, octet pour octet. Une seule paire par
question donne un contrôle sur la durée, avec la variabilité du
bureau actif.

| Réponse | Tokens | Réponse entière, témoin → final (tok/s) | Derniers 128 intervalles (tok/s) |
| --- | ---: | ---: | ---: |
| Nouvelle dans un observatoire polaire | 1 025 | 26,79 → 27,08 (+1,08 %) | 27,25 → 26,80 |
| Chapitre sur une file de tâches SQLite et asyncio | 769 | 27,06 → 27,16 (+0,37 %) | 26,79 → 27,01 |

Le premier token varie de +0,02 s sur la nouvelle et de −0,01 s sur
le chapitre. Le RSS maximal varie respectivement de +0,46 Mio et
0 Mio. Les builds terminal et GTK compilent. Le terminal restitue un
détail de la première question au tour suivant. Le lanceur d’accueil
X11 reconstruit est identique octet pour octet au binaire témoin.
Le RSS de l’accueil sous KWin n’a pas été remesuré.

## Attention Q8_0 sur document long

Le prototype conserve les accumulateurs des valeurs en registres
par tuiles de 16 positions, en reprenant le découpage développé pour
F16. Les poids du softmax sont calculés dans le même ordre avant
l’accumulation de la tuile. Le partitionnement entre workers et le
réducteur ggml sont conservés. La sonde compare bit à bit le maximum,
la somme et le vecteur d’accumulation sur 998 400 valeurs, en incluant
des masques troués, des biais finis et des fragments entièrement
masqués. Toutes les valeurs coïncident.

Le budget de 8 192 tokens active le cache Q8_0 dans les deux binaires.
Les réponses de 257 tokens sont identiques dans les trois paires.
Le nombre de tokens en entrée est compté avant le formatage du chat.

| Réponse | Entrée | Témoin (tok/s) | Q8_0 par tuiles (tok/s) |
| --- | ---: | ---: | ---: |
| Plan de test en français | 7 189 | 24,04 / 23,97 | 23,94 / 23,93 |
| Revue d’ingénierie en anglais | 7 568 | 23,66 | 23,80 |

L’écart de RSS maximal reste sous 0,32 Mio dans les trois paires.
Le prototype Q8_0 est écarté. Le faible gain anglais sur un passage
s’accompagne d’un recul sur les deux passages français.

## Compression des poids inspirée de LazyWeights

LazyWeights, révisé le 18 novembre, combine une quantification conçue
pour produire des codes compressibles, un codage Huffman et un
décodeur matériel entre la DRAM et le cache L2. Les résultats publiés
portent sur Jetson et sur des poids préparés pour ce système.
[LazyWeights](https://arxiv.org/abs/2611.17108)

Une sonde lit directement le GGUF local et compte, par tenseur, les
codes de poids sur 4 ou 6 bits après extraction des blocs. Elle
calcule l’entropie de ces histogrammes et la taille d’un code de
Huffman statique par tenseur. Les échelles et les autres tenseurs
gardent leur taille initiale. Le calcul exclut les tables de codage,
les index et les coûts de décompression.

| Format | Tenseurs | Bits par poids (brut → Huffman) | Économie théorique Huffman |
| --- | ---: | ---: | ---: |
| Q4_K | 136 | 4 → 3,8979 | 16,24 Mo |
| Q6_K | 18 | 6 → 5,8077 | 10,97 Mo |

L’économie totale de 27,21 Mo représente 2,49 % des tenseurs et
environ 0,82 ms par token à 33,1 Go/s. La somme des entropies donne
35,00 Mo d’économie pour ce modèle de codage par symbole indépendant.
Le débit de décompression n’a pas été mesuré. Cette piste reste hors
du moteur. L’essai précédent de compression brute par blocs relevait
1,98 % avec Zstandard niveau 1.
[Compression des poids à la lecture](lfm3-cpu-ffn-et-trafic-memoire-2026-11-27.md#compression-sans-perte-des-poids-à-la-lecture)

## Pistes d’architecture publiées en novembre

Le modèle parcourt environ 1,09 Go de tenseurs par token. À 26,5 tok/s,
cela représente 28,9 Go/s de données de poids. Les balayages précédents
du fichier chaud mesuraient 31 à 33 Go/s. Avec un parcours entier par
token, 35 tok/s demanderaient environ 38 Go/s pour les poids seuls.
Le balayage donne un ordre de grandeur distinct du trafic DRAM réel.
[Mesure de la bande passante](reference-cpu-2026-11-27.md#coût-de-la-lecture-des-poids)

**DFlash adapté à LFM3**, publié mi-novembre, exploite les activations
des couches 2, 12 et 23 pour proposer jusqu’à sept tokens en un passage.
Les auteurs publient 1,20× sur un poème après lecture d’un document,
1,28× en chat court et 1,50× en raisonnement sur une Tenstorrent P150,
face à leur moteur avec recherche de n-grammes. Leur brouillon compte
157,3 M de paramètres, soit 314,6 Mo en BF16, et réutilise une partie de
la tête de sortie de LFM3. Le coût du brouillon et les gains ont été
mesurés sur P150 avec leur modèle cible. [Brouillon Lottolabs et résultats](https://huggingface.co/Lottolabs/LFM3-1.7B-DFlash-Drafter#results-on-the-p150)

**G-MTP**, publié le 19 novembre sur Gemma 4, propose de réutiliser
directement les clés et valeurs du modèle cible et de regrouper les
tokens du vocabulaire pour limiter la projection du brouillon. Une
adaptation compacte à LFM3 pourrait réutiliser une couche d’attention
existante et entraîner uniquement la tête de prédiction. La
vérification du GGUF cible et la restauration de ses convolutions
resteraient nécessaires. [Efficient and Robust Drafting with Multi-Token Prediction](https://arxiv.org/abs/2611.25813)

**Wavefront**, publié le 23 novembre, remplace la projection complète
du vocabulaire du brouillon par une projection apprise de faible rang
et affine les propositions en parallèle en tenant compte des tokens
précédents dans le bloc. La réduction de lecture dans le brouillon
est la partie à transposer. Les mesures publiées utilisent des
noyaux CUDA et des modèles Qwen. La taille et le taux d’acceptation
d’une tête réduite pour LFM3 restent à établir.
[Wavefront](https://arxiv.org/abs/2611.31638)

Sur le i7, la sonde du 27 novembre mesurait environ 50 ms pour vérifier
deux positions et 82 ms pour quatre. Avec une hypothèse de 5 ms en
plus par passe pour proposer les tokens et restaurer l’état au besoin,
35 tok/s exigiraient respectivement 1,93 et 3,05 tokens émis par passe.
Le débit réel dépendrait du taux d’acceptation sur récit, explication et
code avec échantillonnage, et du coût de la vérification sur ce même CPU.
À une acceptation de 75 % pour un seul token proposé, viser 35 tok/s
fixe le budget du tour complet à 50 ms, dont 45 ms pour la vérification
sous cette hypothèse. Il faut donc réduire le coût de vérification
de deux positions en même temps que celui de la proposition.
L’adaptation du brouillon reste une piste d’architecture.
[Mesure de la vérification](reference-cpu-2026-11-27.md#coût-dune-vérification-par-blocs)

## Reproduction

Conserver le binaire témoin construit depuis `39af67e` et le passer à
`--reference`. Le premier test utilise le récit sur Mars du script.

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --threads 4 --context 4096 \
  --seed 2026 --runs 3 --tokens 192
```

Pour les deux autres mesures à contexte court, ajouter `--prompt`
avec la consigne correspondante.

> Explique en détail comment fonctionne le cache de pages de Linux. Donne des exemples concrets de lectures et d’écritures, puis explique comment diagnostiquer un ralentissement.

> Write a complete thread-safe LRU cache implementation in Python with type hints, clear comments, examples and tests. Explain which cases the tests cover.

Pour les réponses soutenues, utiliser les mêmes réglages avec
`--max-tokens 1025 --report-every 128` sur le benchmark, puis
`--max-tokens 769 --report-every 128` pour le chapitre. Le benchmark
reçoit l’option `--model "$model"` et une des deux consignes suivantes.

> Écris une longue nouvelle de science-fiction située dans un observatoire polaire abandonné. Une réparatrice de radio y découvre un signal qui semble anticiper ses décisions. Raconte toute la nouvelle, avec des scènes développées, des dialogues et un dénouement. Commence directement la nouvelle.

> Write a detailed engineering chapter on building a reliable local task queue with Python asyncio and SQLite. Explain the schema, transactions, retry policy, stale task recovery, contention, indexes and tests. Include illustrative code for each stage and a practical failure walkthrough.

Pour le test Q8_0, passer `--context 8192 --max-tokens 257
--report-every 64 --seed 2026` au benchmark et utiliser
`/usr/bin/time -f '%M'` pour le RSS maximal. L’entrée française
concatène [les essais FFN](lfm3-cpu-ffn-et-trafic-memoire-2026-11-27.md),
[l’étude de la spéculation](lfm3-speculation-cpu.md) et
[la mesure des réponses longues](lfm3-debit-reponses-longues-2026-11-27.md).
L’entrée anglaise concatène [la référence CPU](reference-cpu-2026-11-27.md)
et [l’étude de la projection de sortie](lfm3-cpu-vnni-et-projection-2026-11-27.md).
Les consignes suivantes terminent les documents respectifs.

> Rédige un plan de test détaillé pour valider ce moteur d’inférence en production sur un ordinateur embarqué. Déduis des résultats une stratégie pour le premier token, le débit d’une longue réponse et la mémoire. Illustre chaque choix par un exemple réaliste et explicite les limites.

> Write a detailed engineering review for a developer taking over this project. Use the evidence above to explain which optimizations to keep, how to reproduce them, and which experimental results depend on the workload. Include a deployment example and an investigation plan.
