# Présélection du vocabulaire LFM3 et traitement du cache d’attention

Le comparatif part de la version `f1d9567`, avec une projection à 2 bits
par blocs de 256 poids. Elle présélectionne 2 048 tokens du vocabulaire
et recalcule leurs scores avec les poids Q6_K.

## Protocole

Les essais utilisent le GGUF LFM3 1.7B Q4_K_M sur l’Intel Core i7-1195G7
sous Linux, sur secteur. Les binaires utilisent llama.cpp b11960 et GCC
13.3 en Release avec les instructions natives. Le benchmark génère des
réponses naturelles à quatre threads avec le sampler par défaut et les
pages du GGUF en cache. Les mesures sont séquentielles. Le benchmark
mesure le débit après le premier token. GNU `time` mesure le temps
total et le pic de mémoire résidente. Les sorties sont comparées par
SHA-256 pour chaque consigne et graine.

## Tables de produits pour la projection à 2 bits

Chaque position de l’activation est utilisée pour les 128 000 entrées du
vocabulaire. Le prototype précalcule les sommes possibles pour chaque
groupe de quatre valeurs d’activation, puis traite 16 entrées du
vocabulaire en parallèle avec AVX-512 VBMI et VNNI. Il conserve les
niveaux et les facteurs d’échelle de la projection à 2 bits ainsi que
les 2 048 candidats vérifiés en Q6_K. Il utilise une table supplémentaire
pour les sommes qui dépassent un octet. Les 16 384 produits scalaires
entiers testés correspondent au calcul de référence, y compris pour les
activations extrêmes. L’ordre des opérations flottantes change.

Un premier essai à 112 tokens donne +1,41 % en médiane sur trois
consignes (+1,06 % à +1,53 %). Le profilage sur l’explication Linux
mesure 2,75 → 2,61 ms par étape pour le calcul approché et la sélection.
Sur six réponses de 192 tokens, le gain médian du prototype descend
à +0,55 %, avec des variations de −11,09 % à +7,53 %. Les neuf paires
donnent les mêmes réponses.

La version compilée dans le dépôt a fait l’objet de six autres paires
au contexte par défaut de 4 096 tokens. Chaque réponse compte 192
tokens. L’ordre des binaires alterne d’une consigne à l’autre.

| Réponse | Référence, tok/s | Table de produits, tok/s | Variation |
| --- | ---: | ---: | ---: |
| Éviction des pages mémoire sous Linux | 27,63 | 26,86 | −2,79 % |
| Récit de l’horlogère et du phare | 27,71 | 27,50 | −0,76 % |
| File de tâches Python et SQLite | 25,11 | 29,11 | +15,93 % |
| Diagnostic des pertes de chaleur d’une maison | 30,94 | 26,99 | −12,77 % |
| Tampon circulaire en C11 | 24,94 | 28,42 | +13,95 % |
| Récit en espagnol sur la récupération d’eau | 28,26 | 28,14 | −0,42 % |

Les six textes correspondent à l’octet près. Le débit apparié médian
baisse de 0,59 % et le temps total augmente de 0,38 %. Le pic de
mémoire résidente reste à moins de 0,1 Mio de la référence. Le débit de
la référence varie fortement entre passages. Deux réponses prolongées
à 320 tokens donnent 28,65 → 28,75 tok/s pour le récit (+0,35 %) et
28,01 → 28,33 tok/s pour le code (+1,14 %), avec les mêmes textes.
La table de produits est écartée au vu de la dispersion des mesures.

## Projection à 1 bit

La variante à 1 bit représente le signe de chaque poids et ajuste
l’amplitude à la moyenne des valeurs absolues du bloc. La projection
occupe 33,20 Mio au lieu de 64,45 Mio. La variante avec accumulation SIMD
sur 512 bits conserve 2 048 candidats et économise environ 31 Mio de
mémoire résidente. Le profilage sur l’explication Linux mesure 1,28 ms
par étape pour le calcul approché et la sélection, contre 2,49 ms pour
la référence. Sur trois réponses de 128 tokens, elle donne les résultats
suivants.

| Réponse | Référence, tok/s | Projection à 1 bit, tok/s | Variation |
| --- | ---: | ---: | ---: |
| Éviction des pages mémoire sous Linux | 26,33 | 27,39 | +4,03 % |
| Récit de l’horlogère et du phare | 27,11 | 28,78 | +6,16 % |
| File de tâches Python et SQLite | 27,96 | 28,07 | +0,39 % |

Les réponses correspondent à l’octet près. Pour vérifier la couverture
au-delà du texte échantillonné, le benchmark instrumenté a calculé les
128 000 scores Q6_K à chaque étape de trois réponses de 64 tokens. Il
compare les tokens les mieux classés par ces scores avec les candidats
retenus par la projection avant la pénalité de répétition. Le passage à
1 bit écarte davantage de candidats bien classés, y compris en recalculant
jusqu’à trois fois plus de scores Q6_K. La projection à 1 bit et les
formats mixtes sont écartés.

| Présélection | Candidats vérifiés en Q6_K | Top 1 écartés sur 192 | Top 50 écartés sur 9 600 | Top 114 écartés sur 21 888 |
| --- | ---: | ---: | ---: | ---: |
| Référence à 2 bits | 2 048 | 0 | 0 | 28 |
| 1 bit | 2 048 | 0 | 82 | 699 |
| 1 bit | 4 096 | 0 | 25 | 234 |
| 1 bit | 6 144 | 0 | 10 | 110 |
| 2 bits sur les quatre premiers blocs, 1 bit sur les suivants | 2 048 | 0 | 7 | 109 |
| 1 bit sur les quatre premiers blocs, 2 bits sur les suivants | 2 048 | 0 | 28 | 292 |

## Conversations avec cache Q8_0

Le prototype accumule les valeurs de 32 positions du cache dans des
registres SIMD. Les essais utilisent un budget de 8 192 tokens et des
questions sur les documents du projet. Chaque réponse génère 192
tokens. Les trois paires correspondent à l’octet près.

| Réponse | Référence, tok/s | Accumulation par 32 positions, tok/s | Variation |
| --- | ---: | ---: | ---: |
| Guide de prise en main | 27,13 | 26,99 | −0,52 % |
| Analyse des optimisations CPU | 25,26 | 25,17 | −0,36 % |
| Guide de diagnostic | 26,21 | 26,14 | −0,27 % |

Le prototype est écarté. Sur ces trois paires, le temps total varie
de +0,08 à +0,76 s et le pic de mémoire résidente varie de −0,39 à
−0,01 Mio.

## Autres essais de projection

| Variante | Écart apparié médian | Décision |
| --- | ---: | --- |
| Présélection à 1 bit, puis rescorage à 2 bits de 8 192 candidats | +0,43 % sur trois paires | Écartée |
| Projection à 1 bit par blocs de 128 poids, 4 096 candidats | −0,33 % sur trois paires | Écartée |
| Réduction SIMD plus courte des sommes entières | +0,44 % sur six paires | Écartée, variations de −7,15 % à +6,56 % |
| Réduction SIMD et activations alignées | +0,62 % sur six paires | Écartée, variations de −7,51 % à +19,31 % |

Les essais à trois paires utilisent 112 tokens par réponse. Les essais
à six paires en utilisent 192. Tous reproduisent le texte de leur
référence. La table de produits, les formats à 1 bit et l’accumulation du
cache d’attention restent des prototypes. Les deux gains précédents,
la projection du vocabulaire à 2 bits et les blocs de 256 poids, restent
activés avec la commande de base.

Les scripts, les prototypes et les résultats bruts de cette campagne
sont dans `/tmp/mini-lfm3-more/`.
