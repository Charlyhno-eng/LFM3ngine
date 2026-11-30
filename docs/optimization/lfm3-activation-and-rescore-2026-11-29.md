# Préparation des activations et recalcul des scores LFM3

Les essais partent de `f1d9567`, avec la présélection du vocabulaire à
2 bits par blocs de 256 poids. Ils utilisent le GGUF LFM3 1.7B Q4_K_M
sur l’Intel Core i7-1195G7 sous Linux, sur secteur. Les binaires de
`mini-inference-bench` sont compilés en Release avec GCC 13.3, les
instructions natives et llama.cpp b11960. Toutes les réponses utilisent
quatre threads, le sampler par défaut, un budget de contexte de 4 096
tokens et les pages du GGUF déjà en cache. Les essais d’une série se
suivent et l’ordre des binaires alterne. Le débit exclut le premier
token. Le texte est comparé à l’octet près.

## Quantification des activations

Avant les projections Q4_K et Q6_K, le moteur représente les activations
en blocs Q8_K de 256 valeurs. Le prototype AVX-512 cherche la plus grande
valeur absolue du bloc, reprend le signe de la première occurrence en
cas d’égalité et vectorise l’arrondi puis les sommes de 16 valeurs. Il
garde des opérations séparées pour la multiplication et l’arrondi.
Le test a vérifié les valeurs, les facteurs d’échelle et les sommes de
117 000 blocs par comparaison avec le code scalaire, avec des blocs
nuls, des ex æquo et des entrées proches des seuils d’arrondi.

| Largeur de la ligne | Référence, µs | AVX-512, µs | Réduction du temps |
| --- | ---: | ---: | ---: |
| 2 048 | 1,815 | 0,456 | −74,9 % |
| 7 680 | 7,891 | 2,029 | −74,3 % |

Ce microbenchmark mesure une ligne complète sur un seul thread. Dans le
moteur, la préparation se répartit entre les workers et son coût
s’ajoute aux lectures des matrices de poids. Les trois premiers essais
de 128 tokens donnent +0,96 % en médiane. La confirmation utilise deux
graines par consigne et 192 tokens par réponse.

Les douze paires de confirmation donnent −1,33 % en médiane
(−10,89 % à +1,43 %). Le temps total augmente de 0,71 % en médiane. Les
douze textes sont identiques. Le noyau est écarté au vu de son effet
mesuré sur le décodage. Le gain du microbenchmark porte sur une fraction
du travail nécessaire à la génération d’un token.

## Localité des poids du vocabulaire

Une fois le vocabulaire présélectionné, chaque worker recalcule jusqu’à
512 scores avec les poids Q6_K. Le prototype avec bitmap lit les lignes
sélectionnées dans l’ordre de leurs adresses. Une deuxième variante
précharge les lignes quatre positions en avance. La troisième conserve
l’ordre du tas de candidats et ajoute uniquement le préchargement.

| Variante | Débit apparié médian, trois réponses de 128 tokens | Étendue |
| --- | ---: | ---: |
| Bitmap | +0,00 % | −7,72 % à +2,22 % |
| Bitmap et préchargement | −0,79 % | −0,90 % à +3,26 % |
| Ordre du tas et préchargement | +2,95 % | −3,45 % à +3,23 % |

L’instrumentation de l’explication Linux mesure le recalcul des scores
à 271 µs par token pour le worker principal de référence, contre 254 µs
avec le préchargement dans l’ordre du tas et 255 µs en ajoutant le
bitmap. Le coût de la présélection varie aussi entre ces passages.
Les neuf réponses correspondent à l’octet près.

Sur trois nouvelles paires de 160 tokens, le préchargement dans
l’ordre du tas donne +0,55 % en médiane, avec des écarts de −1,36 %
à +0,65 %. Le temps total baisse de 0,15 % en médiane. Les trois
variantes sont écartées.

## Deux projections et leur activation dans une seule opération

Pour les couches denses, les projections gate et up lisent la même
activation. Le prototype la quantifie une fois, traite les deux
projections par tuiles de 64 lignes puis applique SwiGLU aux résultats.
Il utilise les mêmes produits scalaires et la même fonction SwiGLU
que le moteur. La fusion s’applique aux projections Q4_K de la forme
attendue de LFM3 pendant le décodage à quatre threads.

| Variante | Débit apparié médian, trois réponses de 128 tokens | Étendue |
| --- | ---: | ---: |
| Fusion, tuiles de 64 | +3,18 % | +0,30 % à +5,31 % |
| Fusion, tuiles de 256 | −1,19 % | −3,61 % à +2,84 % |
| Fusion, tuiles de 64, avec Q8_K AVX-512 | +2,93 % | −0,92 % à +3,25 % |

Les neuf réponses correspondent à l’octet près. Les trois consignes
portent sur l’éviction de pages mémoire sous Linux, un récit autour
d’un phare et une file de tâches Python avec SQLite.

| Réponse de 192 tokens | Référence, tok/s | Fusion par 64, tok/s | Variation |
| --- | ---: | ---: | ---: |
| Éviction des pages mémoire sous Linux | 27,08 | 27,60 | +1,92 % |
| Récit de l’horlogère et du phare | 28,52 | 27,41 | −3,89 % |
| File de tâches Python et SQLite | 27,96 | 27,98 | +0,07 % |
| Diagnostic des pertes de chaleur d’une maison | 28,54 | 27,95 | −2,07 % |
| Tampon circulaire en C11 | 28,23 | 27,59 | −2,27 % |
| Récit en espagnol sur la récupération d’eau | 28,02 | 27,84 | −0,64 % |

Le débit apparié médian de confirmation baisse de 1,35 %. Le temps
total augmente de 0,91 % en médiane. Les six réponses restent
identiques et le pic de mémoire résidente varie de moins de 0,4 Mio.

Un binaire instrumenté alterne les chemins par blocs de 24 tokens
au sein d’une même réponse, avec les deux premiers tokens de chaque
bloc exclus de la mesure. Le chronomètre couvre le calcul du modèle.
Sur trois réponses de 192 tokens, la fusion par 64 donne −1,69 %
en médiane et le partage du dernier huitième des lignes entre
workers donne +0,85 % (−2,75 % à +1,35 %). La préparation AVX-512
des blocs Q8_K donne −0,10 %. Les variantes de fusion sont écartées.

## Sélection des tokens par groupes de huit

Le sampler parcourt les scores du vocabulaire pour alimenter le
tas des meilleurs candidats. La version AVX2 compare huit scores
au seuil courant à la fois. Elle examine ensuite les candidats
survivants dans l’ordre d’origine et vérifie de nouveau le seuil
du tas avant chaque insertion. Le seuil peut monter quand un
meilleur score entre dans le tas. Les NaN déclenchent le même
repli vers le sampler complet. Le tri, la pénalité de répétition,
la température et le tirage sont communs aux deux variantes.

Les premiers essais de 160 tokens passent de 27,52 à 28,79 tok/s
sur Linux, de 27,58 à 28,53 sur le récit et de 27,86 à 28,44 sur
le code. Le gain apparié médian est de 3,44 %. Les trois réponses
correspondent à l’octet près. Un test de correction compare aussi
256 paires de tas identiques après le balayage, avec scores égaux,
vocabulaire dense ou clairsemé, et 32 replis dus à des NaN.

Sur les mêmes scores réels, l’instrumentation compare les deux
balayages dans un ordre alterné avant de procéder au tirage. Sur
128 étapes à quatre threads, avec la projection de vocabulaire
accélérée, la préparation de la liste passe de 81,5 à 43,0 µs en
moyenne. À trois threads, avec tous les scores disponibles, elle
passe de 86,2 à 48,7 µs sur 128 étapes. Les deux chemins donnent
les mêmes candidats et le même classement sur les 256 étapes.
L’économie isolée est d’environ 38 µs sur un token qui prend
environ 36 ms dans les essais à quatre threads.

| Réponse de 160 tokens | Référence, tok/s | Balayage AVX2 intégré, tok/s | Variation |
| --- | ---: | ---: | ---: |
| Éviction des pages mémoire sous Linux | 28,31 | 28,35 | +0,14 % |
| Récit de l’horlogère et du phare | 28,70 | 27,36 | −4,67 % |
| Diagnostic des pertes de chaleur d’une maison | 28,01 | 28,47 | +1,64 % |
| Tampon circulaire en C11 | 27,89 | 28,72 | +2,98 % |

Le débit apparié médian de confirmation augmente de 0,89 %. Le
temps total baisse de 0,90 % en médiane, le pic de RSS varie de
moins de 0,3 Mio et le premier token se situe entre −0,02 et +0,03 s
de la référence. Les quatre réponses concordent à l’octet près.
Les variations entre paires dépassent l’économie isolée du
balayage. La mesure de bout en bout donne donc un ordre de
grandeur pour ces essais.

Le balayage AVX2 est intégré. Il s’active automatiquement lorsque
l’architecture, le compilateur et le processeur disposent du chemin
AVX2. Les autres builds et processeurs utilisent le balayage scalaire.
Le test de `./build/mini-inference` sans arguments ni variables
`MINI_*` vérifie le chargement à la première question, une réponse
qui réutilise le premier tour puis une réponse après `/new`.
Une autre paire avec deux tours de 160 tokens sur les tampons
circulaires donne 27,78 → 27,17 tok/s au premier tour et 27,16 →
27,66 au second. Le débit combiné varie de −0,20 %. Les deux tours
sont identiques à l’octet près.

Les mesures brutes et prototypes sont dans
`/tmp/mini-lfm3-locality/` et `/tmp/mini-lfm3-more/`.
