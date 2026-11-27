# Débit de décodage de LFM3 et répartition des projections CPU

27 novembre 2026. Le témoin est le commit `7b7fd5b`, qui inclut la
présélection du sampler. Les essais utilisent exclusivement LFM3 1.7B
Q4_K_M sur un Core i7-1195G7 avec Linux 6.8.0-147-generic, GCC 13.3 et
llama.cpp b11960. Le GGUF est chaud dans le cache de pages. Le benchmark
Release natif emploie le contexte par défaut de 4 096 tokens, quatre
threads automatiques, aucune affinité imposée et l’échantillonnage
habituel avec la graine 2026. Le bureau reste actif.

Le débit est mesuré entre le premier et le dernier token. Le temps au
premier token part de la soumission de la question, modèle chargé. Le
RSS maximal provient de `/usr/bin/time`. Les trois questions demandent
un récit sur Mars, une explication du cache de pages Linux et une
implémentation de cache LRU en Python. Les textes des questions figurent
dans la [référence CPU](reference-cpu-2026-11-27.md#reproduire-la-mesure-de-référence).

## Mesure initiale

Trois passages par question, avec 128 tokens chacun, avant la construction
des prototypes.

| Réponse | Débits, tok/s | Médiane, tok/s | Premier token médian, s |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 23,84 / 23,95 / 24,50 | 23,95 | 0,56 |
| Cache de pages Linux | 23,96 / 23,92 / 24,63 | 23,96 | 0,60 |
| Cache LRU en Python | 23,71 / 23,75 / 23,64 | 23,71 | 0,61 |

Une sonde logicielle chronomètre le thread principal sur 64 tokens de
l’explication, après huit évaluations. Les 154 projections par token
occupent environ 38,4 ms, plus 1,25 ms dans la barrière qui les suit.
L’attention occupe 0,59 ms, les RMSNorm 0,32 ms et les SwiGLU 0,19 ms,
barrières comprises. L’attente à une barrière de projection inclut le
temps pendant lequel les autres threads terminent le calcul. Ces mesures
isolent des ordres de grandeur. Les compteurs matériels de `perf` sont
inaccessibles dans la session.

## Répartir les dernières lignes des projections

Pour une seule activation en Q4_K ou Q6_K, avec au moins 2 048 lignes et
quatre threads, chaque thread commence par une plage contiguë de poids.
Les plages couvrent environ sept huitièmes des lignes. Chaque thread qui
termine sa plage prend le groupe suivant dans la partie restante. Les
bornes sont alignées à 16 lignes, avec des groupes d’au moins 32 lignes.
Les threads calculent les mêmes produits scalaires sur des sorties
indépendantes. La branche est réservée au chemin x86 non-NUMA et ne
s’applique ni au préremplissage par lot ni aux grandes tailles de pool.
L’idée vient de l’ordonnancement guidé, qui combine des groupes initiaux
larges avec une distribution dynamique du travail restant.
[Ordonnancement OpenMP](https://www.openmp.org/spec-html/5.1/openmpsu48.html)

## Dérouler les boucles de superblocs

Le build GCC x86 avec AVX-512F demande un déroulage par quatre dans les
boucles externes Q4_K × Q8_K et Q6_K × Q8_K. Chaque itération traite le même
superbloc de 256 poids avec les mêmes opérations et le même ordre
d’accumulation dans chaque lane SIMD. En pratique, le compilateur peut placer
les chargements et les opérations de plusieurs blocs côte à côte. Le
GGUF reste mappé directement. Cette piste reprend la spécialisation du
noyau par disposition des poids, présente dans T-MAC et dans les noyaux
par panneaux d’OpenSet. L’essai conserve ici la disposition GGUF d’origine.
[T-MAC](https://www.microsoft.com/en-us/research/publication/t-mac-cpu-renaissance-via-table-lookup-for-low-bit-llm-deployment-on-edge/) · [Noyaux par panneaux OpenSet](https://github.com/opensetlabs/openset-llm/blob/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/kernels/x1-q4k.inc)

Deux séries de 64 tokens par question, ordre alterné. Chaque écart est
la médiane des écarts appariés. Les variantes reproduisent les 30 sorties
et nombres de tokens.

| Variante | Récit | Explication | Code | Décision |
| --- | ---: | ---: | ---: | --- |
| Partage du dernier huitième | +1,89 % | +3,57 % | +2,18 % | Retenu pour la combinaison |
| Partage de la deuxième moitié | +0,74 % | +2,23 % | +0,59 % | Écarté |
| Partage du dernier huitième sur la projection de vocabulaire seule | −0,40 % | −0,08 % | −0,04 % | Écarté |
| Déroulage par deux | −0,84 % | +0,36 % | −0,47 % | Écarté |
| Déroulage par quatre | +3,94 % | +4,69 % | +3,31 % | Retenu pour la combinaison |

## Mesure du binaire final

Cinq paires alternées de 128 tokens par question. Le tableau compare les
médianes. Le pourcentage donne la médiane des écarts au sein des paires.

| Réponse | Témoin, tok/s | Variante combinée, tok/s | Écart apparié | Premier token, s | RSS maximal, Mio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Récit sur Mars | 24,52 | 26,05 | +6,00 % | 0,56 → 0,55 | 1 124,22 → 1 124,19 |
| Cache de pages Linux | 24,51 | 26,09 | +6,34 % | 0,61 → 0,61 | 1 124,14 → 1 124,45 |
| Cache LRU en Python | 24,48 | 26,09 | +6,58 % | 0,63 → 0,62 | 1 124,26 → 1 124,56 |

La variante est plus rapide dans les 15 paires, avec des écarts de
+4,97 à +8,38 %. Les textes et les nombres de tokens coïncident dans les
15 paires. Le temps médian au premier token varie de 0 à 10 ms et le RSS
maximal médian de −0,03 à +0,31 Mio selon la question. Le partage des
dernières lignes et le déroulage par quatre sont activés par défaut dans
leurs chemins CPU respectifs. Les débits du tableau concernent ce CPU et
ce compilateur.

Deux nouvelles questions ont produit les mêmes 192 tokens avec la
graine 77. Sur un passage par version, l’explication d’un filtre RC est
passée de 23,89 à 25,30 tok/s et les conseils sur le levain de 23,87 à
25,28 tok/s. Le récit sur Mars a également produit les mêmes 64 tokens
en mode glouton avec trois threads, de 22,50 à 24,05 tok/s. Avec trois
threads, seul le déroulage des superblocs est actif.

Les vérifications locales ont comparé bit à bit 20 480 produits
scalaires et 96 projections, dont des projections avec un nombre de
lignes non aligné. Les deux sources générées passent le contrôle de
compilation pour Haswell (AVX2). Les builds terminal et GTK aboutissent.
Le binaire d’accueil X11 conserve la même somme SHA-256. Un essai du
moteur a interrompu un flux après 24 tokens, repris la conversation,
puis vérifié la remise à zéro du contexte.

## Autres essais

Deux séries de 96 tokens par question pour chaque variante. La dernière
colonne donne la décision prise après comparaison des débits et du texte.

| Variante | Récit | Explication | Code | Décision |
| --- | ---: | ---: | ---: | --- |
| Convolution récurrente OpenSet adaptée à sept coefficients | +8,74 % | +0,21 % | +0,27 % | Texte divergent sur le récit et l’explication |
| Convolution fusionnée avec les arrondis du témoin sur ce build | +1,47 % | −0,14 % | +1,93 % | Écartée. Dépend des choix de contraction de GCC |
| Barrière atomique acquire/release | −1,57 % | −0,60 % | +1,09 % | Écartée |
| Réutilisation du plan CPU par ID de graphe | +7,59 % | −0,39 % | −0,57 % | Écartée |
| Prélecture de 4 Kio au début de la plage de chaque worker | +8,64 % | −1,53 % | +1,26 % | Écartée |
| Répartition d’une ligne SwiGLU entre threads | +1,41 % | −0,02 % | +0,20 % | Écartée |
| Copie anonyme du fichier en pages de 4 Kio | −1,71 % | −1,26 % | −1,05 % | Écartée |
| Copie anonyme du fichier avec `MADV_HUGEPAGE` | +2,24 % | +0,59 % | +1,05 % | Écartée. Le système doit garder les poids en mémoire anonyme |

Dans la série convolution, plan et prélecture, un témoin du récit est
descendu à 21,04 tok/s contre 23,87 dans l’autre paire. Les écarts du
récit combinent donc deux conditions de débit distinctes. Le code de
convolution fusionne le produit des portes, la mise à jour de l’état et
le filtre à sept coefficients. La correction inspecte l’ordre généré
par GCC et arrondit séparément les produits avant l’addition
pour les quatre premiers coefficients, puis des FMA à la fin selon le code
machine du témoin. L’expérience de barrière retire la deuxième opération
atomique de lecture-modification-écriture et publie une génération par
un store release. La nouvelle sonde lit le GGUF directement dans la
mémoire anonyme. Le RSS maximal du processus reste autour de 1 124 Mio,
alors que la [sonde précédente](lfm3-cpu-ffn-et-trafic-memoire-2026-11-27.md#grandes-pages-pour-les-poids)
rendait aussi le fichier mappé résident. La copie demande du travail au
chargement et des pages privées pendant le décodage. Le noyau Linux
testé ne configure pas les grandes pages en lecture seule pour les
fichiers sur ce système de fichiers.
[Convolutions et état OpenSet](https://github.com/opensetlabs/openset-llm/blob/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/patches/0002-k6-decode-state-fusions.patch) · [Barrières à inversion de phase](https://www.cs.rochester.edu/research/synchronization/pseudocode/ss.html)

## Reproduire

Conserver comme `reference` le binaire `mini-inference-bench` au commit
`7b7fd5b`. Construire la même cible en Release natif pour la version
modifiée. Exécuter la commande pour chaque question citée dans la
référence CPU, avec `--prompt` pour les deux questions autres que le récit.

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --context 4096 --seed 2026 \
  --runs 5 --tokens 128
```
