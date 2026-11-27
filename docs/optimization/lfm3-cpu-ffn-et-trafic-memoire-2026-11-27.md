# Lectures des FFN, tailles de pages et contexte long de LFM3 sur CPU

27 novembre 2026. Essais sur le GGUF LFM3 1.7B Q4_K_M d’origine, une
conversation à la fois, quatre threads sur un Core i7-1195G7. Les
prototypes ont été compilés hors du dépôt. Build Release natif avec
GCC 13.3.0 et llama.cpp b11960, sans spéculation. Le blob de
`src/engine.c` du témoin est
`d3d39644cb40cb05b874ce0684cb0bd2ff73be97`. Le modèle était en cache
de pages. Les consignes demandent un récit, une explication ou une
implémentation de cache en Python. [Questions de référence](reference-cpu-2026-11-27.md)

## Mesure initiale

Trois passages de 192 tokens par question, contexte de 4 096 tokens.
Le récit et le code utilisent greedy. L’explication utilise la graine
2026 avec le sampler standard. Le temps par token est l’inverse du débit
médian entre les premier et dernier tokens.

| Réponse | Médiane et étendue, tok/s | ms/token |
| --- | ---: | ---: |
| Récit sur Mars | 21,86 (21,33–21,88) | 45,75 |
| Explication du cache de pages Linux | 21,04 (20,98–21,25) | 47,53 |
| Cache LRU en Python | 21,77 (21,04–21,96) | 45,93 |

Les références alternées plus tard dans la session ont atteint
22–24 tok/s sur la plupart des passages. Les variations de cette
session rendent les comparaisons par paires plus informatives qu’une
comparaison avec la mesure initiale. La température CPU au lancement
ou à la fin des premières mesures allait de 58 à 68 °C.

## Projections gate et up exécutées ensemble

Les deux projections Q4_K de chaque FFN partent de la même activation.
Le prototype les distribue en une seule opération aux quatre workers.
Chaque worker quantifie l’activation une fois dans un buffer local et
lit une plage contiguë d’une des deux matrices. Les mêmes produits
Q4_K × Q8_K produisent les deux vecteurs avant SwiGLU. Ce plan économise
des barrières. Dans le témoin, les quatre workers parcourent une
matrice à la fois. Le prototype répartit leurs lectures entre les deux.

Trois paires de 112 tokens par question avec alternance de l’ordre.
Une compilation du banc d’analyse a chevauché le début de la première
série. Les deux paires suivantes confirment la baisse sur le récit.
Les textes des neuf paires coïncident octet par octet.

| Réponse | Référence, tok/s | Projections regroupées, tok/s | Variation médiane par paire |
| --- | ---: | ---: | ---: |
| Récit | 23,54 | 22,71 | −4,50 % |
| Explication | 22,69 | 22,19 | −0,57 % |
| Code | 22,46 | 23,19 | +1,54 % |

Variante écartée. Elle lit toujours les 424,7 Mo des projections
`gate` et `up` par token. La réduction du nombre de synchronisations
n’a pas apporté de gain reproductible sur les trois charges.

## Grandes pages pour les poids

Deux triplets de 112 tokens sur le récit, dans l’ordre inverse au second
passage. Le témoin mappe le fichier en lecture seule. Les deux copies
anonymes ont le même alignement et utilisent respectivement des pages de
4 Kio et des pages transparentes de 2 Mio. L’appel `MADV_COLLAPSE`
réussit dans les deux passages de la variante 2 Mio.

| Stockage | Les deux débits, tok/s | Médiane, ms/token | RSS maximal médian |
| --- | ---: | ---: | ---: |
| Fichier mappé | 23,38 / 23,12 | 43,01 | 1 125 Mio |
| Copie, pages de 4 Kio | 22,59 / 22,95 | 43,92 | 2 171 Mio |
| Copie, pages de 2 Mio | 24,15 / 23,29 | 42,16 | 2 171 Mio |

Les textes coïncident. Les grandes pages atteignent environ +2 % par
rapport au fichier mappé sur ces deux passages. Le fichier et sa copie
sont tous deux résidents pendant le chargement dans ce prototype.
Variante écartée. Le gain observé sur une question et deux passages est
faible pour un pic supplémentaire d’environ 1 Gio.

## Lecture sélective des FFN

La sonde capture les valeurs de `gate`, les activations après SwiGLU
et les entiers Q8_K fournis à `down`. Elle analyse 32 positions
consécutives et 24 couches par question, soit 2 304 vecteurs de
7 680 composantes au total.

| Mesure, médianes par question | Récit | Explication | Code |
| --- | ---: | ---: | ---: |
| Composantes Q8_K exactement nulles | 7,71 % | 7,60 % | 7,76 % |
| Paires de composantes contiguës exactement nulles | 0,76 % | 0,76 % | 0,78 % |
| Groupes de 32 composantes exactement nuls | 0 % | 0 % | 0 % |
| Erreur L2 en retirant la moitié des composantes les plus faibles après SwiGLU | 12,12 % | 12,17 % | 11,87 % |
| Erreur L2 en décidant à partir de `gate` seul, composante par composante | 28,39 % | 28,77 % | 27,37 % |
| Erreur L2 en décidant à partir de `gate` seul, groupes de 32 | 57,20 % | 57,26 % | 57,19 % |

L’erreur est la norme du signal supprimé divisée par celle de la sortie
SwiGLU avant la projection `down`. Elle ne mesure pas la qualité du
texte. Les zéros sont dispersés. Un noyau qui saute uniquement les
blocs intégralement nuls ne réduit donc guère le trafic. La sélection
par `gate` devait permettre de sauter à la fois des lignes de `up`
et les colonnes correspondantes de `down`. Son erreur aux tailles
compatibles avec le format rend cette version peu prometteuse.
La sonde ne change aucun calcul du moteur.

Une seconde sonde estime l’importance de chaque composante de `up` à
partir de deux questions et teste la troisième. Elle multiplie ce poids
par l’activation courante de `gate` avant de sélectionner les groupes.
Au retrait d’un quart des groupes contigus de 32, l’erreur L2 médiane
reste entre 37,36 et 37,77 %. Le retrait de la moitié des composantes
prises individuellement donne encore 27,86 à 28,98 %. Cette calibration
est écartée pour le moteur principal. La disposition des blocs GGUF et
la taille du signal retiré limitent le bénéfice attendu.

## Cache d’attention sur contexte long

Une question de synthèse suit la concaténation de trois documents du
dépôt consacrés à la mémoire, au débit et à la spéculation. Le tokenizer
compte 6 200 tokens avant la mise en forme du chat. Le benchmark utilise un
contexte de 8 192 tokens et génère 96 tokens à la graine 2026.

Le témoin conserve les clés et les valeurs en F16. La seconde variante
les stocke en Q8_0. Deux paires alternées mesurent un gain de 11,4 % et
15,9 % en décodage Q8_0. Le cache quantifié économise 64 Mio de RSS
maximal en médiane et ajoute près de 30 s avant le premier token.
Le texte est reproductible pour chaque configuration et varie entre les
deux formats. Cette comparaison à graine fixée ne mesure pas la qualité
des réponses. Sur les trois questions courtes, le premier passage Q8_0
donne 21,06 / 21,68 / 17,76 tok/s contre 21,28 / 21,89 / 24,59 en F16.

| Cache | Débits longs, tok/s | Médiane, ms/token | Premier token médian | RSS maximal médian |
| --- | ---: | ---: | ---: | ---: |
| F16 | 15,86 / 15,59 | 63,59 | 35,11 s | 1 260 Mio |
| Q8_0 | 17,67 / 18,07 | 55,96 | 64,86 s | 1 196 Mio |

Le backend CPU prend le chemin d’attention par tuiles pour le
préremplissage F16 et traite le Q8_0 par requête individuelle. Ce
changement de noyau motive une variante qui déquantifie K et V par tuile
au fur et à mesure et réutilise la multiplication existante. Le chemin
Q8_0 de décodage à une position garde son implémentation.

Un premier passage du prototype sur la synthèse donne 17,24 tok/s, un
premier token à 34,63 s et 1 196 Mio de RSS maximal. Deux paires de
confirmation inversent l’ordre des configurations entre les questions.
La seconde question demande une revue d’ingénierie en anglais sur le
même document. Elle compte 6 195 tokens avant la mise en forme du chat.

| Question | Débit F16 → Q8_0 par tuile | Temps par token | Premier token | RSS maximal |
| --- | ---: | ---: | ---: | ---: |
| Synthèse en français | 16,08 → 17,79 tok/s (+10,6 %) | 62,19 → 56,21 ms | 36,03 → 33,62 s | 1 260 → 1 196 Mio |
| Revue en anglais | 15,89 → 17,72 tok/s (+11,5 %) | 62,93 → 56,43 ms | 35,63 → 35,59 s | 1 260 → 1 196 Mio |

Le temps total des 96 tokens, chargement compris, passe de 42,22 à
39,25 s pour la synthèse et de 41,90 à 41,22 s pour la revue. Le texte
Q8_0 par tuile de la synthèse est identique sur ses deux passages et
diffère des sorties F16 et Q8_0 sans tuiles. Le préremplissage par
tuiles multiplie les clés déquantifiées par des requêtes F32, tandis
que le chemin Q8_0 individuel quantifie aussi chaque requête pour
son produit scalaire. Variante conservée comme résultat expérimental.
Les comparaisons utilisent un seul document et un CPU. La qualité
des réponses reste à évaluer avant intégration.

La question longue contient, dans l’ordre,
`lfm3-cpu-memory.md`, `lfm3-q4-k-m-decode.md` et
`lfm3-speculation-cpu.md`, suivis de cette consigne.

> Rédige une note technique détaillée qui explique pourquoi le débit de génération varie entre les mesures. Propose un protocole de comparaison du CPU et du trafic mémoire. Rédige au moins dix paragraphes sans énumérer les mêmes arguments.

Pour la revue en anglais, remplacer cette consigne par celle-ci.

> Write a detailed engineering review in English for an embedded software team. Explain which experiments support reducing peak memory, how the team can reproduce them, and how you would test sustained decode throughput. Include a concrete example and explain every design trade-off.

## Compression sans perte des poids à la lecture

La sonde C découpe tous les tenseurs Q4_K et Q6_K en blocs indépendants
de 256 Kio, sans mélanger les tenseurs. Elle conserve le bloc brut quand
il est plus petit que sa version compressée. Elle vérifie chaque bloc
octet par octet, puis les décompresse ou les copie vers un tampon de
256 Kio par worker. Quatre threads, neuf passages, premier écarté.
Les tailles ignorent l’index des blocs. Le relevé ne contient aucun
produit matrice-vecteur.

| Codec | Octets économisés | Débit de restitution des poids, médiane et étendue |
| --- | ---: | ---: |
| LZ4 | 0,38 % | 27,46 Go/s (24,50–31,89) |
| Zstandard niveau 1 | 1,98 % | 6,30 Go/s (6,14–6,43) |

Un balayage AVX2 du fichier chaud par quatre threads atteint
31,00 Go/s en médiane sur 15 passages (28,50–34,64). Même sans coût de
décompression, le meilleur des deux codecs épargnerait environ
0,7 ms de lecture par token à ce débit. Les deux variantes sont
écartées.

## Pistes pour un gain plus important

- **Amortir les lectures de poids sur plusieurs tokens consécutifs.**
  En débit de lecture pur, 40 tok/s avec les 1,09 Go de tenseurs et
  31 Go/s demanderaient de ramener le trafic moyen à environ 0,78 Go
  par token. Une petite tête de prédiction à trois sorties pourrait
  proposer un bloc directement à partir d’un état déjà calculé de LFM3.
  Un décodeur de vocabulaire partagé de rang 32 en INT8 compterait
  environ 4,1 Mo de poids, auxquels s’ajouteraient les projections
  des trois sorties. Ce dimensionnement ne prédit pas le taux
  d’acceptation. Avec les 82 ms mesurées pour vérifier quatre positions
  et un budget de 8 ms pour le brouillon et la restauration, la cible
  de 35 tok/s demande 3,15 tokens émis par passe en moyenne. Il faut
  mesurer ce taux sur des questions inédites et vérifier la
  distribution du sampler. [Coût de la vérification](reference-cpu-2026-11-27.md#coût-dune-vérification-par-blocs)
- **Déquantifier les anciennes positions du cache par tuile.** Le noyau
  testé décompresse uniquement la tuile consommée par l’attention.
  Une variante temporelle pourrait garder les positions récentes en
  F16 et convertir les blocs anciens vers Q8_0 une seule fois. L’essai
  suivant doit comparer le coût de conversion, les logits sur des
  séquences fixées et la restitution d’informations placées à des
  distances différentes dans le document.

## Reproduire la référence

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --model "$model" --threads 4 --context 4096 --runs 3 --tokens 192
```

Pour le document long, passer le texte par `--prompt` au binaire,
avec `--context 8192 --max-tokens 96 --seed 2026 --threads 4`. Mesurer
le RSS avec `/usr/bin/time -f '%M'`. Pour le témoin Q8_0 expérimental,
régler `type_k` et `type_v` à `GGML_TYPE_Q8_0` dans les paramètres du
contexte. Dans la variante par tuiles, autoriser Q8_0 dans
`ggml_compute_forward_flash_attn_ext_f16` uniquement pour le chemin
par tuiles et élargir chaque ligne K ou V dans le tampon F32 de la
tuile avant la multiplication. Le reste du décodeur Q8_0 suit le
chemin des requêtes individuelles.
