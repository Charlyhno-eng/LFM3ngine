# Décodage par blocs inspiré de Wavefront sur CPU

28 novembre 2026. Essais sur le Core i7-1195G7, avec quatre threads CPU,
llama.cpp b11960 et le modèle cible LFM3 1.7B Q4_K_M. Le build Release
natif utilise GCC 13.3, sous Linux 6.8.0-147. La référence est
le décodage à une position de `a47a530`. Les mesures utilisent
`mini-inference-bench`, un contexte de 4 096 tokens, les réglages
d’échantillonnage de l’application et la graine 2026. Un seul processus
de génération tourne à la fois, sur secteur et avec le GGUF en cache de
pages. Intel P-state est en mode `powersave`. Le débit couvre
l’intervalle entre le premier et le dernier token généré. Il inclut la
proposition, la vérification et les restaurations de cache. Le RSS
maximal vient de `/usr/bin/time`. Le cache d’attention utilise F16.
La somme SHA-256 du GGUF cible est
`3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4`.

## Prototypes

Wavefront apprend conjointement une projection de faible rang et une
tête qui relit le préfixe proposé à chaque itération de Jacobi. L’article
étudie Qwen3-8B et Qwen3.8-27B sur GPU. L’essai local réutilise le
backbone et les tables de tokens du brouillon public DSpark pour LFM3.
Le vérificateur conserve le GGUF cible et le sampler de Mini Inference.
[Wavefront, sections 4 et 5](https://arxiv.org/html/2611.31638v1)
[Brouillon LFM3 DSpark](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark-GGUF)

- **DSpark.** Export Q8_0 à quatre couches et vocabulaire de 32 000 tokens,
  depuis la révision `8eb1b8ae46f7186c76cdaf861feff39ab150163d`. Le
  benchmark extrait les activations des couches 3, 11, 19 et 23 avant
  d’injecter les positions dans le cache du brouillon. Après vérification,
  ses caches et ceux du modèle cible sont ramenés au dernier préfixe
  accepté.
- **Projection réduite.** La base de 2 048 dimensions est factorisée aux
  rangs 256 et 512, d’abord par décomposition de la matrice des poids,
  puis par une décomposition pondérée par la covariance des activations
  du brouillon. La calibration utilise 2 640 activations de six autres
  réponses, avec une régularisation diagonale égale à 4 % de la valeur
  propre moyenne de la covariance. Avant quantification, les rangs 256
  et 512 expliquent respectivement 95,18 % et 97,64 % de la variance
  pondérée sur la calibration. Les deux matrices sont quantifiées en
  Q8_0. Le GGUF du brouillon passe de 329 à 280 Mio au rang 512.
- **Raffinement parallèle.** Deux passes de Jacobi laissent chaque
  position relire les codes de tous ses prédécesseurs dans le bloc.
  Le prototype réemploie les tables Markov de DSpark avec des scores
  d’attention calculés par similarité cosinus et un mélange de 80 % du
  code précédent et 20 % du résultat de l’attention. Le papier entraîne
  sa tête causale et le backbone avec la projection. L’essai ajuste
  uniquement les matrices de la base.
- **Vérification groupée.** Un noyau AVX-512 VNNI/GFNI décompacte les
  poids Q4_K et Q6_K une fois par bloc pour deux à quatre activations.
  Chaque activation garde son propre accumulateur et le même ordre de
  réduction flottante que la projection à une position. Un test direct
  compare bit à bit 85 248 résultats des produits de projection, sur
  des lignes de 2 048 et 7 680 coefficients.

## Coût de la vérification

Une sonde enregistre les vrais tokens de la référence, puis les propose
à l’avance au même modèle. La sonde couvre 96 tokens par consigne. Elle
isole le coût du vérificateur et fournit des propositions parfaites.

| Réponse | 2 positions, ms par passe | 2 positions groupées | 4 positions, ms par passe | 4 positions groupées |
| --- | ---: | ---: | ---: | ---: |
| Récit polaire | 46,09 | 42,15 | 70,71 | 49,33 |
| Cache de pages Linux | 47,57 | 41,36 | 76,50 | 50,75 |
| File Python/SQLite | 48,57 | 41,32 | 77,83 | 51,42 |

Les deux largeurs reproduisent chacun des 288 tokens du témoin, avec
et sans le noyau groupé. Une sonde à neuf positions diverge dès le
15ᵉ token du chapitre de code de 40 tokens. La mesure du noyau
quantifié vérifie l’égalité des projections seules. L’attention et les
convolutions peuvent aussi influer sur les résultats du lot complet.

## Génération sur les mêmes consignes

Dans le premier passage à 96 tokens, les variantes produisent les mêmes
séquences de tokens. Avec le noyau groupé, DSpark à trois positions passe
de 26,99 à 29,74 tok/s sur le code (+10,2 %), de 26,25 à 18,75 tok/s sur
le récit (−28,6 %) et de 26,96 à 19,19 tok/s sur l’explication (−28,8 %).
Sur le code à deux positions, remplacer le noyau existant par le noyau
groupé fait passer DSpark de 26,74 à 28,89 tok/s. À cette largeur,
chacune des consignes françaises reste sous
22 tok/s avec le brouillon complet ou avec la projection calibrée au
rang 256. Le filtre de confiance DSpark à 0,60 et quatre positions
atteint au plus 26,61 tok/s sur le code et 19,84 tok/s ailleurs.

### Trois passages de 144 tokens par consigne

L’ordre des quatre variantes est inversé au deuxième passage. Les
cellules donnent la médiane, l’étendue des trois mesures et l’écart
de la médiane avec le témoin. Les trois prototypes utilisent le noyau
groupé. Le nombre de positions inclut le dernier token émis.
Un passage indépendant avec le binaire de référence sans le prototype
reproduit les trois textes témoins à l’octet près et atteint
respectivement 27,10, 26,99 et 27,25 tok/s.

| Réponse | Témoin (tok/s) | DSpark, 3 positions | Rang 512 calibré, 2 positions | Rang 512 avec raffinement, 4 positions |
| --- | ---: | ---: | ---: | ---: |
| Récit polaire | 27,18 (27,13–27,20) | 19,00 (18,89–19,30), −30,1 % | 21,88 (21,80–21,93), −19,5 % | 17,45 (17,41–17,61), −35,8 % |
| Cache de pages Linux | 27,31 (27,15–27,42) | 20,00 (20,00–20,20), −26,8 % | 22,14 (21,96–22,17), −18,9 % | 18,28 (18,23–18,29), −33,1 % |
| File Python/SQLite | 27,18 (27,12–27,76) | 29,59 (29,44–29,60), +8,9 % | 28,17 (28,15–28,26), +3,6 % | 26,38 (26,34–26,42), −2,9 % |

À poids égal pour ces trois réponses de même longueur, la moyenne
harmonique des débits médians passe de 27,22 tok/s à 21,99 avec
DSpark (−19,2 %), à 23,74 au rang 512 sur deux positions (−12,8 %)
et à 20,01 avec raffinement sur quatre positions (−26,5 %).

| Variante | RSS maximal médian selon la consigne (Mio) | Premier token médian selon la consigne (s) |
| --- | ---: | ---: |
| Témoin | 1 125–1 126 | 0,66–0,72 |
| DSpark, 3 positions | 1 527 | 0,70–0,75 |
| Rang 512 calibré, 2 positions | 1 475 | 0,68–0,74 |
| Rang 512 avec raffinement, 4 positions | 1 480–1 481 | 0,68–0,76 |

Pour chaque consigne, les trois variantes s’écartent du témoin au
même indice dans les trois répétitions, aux tokens 100 du récit,
116 de l’explication et 133 du code. Les sorties restent ensuite
identiques entre variantes pour ces passages. Un débit calculé sur
144 tokens compare donc des réponses à la même consigne avec une
fin de texte différente du témoin.

Sur le récit à 144 tokens, la sonde fournit ensuite les propositions
du témoin jusqu’au bout. Le même écart apparaît au token 100, sur des
lots de deux ou quatre positions, avec l’ancien noyau et avec le
noyau groupé. La vérification par blocs avec des propositions connues
d’avance suffit donc à reproduire l’écart. L’opération en cause
reste à isoler.

### Passages de 384 tokens

Un passage par variante avec la graine 2041. Le premier écart de
tokens avec le témoin apparaît au token 128 du récit et au token 121
du chapitre de code. Les deux prototypes produisent le même texte
entre eux pour chaque consigne.

| Réponse | Témoin (tok/s) | DSpark, 3 positions | Rang 512 avec raffinement, 4 positions |
| --- | ---: | ---: | ---: |
| Récit polaire | 27,11 | 18,37 (−32,2 %) | 16,62 (−38,7 %) |
| File Python/SQLite | 26,92 | 30,24 (+12,3 %) | 26,37 (−2,0 %) |

### Budget à 35 tok/s

Avec deux positions et le rang 512 calibré, une passe prend environ
52 à 53 ms, dont 42 ms de vérification, 9,5 ms de proposition et
1,3 ms d’injection dans le cache du brouillon. Atteindre 35 tok/s
demanderait d’accepter environ 84 % de l’unique proposition par
passe. Les essais acceptent 15 à 16 % sur les deux consignes
françaises et 49 % sur le code. Sur quatre positions, les trois
étapes prennent environ 67 à 68 ms. Il faudrait environ 2,4 tokens
émis par passe. Les compteurs atteignent environ 1,19 à 1,80
tokens par passe, en fonction de la consigne. Le temps global
comprend aussi l’échantillonnage et les restaurations.

## Décision

Le décodage actuel reste en place. L’accélération du code avec
DSpark s’accompagne de reculs plus importants sur le récit et
l’explication, et DSpark ajoute environ 402 Mio au RSS maximal.
La projection calibrée ramène ce surcoût à environ 350 Mio et
son débit agrégé reste inférieur de 12,8 % au témoin. Le noyau
groupé accélère la passe du vérificateur. Son gain seul ne se
traduit pas par un gain de génération sur les trois consignes.
La campagne évalue cette adaptation à DSpark. Les poids et la tête
entraînés conjointement tels que décrits dans Wavefront restent à
évaluer pour LFM3.

## Reproduction

Le prototype, son patch et les traces de cette campagne sont conservés
dans le répertoire local `/tmp/mini-wavefront.l1R9fn`. Le patch
`implementation.patch` s’applique depuis un répertoire contenant
`project/` à `a47a530` et `llama/` à b11960 avec `patch -p1 <
implementation.patch`. Le build du benchmark utilise cette copie locale
du backend. Les journaux JSON de la campagne sont `screen.log`,
`calibrated.log`, `main.log`, `sustained.log`, `origin.log` et
`production.log`.

```sh
cd /tmp/mini-wavefront.l1R9fn
cmake -S project -B build -DCMAKE_BUILD_TYPE=Release -DMINI_GUI=OFF \
  -DMINI_SPECULATIVE_BENCH=ON -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP="$PWD/llama"
cmake --build build --target mini-inference-bench --parallel 4
```

Le fichier `dspark-q8.gguf` est l’export Q8_0 de DSpark. Sa somme
SHA-256 est `ef29c215c1f4beb260206e8da18ac43797c1a45f34231ece79683ecf7865218e`.
`collect.py` enregistre les activations des six consignes de calibration.
`fit_rank.py` génère les deux GGUF réduits. Avec les dépendances Python
`gguf`, `numpy` et `threadpoolctl` et les GGUF disponibles, les commandes
suivantes utilisent le sampler et le modèle cible du benchmark.
`bench.py` passe explicitement `--model` avec le chemin du Q4_K_M.

```sh
python3 bench.py sonde 96 recit,explication,code \
  base,oracle-2,oracle-2f,oracle-4,oracle-4f
python3 bench.py mesure 144 recit,explication,code \
  base,dspark-3f,fit512-2f,chainfit512-4f 3
MINI_BENCH_SEED=2041 python3 bench.py duree 384 recit,code \
  base,dspark-3f,chainfit512-4f
```

Les mêmes réglages du témoin peuvent être utilisés avec
`mini-inference-bench --model "$model" --threads 4 --context 4096
--max-tokens 144 --seed 2026 --prompt "$prompt"`. Le script `bench.py`
utilise les consignes suivantes.

> Écris une longue nouvelle de science-fiction située dans un observatoire polaire abandonné. Une réparatrice de radio y découvre un signal qui semble anticiper ses décisions. Raconte toute la nouvelle, avec des scènes développées, des dialogues et un dénouement. Commence directement la nouvelle.

> Explique en profondeur le fonctionnement du cache de pages sous Linux. Décris la lecture, l'écriture différée, le reclaim, le lien avec mmap, les mesures pertinentes et un exemple complet de diagnostic sur une machine qui manque de mémoire.

> Write a detailed engineering chapter on building a reliable local task queue with Python asyncio and SQLite. Explain the schema, transactions, retry policy, stale task recovery, contention, indexes and tests. Include illustrative code for each stage and a practical failure walkthrough.
