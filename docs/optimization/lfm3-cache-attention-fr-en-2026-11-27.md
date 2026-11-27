# Cache d’attention CPU sur contextes courts et longs

27 novembre 2026. Cette comparaison reprend le
[prototype Q8_0 par tuiles](lfm3-cpu-ffn-et-trafic-memoire-2026-11-27.md#cache-dattention-sur-contexte-long)
et cherche un gain sur les contextes courts et longs, en français et
en anglais. Les variantes restent dans des binaires de benchmark.

## Conditions

LFM3 1.7B Q4_K_M, Core i7-1195G7, quatre threads sans affinité imposée,
GCC 13.3.0 Release natif, llama.cpp b11960 et Linux 6.8.0-147-generic.
Le témoin utilise le cache F16 de Mini Inference, avec le blob moteur
`d3d39644cb40cb05b874ce0684cb0bd2ff73be97`. Le GGUF est déjà en cache
de pages. Les variantes tournent successivement et utilisent la graine
2026. Le bureau reste actif.

Le débit couvre l’intervalle entre les premier et dernier tokens
échantillonnés. Le délai du premier token démarre à la soumission de la
question, après l’ouverture du modèle. Le RSS maximal inclut le modèle
mappé. Les tailles d’entrée sont mesurées avant le gabarit de chat.

## Cache Q8_0 par tuiles sur une question courte

Quatre paires par question, avec inversion de l’ordre entre les paires,
144 tokens générés et un budget de contexte de 4 096 tokens. Les colonnes
de débit et de latence donnent les médianes par binaire. L’écart de
débit donne la médiane des ratios calculés paire par paire.

| Question | F16 → Q8_0, tok/s | Débit par paire | Premier token F16 → Q8_0 |
| --- | ---: | ---: | ---: |
| Explication Linux FR | 22,65 → 22,35 | −2,61 % | 0,59 → 0,58 s |
| Explication Linux EN | 22,42 → 22,63 | +0,96 % | 0,59 → 0,59 s |
| Récit sur Mars FR | 22,23 → 22,53 | +0,01 % | 0,59 → 0,61 s |
| Récit sur Mars EN | 22,67 → 22,59 | −0,55 % | 0,59 → 0,59 s |

Le RSS maximal baisse d’environ 2 à 3 Mio. Le texte varie entre les
formats. Les relances d’un même binaire produisent le même texte.
Les compilations des sondes ont chevauché certains passages de cette
série. L’activité du bureau et ces chevauchements limitent
l’interprétation des petits écarts et des passages les plus lents.

## Part de l’attention dans la génération

Une sonde chronomètre, sur le thread principal, chaque opération CPU du
graphe jusqu’à la sortie de sa barrière. Les relevés suivent 63 décodages
unitaires après le premier token. Le préremplissage est exclu du tableau.

| Charge F16 | Temps par token | Attention par token | Produits matriciels par token | Part du temps dans l’attention |
| --- | ---: | ---: | ---: | ---: |
| Explication courte EN | 44,78 ms | 0,55 ms | 42,03 ms | 1,23 % |
| Document d’environ 6 200 tokens, revue EN | 63,33 ms | 19,36 ms | 41,64 ms | 30,56 % |

À coût identique pour le reste du moteur, supprimer entièrement les
nœuds d’attention sur l’explication courte porterait le débit de
22,33 à environ 22,61 tok/s. Pour atteindre +10 % sur cette charge,
il faudrait gagner environ 4 ms par token sur l’ensemble du moteur.
L’essentiel du temps passe dans les produits matriciels avec les poids.

## Variantes de noyau

- Le **Q8 par tuiles** déquantifie K et V en F32 dans le tampon de
  chaque tuile de préremplissage. Un changement similaire est proposé
  dans llama.cpp. [Proposition ggml #31399](https://github.com/ggml-org/llama.cpp/pull/31399)
- Le **Q8 fusionné et fractionné** convertit V et accumule sa
  contribution immédiatement en registres AVX-512 dans le décodeur,
  pour des têtes de taille 128. À une requête et à partir de 512
  cellules, il répartit la longueur du cache entre les threads puis
  combine leurs résultats de softmax. Le préremplissage suit les tuiles
  Q8 de la première variante.
- Le **F16 avec réutilisation de Q** élargit la requête F16 en
  registres AVX-512 une fois par tête et par fragment de cache au lieu
  de la reconvertir à chaque produit scalaire. Il reprend l’ordre des
  produits, des FMA et des réductions du noyau de référence. Le chemin
  est limité à une requête de dimension 128 sur AVX-512 sans AVX512-FP16.

## Nouveaux noyaux sur les questions courtes

Deux passages par variante, 96 tokens générés, avec inversion de l’ordre
des binaires au second passage. Les écarts donnent la médiane des ratios
par paire. Les compilations étaient terminées avant cette série.

| Question | F16 de référence, tok/s | Q8 fusionné, tok/s | Écart Q8 | F16 avec réutilisation de Q, tok/s | Écart F16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Explication Linux FR | 23,57 | 22,77 | −3,37 % | 23,71 | +0,60 % |
| Explication Linux EN | 22,68 | 23,81 | +4,98 % | 22,75 | +0,31 % |
| Récit sur Mars FR | 23,76 | 22,95 | −3,40 % | 23,58 | −0,75 % |
| Récit sur Mars EN | 22,75 | 23,62 | +3,82 % | 22,83 | +0,35 % |

Le cache court reste sous le seuil du fractionnement. Les deux questions
françaises prennent 1,5 ms de plus par token en Q8 fusionné. Les deux
questions anglaises gagnent 1,6 et 2,1 ms par token. Ces quatre exemples
ne permettent pas d’isoler un effet de la langue. Les premiers tokens
arrivent entre 0,56 et 0,60 s sur les 24 passages et le format Q8
économise environ 2 Mio de RSS maximal. Le F16 avec réutilisation de Q
reproduit les sorties de référence et varie de moins de 1 % en débit
médian par paire.

## Mesures sur deux documents indépendants

Un passage par variante et par document, avec inversion de l’ordre des
binaires entre les deux documents. Budget de 8 192 tokens et génération
de 96 tokens. L’entrée française utilise le
[rapport sur les noyaux CPU](lfm3-cpu-vnni-et-projection-2026-11-27.md)
et demande une synthèse sur le protocole de comparaison, pour une entrée
de 3 981 tokens. L’entrée anglaise utilise
[l’architecture de Mini Inference](../architecture.md) et les
[mesures de décodage](lfm3-q4-k-m-decode.md) pour demander une note
d’intégration, pour une entrée de 3 765 tokens.

| Document | Cache | Débit (tok/s) | Temps par token | Premier token | Temps total | RSS maximal |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FR | F16 de référence | 18,54 | 53,94 ms | 21,98 s | 27,38 s | 1 212 Mio |
| FR | Q8 par tuiles | 19,53 (+5,3 %) | 51,20 ms | 21,85 s | 27,00 s | 1 170 Mio |
| FR | Q8 fusionné et fractionné | 21,18 (+14,2 %) | 47,21 ms | 21,64 s | 26,38 s | 1 170 Mio |
| FR | F16 avec réutilisation de Q | 18,86 (+1,7 %) | 53,02 ms | 23,26 s | 28,55 s | 1 212 Mio |
| EN | F16 de référence | 18,60 | 53,76 ms | 20,45 s | 25,84 s | 1 207 Mio |
| EN | Q8 par tuiles | 20,07 (+7,9 %) | 49,83 ms | 20,30 s | 25,30 s | 1 168 Mio |
| EN | Q8 fusionné et fractionné | 20,56 (+10,5 %) | 48,64 ms | 20,27 s | 25,17 s | 1 168 Mio |
| EN | F16 avec réutilisation de Q | 19,82 (+6,6 %) | 50,45 ms | 20,38 s | 25,45 s | 1 207 Mio |

Le F16 avec réutilisation de Q reproduit les deux textes F16 de
référence. L’écart de délai avant le premier token sur le document
français est de 1,28 s. Ce passage isolé ne permet pas de l’attribuer
au changement de noyau, qui intervient en décodage à une position.
Les deux prototypes Q8 produisent des textes différents. Ce test
mesure les performances et le RSS, et laisse la qualité à évaluer.

## Contrôle à environ 6 200 tokens

Le dernier essai reprend les deux consignes sur le document de l’étude
précédente. Un passage par binaire et par consigne, avec inversion de
l’ordre entre les consignes, un budget de 8 192 tokens et 96 tokens
générés. [Construction du document et consignes](lfm3-cpu-ffn-et-trafic-memoire-2026-11-27.md#cache-dattention-sur-contexte-long)

| Consigne | F16 → Q8 fusionné et fractionné, tok/s | Temps par token | Premier token | Temps total | RSS maximal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthèse FR, 6 200 tokens | 16,18 → 19,40 (+19,9 %) | 61,80 → 51,55 ms | 35,44 → 34,61 s | 41,59 → 39,79 s | 1 260 → 1 196 Mio |
| Revue EN, 6 195 tokens | 15,06 → 19,25 (+27,8 %) | 66,40 → 51,95 ms | 35,73 → 34,75 s | 42,32 → 39,98 s | 1 260 → 1 196 Mio |

## Décision à l’issue des essais

Le Q8 fusionné et fractionné accélère les quatre réponses sur document
et réduit le RSS maximal d’environ 40 à 65 Mio lors de ces essais. Les
mesures courtes reproduisent un ralentissement pour deux questions.
Le changement limité au noyau F16 laisse le débit court proche de la
référence. Les prototypes restent hors de l’application. Sur les deux
charges profilées, les produits matriciels prennent entre 41,6 et
42,0 ms par token et constituent la cible commune aux contextes courts
et longs.

## Intégration en mode contexte long

Le terminal et GTK acceptent `MINI_CONTEXT=8192`. Le moteur sélectionne
Q8_0 pour K et V à partir de ce budget sur LFM3 1.7B Q4_K_M, avec
quatre threads et un backend construit avec AVX-512F, AVX-512BW et F16C.
Le format est fixé à l’ouverture et s’applique à tous les tours, y
compris aux questions courtes posées dans ce mode. Le budget par
défaut de 4 096 tokens, les autres configurations et les échecs
d’initialisation Q8_0 utilisent F16. Le benchmark spéculatif conserve
aussi F16 lorsqu’il utilise un brouillon.

Le noyau intégré reprend le préremplissage Q8_0 par tuiles, l’accumulation
AVX-512 des valeurs et l’attention fractionnée au décodage. Le build
génère sa copie du noyau depuis le backend épinglé, comme pour les
autres réglages CPU de Mini Inference.

Le binaire intégré et la référence ont généré 96 tokens à quatre
threads avec la graine 2026 sur chacun des deux documents d’environ
6 200 tokens. Une paire par document, avec inversion de l’ordre entre
les deux documents, et le même GGUF en cache de pages.

| Consigne | F16 → Q8_0, tok/s | Temps par token | Premier token | Temps total | RSS maximal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthèse FR | 16,03 → 19,57 (+22,1 %) | 62,38 → 51,10 ms | 35,42 → 34,70 s | 41,63 → 39,84 s | 1 260 → 1 196 Mio |
| Revue EN | 16,05 → 20,28 (+26,4 %) | 62,31 → 49,31 ms | 35,30 → 33,88 s | 41,50 → 38,84 s | 1 260 → 1 196 Mio |

Le build intégré reproduit les textes Q8_0 du prototype sur les deux
documents. Au budget de 4 096 tokens, deux paires par question courte
reproduisent les textes F16 de référence. Les écarts médians de débit
par paire vont de −0,7 à +2,6 %, avec des écarts de premier token de
0,02 s au plus entre les médianes.

Les builds terminal et GTK compilent. Une sonde liée au moteur intégré
vérifie la sélection du cache, le repli F16 après un échec Q8_0 simulé,
l’arrêt d’une réponse longue, la restitution d’un détail de cette
conversation au tour suivant et la réinitialisation. Le terminal a
également enchaîné deux questions avec `MINI_CONTEXT=8192`.

## Reproduction

Utiliser le binaire `mini-inference-bench` du projet et lier les
variantes locales de `ops.cpp` à la même référence. Le réglage du
cache Q8 se fait par `type_k` et `type_v` dans les paramètres du
contexte du moteur. La commande suivante reproduit la mesure courte en
français avec le témoin F16.

```sh
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
prompt="Explique en cinq paragraphes comment le cache de pages du noyau Linux accélère la lecture des fichiers. Décris ensuite son comportement sous pression mémoire."
/usr/bin/time -f '%M %e %U %S' build-cli-verified/mini-inference-bench \
  --model "$model" --threads 4 --context 4096 --max-tokens 144 \
  --seed 2026 --prompt "$prompt"
```

Les trois autres entrées courtes sont reproduites ci-dessous.

> Explain in five paragraphs how the Linux kernel's page cache speeds up file reads. Then describe what happens under memory pressure.

> Écris une nouvelle de science-fiction dans laquelle une géologue est la première à explorer une grotte sur Mars. Développe les personnages et le paysage sur plusieurs pages.

> Write a science fiction story in which a geologist is the first to explore a cave on Mars. Develop the characters and the landscape over several pages.

Pour les documents indépendants, utiliser `--context 8192 --max-tokens 96`
et ajouter à leurs textes respectifs l’une de ces consignes.

> À partir de ces relevés, rédige une note de synthèse pour l’équipe de développement. Explique en détail comment comparer équitablement deux noyaux et cite une mesure illustrative pour chaque étape. Développe au moins huit paragraphes.

> Write a detailed onboarding note for an engineer joining this project. Explain how the chat engine works and how the benchmarks inform the remaining engineering choices. Include examples and develop at least eight paragraphs.
