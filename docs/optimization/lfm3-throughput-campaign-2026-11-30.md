# Campagne de débit CPU LFM3 du 30 novembre 2026

Les essais utilisent LFM3 1.7B Q4_K_M sur un Core i7-1195G7 sous Linux,
sur secteur, avec le profil équilibré et le fichier du modèle en cache.
Les prototypes Mini Inference partent de `f1d9567` et incluent le changement
local déjà présent dans le sampler. Les builds utilisent GCC 13.3 en Release
natif et llama.cpp b11960. Les essais se déroulent en série.

Le débit est mesuré après le premier token. Les écarts de débit sont
les médianes des différences appariées sur une même consigne et une même
graine. Les sorties Mini sont comparées octet pour octet. Pour le serveur,
la comparaison porte sur les identifiants des tokens reçus. Les mesures Mini
distinguent le délai au premier token et le pic RSS fourni par GNU time.

## Projections internes et vocabulaire

Six paires de 160 tokens à quatre threads et avec un contexte F16 de
4 096 tokens alternent l’ordre de passage. Les consignes demandent une
explication sur la mémoire Linux, un récit de phare et une file de
tâches SQLite. Le sampler est celui du chat, avec les graines 2026 et 711.
La référence atteint 30,05 tok/s en médiane et un pic RSS médian de 1 185 Mio.

| Prototype isolé | Médiane, tok/s | Écart apparié, tok/s | Étendue, tok/s | Paires en hausse | Texte identique | Décision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Deux accumulateurs VNNI indépendants dans Q4_K, puis somme entière | 30,05 | +0,12 | −0,22 à +0,19 | 4/6 | 6/6 | Écarté |
| Codes 2 bits alignés sur 64 octets et échelles stockées à part | 29,80 | −0,04 | −0,47 à +0,33 | 3/6 | 6/6 | Écarté |

Les deux prototypes ont des pics RSS médians qui varient de moins de 1 Mio.

La présélection dynamique a fait l’objet d’une nouvelle série après
correction du premier prototype, dont le seuil empêchait la réduction du
nombre de candidats. La version mesurée retire du tas les 256 scores les
plus faibles par thread, puis réduit le recalcul à 256 lignes si l’écart
entre le meilleur et le dernier score du groupe conservé atteint 0,75.
Elle se limite à 256 lignes dans les 3 840 passages de workers
instrumentés. Sur six nouvelles paires, la référence atteint 30,16 tok/s
et le prototype 30,20 tok/s. L’écart apparié médian est de +0,01 tok/s,
avec une plage de −0,26 à +0,97, trois gains sur six et six sorties
identiques. Un audit séparé a recalculé les scores Q6_K des candidats
retirés sur 480 étapes. Parmi eux, 21 atteignent le seuil du top 50
parmi les candidats conservés et 252 celui du top 114, avant pénalité
de répétition. La présélection actuelle est conservée.

Le GGUF contient environ 716 Mo de tenseurs Q4_K et 159 Mo de tenseurs
Q6_K dans les couches internes. En ajoutant les codes et échelles de la
projection rapide et les 2 048 lignes Q6_K présélectionnées, on obtient
environ 0,95 Go de données de poids par token, soit environ 28 Go/s à 30 tok/s
si chaque octet est lu une fois. Le balayage antérieur à 32,2 Go/s donne un
ordre de grandeur. Les compteurs matériels étaient inaccessibles sur cette
session. [Balayage du fichier mappé](lfm3-full-model-prefill-2026-11-28.md#decode-screening)

Dans un passage instrumenté de 192 tokens sur Linux, le thread principal
a passé environ 23 ms par token dans les appels de projection Q4_K, 5 ms
dans les appels Q6_K internes et 3,5 ms dans la projection de sortie.
L’instrumentation est séparée des mesures appariées. Ces temps incluent
l’attente du thread principal dans les appels instrumentés. Ils situent
le coût des opérations sans mesurer la saturation des canaux mémoire.

## Décodage spéculatif

Le serveur llama.cpp `074f1f3f` est compilé en Release natif et écoutait
sur un socket Unix local. Le modèle principal est le même GGUF LFM3 1.7B
Q4_K_M. La référence et les variantes utilisent quatre threads, aucun
offload de couches, un contexte de 4 096 tokens, un cache de préfixe
désactivé et une conversation. Deux passages en ordre inverse mesurent
jusqu’à 96 tokens en sélection gloutonne sur les trois consignes courtes.
Les brouillons DSpark sont en Q8_0 ou Q4_0. Le second occupe environ 186 Mio
de tenseurs et provient de la quantification du fichier F16.
[Source du serveur](https://github.com/ggml-org/llama.cpp/tree/074f1f3f730c1d17f34645d62c1859c74bedbdd8) · [Brouillons DSpark](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark-GGUF/tree/8eb1b8ae46f7186c76cdaf861feff39ab150163d)

| Variante | Médiane, tok/s | Écart apparié, tok/s | Étendue, tok/s | Propositions acceptées | Suites identiques |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serveur sans brouillon | 24,87 | — | — | — | — |
| DSpark Q4_0, 1 proposition | 23,91 | −1,03 | −6,99 à −0,21 | 174/394 (44,2 %) | 2/6 |
| DSpark Q8_0, 1 proposition | 22,95 | −1,89 | −7,73 à −1,22 | 178/390 (45,6 %) | 2/6 |
| DSpark Q4_0, 2 propositions | 20,68 | −4,14 | −11,06 à −1,51 | 216/696 (31,0 %) | 2/6 |
| DSpark Q8_0, 2 propositions | 20,09 | −4,72 | −11,28 à −3,44 | 216/696 (31,0 %) | 2/6 |

Les 24 paires sont en baisse. En sélection gloutonne sur les mêmes trois
consignes de 96 tokens, `mini-inference-bench` atteint 28,84 tok/s en médiane.
Les taux d’acceptation DSpark varient par consigne,
avec les pertes les plus fortes sur l’explication Linux. Le gain de la
vérification par bloc reste inférieur au coût du brouillon dans ces
configurations. La piste est écartée pour l’application. Le brouillon
DFlash Lottolabs reste hors de cette campagne, car son auteur fournit un
runtime MLX et aucun export GGUF. [Fiche du brouillon DFlash](https://huggingface.co/Lottolabs/LFM3-1.7B-DFlash-Drafter)

## Threads, préchargement et Iris Xe

Les essais Mini sur le nombre de threads et l’affinité utilisent une
paire par consigne, 128 tokens et la graine 2026. La référence de cette
série atteint 30,18 tok/s. La projection accélérée s’active à quatre
threads. Les comparaisons à trois, six et huit threads mesurent donc
l’effet du réglage sur l’extension de sortie et sur les noyaux internes.

| Configuration Mini | Médiane, tok/s | Écart apparié, tok/s | Décision |
| --- | ---: | ---: | --- |
| Quatre threads fixés sur les quatre cœurs physiques via `taskset` | 30,16 | −0,02 | Garder l’affinité gérée par Linux |
| Trois threads | 25,54 | −4,64 | Garder quatre threads par défaut sur ce CPU |
| Six threads | 24,93 | −5,26 | Garder quatre threads |
| Huit threads | 20,65 | −9,50 | Garder quatre threads |
| Préchargement logiciel désactivé | 29,22 | +0,02 | Garder le préchargement |

Le préchargement utilise 160 tokens et une référence distincte à 29,37 tok/s.
Ses trois différences s’étendent de −0,15 à +0,16 tok/s. Les sorties sont
identiques pour ces essais d’affinité, de threads et de préchargement.

Les essais Iris Xe utilisent le même serveur que DSpark, avec trois
réponses de 96 tokens et les paramètres d’échantillonnage du chat.
Le serveur CPU sans repacking atteint 24,84 tok/s. Le transfert de huit
couches obtient 17,64 tok/s (−7,20 tok/s appariés) et le transfert
complet atteint 17,57 tok/s (−7,29 tok/s appariés). Les identifiants des
tokens diffèrent sur les trois réponses dans les deux configurations.
Le moteur CPU est conservé.

Un contrôle distinct désactive explicitement le périphérique Vulkan et les
tampons hôtes du GPU par `--device none --no-host`. En activant le repacking,
le serveur alloue 682,51 Mio de tampons `CPU_REPACK`. Le débit médian passe
de 23,68 à 24,00 tok/s (+0,32 tok/s appariés sur trois consignes).
Le pic RSS passe de 1 287 à 1 961 Mio. Le moteur garde les poids mappés.

## Attention avec un historique long

L’essai remplace les appels scalaires à `expf` du noyau Q8_0 par
l’approximation SIMD de ggml pour les quatre têtes d’un même groupe.
Il préserve la lecture des clés et valeurs Q8_0. Les consignes s’appuient
sur les guides et rapports du projet, avec 128 tokens mesurés au sampler
standard et la graine 2026. Les premiers essais incluent environ 6 900 et
14 800 tokens de documents. Le scénario à 32 768 répartit environ 30 600
tokens de documents entre deux tours pour respecter la limite de 65 536
octets par question. Le débit à 32 768 est celui de la réponse du second
tour.

| Budget | Référence Q8_0, tok/s | Exponentielles SIMD, tok/s | Écart, tok/s | Pic RSS de référence, Mio | Texte identique |
| --- | ---: | ---: | ---: | ---: | --- |
| 8 192 | 26,39 | 26,70 | +0,31 | 1 310 | Non |
| 16 384 | 21,97 | 22,37 | +0,40 | 1 419 | Non |
| 32 768 | 15,75 | 16,10 | +0,35 | 1 634 | Non |

Le prototype améliore le débit des trois réponses mesurées. À chaque
budget, la sortie diverge avec la même graine et le délai au premier
token varie de 0,05 s ou moins. Le pic RSS varie de moins de 1 Mio.
La variante SIMD est écartée. Le gain au second tour du plus long
scénario réduit la durée totale des deux tours de 256,62 à 256,34 s.

Le contrôle F16 à 32 768 atteint 16,92 tok/s au second tour (+1,17).
Le pic RSS passe de 1 634 à 1 945 Mio, le délai au premier token du
second tour de 154,23 à 157,68 s et la durée des deux tours de 256,62 à
261,24 s. Le cache Q8_0 actuel est conservé pour les longs historiques.

## Bilan

Le moteur de l’application conserve ses réglages et noyaux actuels. Les
changements de débit sur les projections courtes varient d’un passage à
l’autre. Sur les contextes longs, les gains mesurés s’accompagnent de
sorties différentes ou d’une hausse de la mémoire et du temps total.
Le chat sans arguments a passé un essai avec une question, un suivi
et une nouvelle question après `/new`.

## Reproduction

Compiler le benchmark en Release et passer explicitement le modèle.
Alterner la référence et le prototype avec la même consigne et la même
graine. Les essais courts reprennent la question Linux ci-dessous, un
récit de science-fiction sur un horloger dans un phare avant une tempête
et une implémentation Python de file de tâches SQLite avec deux workers.

```sh
cmake --build build --target mini-inference-bench -j 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
question='Explique en profondeur comment Linux décide quelles pages mémoire évincer sous pression. Développe avec un exemple concret qui oppose les pages anonymes et celles associées à des fichiers.'
/usr/bin/time -f '%M Kio | %e s' ./build/mini-inference-bench \
  --model "$model" -t 4 -c 4096 -n 160 -s 2026 -p "$question"
```

Les fichiers de consignes, scripts d’essai et mesures brutes de la session
sont dans `/tmp/mini-campaign.Y6uG60`. Les options du serveur reprennent
le [protocole DSpark](lfm3-dspark-cpu-2026-11-29.md#reproduction) avec
96 tokens, le repacking désactivé pour la spéculation et des blocs d’une
ou deux propositions.
