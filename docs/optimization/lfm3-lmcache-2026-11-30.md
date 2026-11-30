# Réutilisation du cache LFM3 inspirée de LMCache

LMCache conserve et recharge les états KV entre requêtes ou entre moteurs
pour éviter de recalculer un préfixe commun. Le rapport couvre également
la séparation du traitement du prompt et du décodage sur des workers
distincts. Mini Inference réutilise déjà l’état de la conversation en
cours. L’expérience porte sur la réutilisation d’un même document entre
sessions indépendantes sur un seul CPU.
[Documentation LMCache](https://docs.lmcache.ai/index.html) ·
[Rapport technique LMCache](https://arxiv.org/abs/2510.09665)

Le prototype utilise les API de capture d’état de llama.cpp dans
`mini-inference-bench`. LFM3 combine de l’attention globale, de l’attention
à fenêtre glissante et des convolutions courtes. La capture contient les
caches d’attention et l’état des convolutions. Les variantes enregistrent
l’état d’une séquence ou celui du contexte entier. Chaque fichier contient
aussi les tokens du préfixe, comparés à ceux du nouveau prompt avant
restauration. La restauration rétablit la position et l’historique des
tokens utilisé par le sampler. Une variante compresse le fichier avec
Zstandard niveau 1 et le décompresse avant restauration. Ce choix reprend
l’idée de compresser les états stockés illustrée par CacheGen.
[CacheGen](https://arxiv.org/abs/2310.07240)

## Protocole

- LFM3 1.7B Q4_K_M, Core i7-1195G7, 4 threads CPU, Linux 6.8.0-147,
  profil équilibré sur secteur. Build Release natif, GCC 13.3, llama.cpp
  b11960 fourni par Mini Inference. Base `f1d9567` avec le sampler local
  présent au début de l’essai.
- Trois demandes naturelles par scénario, avec les graines 2026, 711 et
  17. Les consignes demandent des guides d’exploitation, une explication
  ou une revue technique à partir de la documentation du dépôt. Elles
  exploitent un préfixe documentaire commun. Chaque génération est
  plafonnée à 128 tokens et chaque passage ouvre un moteur neuf. L’ordre
  des variantes de sauvegarde par séquence est permuté entre demandes.
- Le budget court de 4 096 tokens utilise le cache d’attention F16
  du moteur. Le budget long de 8 192 tokens utilise le cache Q8_0. La
  capture intervient à une frontière de lot de 512 tokens pour garder
  les mêmes découpages du prompt dans les comparaisons.
- Le débit de décodage mesure les intervalles entre le premier et le
  dernier token. Le délai au premier token commence à l’entrée de
  `mini_generate`, après chargement du GGUF, et inclut l’éventuelle
  restauration. La durée de réponse somme ce délai et les intervalles de
  décodage. Le pic RSS est mesuré par GNU time pour le processus entier.
- Le fichier GGUF est préchauffé dans le cache de pages de Linux. Les
  mesures principales utilisent aussi les fichiers d’état en cache de
  pages. Le contrôle SSD évince seulement le fichier d’état avec
  `posix_fadvise` et vérifie son absence avec `mincore` avant chaque
  essai. Le support est un NVMe Micron 2210.
- L’identité des réponses est vérifiée octet pour octet pour chaque
  consigne et chaque graine. Cette mesure vérifie la reproductibilité
  du texte émis.

## Restauration d’une séquence

Les valeurs sont des médianes de trois passages. L’écart de débit est
calculé par rapport au recalcul sur la même demande et la même graine.
Les prompts comptent 684 à 691 tokens avec le préfixe de 512 et 4 749 à
4 752 tokens avec le préfixe de 4 096.

| Préfixe | Traitement | Décodage (tok/s) | Écart apparié (tok/s) | Premier token (s) | Réponse (s) | Pic RSS (Mio) | Texte identique au recalcul |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Recalcul | 27,41 | — | 2,90 | 7,53 | 1 236 | — |
| 512 | État brut | 27,17 | −0,12 | 0,92 | 5,59 | 1 199 | 0/3 |
| 512 | État Zstandard | 27,36 | −0,05 | 0,89 | 5,54 | 1 199 | 0/3 |
| 4 096 | Recalcul | 26,20 | — | 22,59 | 27,44 | 1 284 | — |
| 4 096 | État brut | 26,19 | −0,12 | 3,62 | 8,47 | 1 264 | 0/3 |
| 4 096 | État Zstandard | 25,88 | −0,30 | 3,61 | 8,52 | 1 264 | 0/3 |

Avec l’état brut, le premier token arrive 1,98 s plus tôt pour 512 tokens
réutilisés et 18,97 s plus tôt pour 4 096 tokens réutilisés. Une réponse de
128 tokens se termine environ 1,35× et 3,24× plus vite. Les écarts appariés
de décodage sur cette série vont de −0,55 à +0,16 tok/s. Les six réponses
obtenues après décompression sont identiques à celles de la restauration
brute correspondante.

## Compression du fichier d’état

| Préfixe | Fichier brut (Mio) | Fichier Zstandard (Mio) | Espace économisé | Restauration brute en cache de pages (ms) | Restauration Zstandard en cache de pages (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 9,12 | 8,27 | 9,3 % | 3,2 | 12,5 |
| 4 096 | 27,50 | 25,05 | 8,9 % | 10,7 | 36,5 |

La sauvegarde de contrôle écrit les deux fichiers. Elle prend 22 ms à
512 tokens et 74 ms à 4 096 tokens en écriture tamponnée. La compression
elle-même prend respectivement 12 et 43 ms. Les temps de restauration
incluent la vérification du préfixe et la copie vers l’état du moteur.

Avec le fichier de 4 096 tokens évincé du cache de pages, la restauration
médiane depuis le NVMe dure 33,1 ms en brut et 51,0 ms en Zstandard sur
trois essais par format. Le premier token arrive en 3,62 et 3,63 s. Ce
test inclut la lecture physique du fichier d’état, avec le GGUF gardé en
cache de pages.

## Capture du contexte entier

| Préfixe | Traitement | Décodage (tok/s) | Écart apparié (tok/s) | Premier token (s) | Réponse (s) | Pic RSS (Mio) | Texte identique au recalcul |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Contexte brut | 27,81 | +0,48 | 0,93 | 5,50 | 1 199 | 0/3 |
| 4 096 | Contexte brut | 26,07 | −0,17 | 3,66 | 8,53 | 1 280 | 0/3 |
| 4 096 | Contexte Zstandard | 26,21 | −0,04 | 3,70 | 8,56 | 1 281 | 0/3 |

Le contexte brut occupe 11,62 Mio à 512 tokens et 47,47 Mio à
4 096 tokens. La capture de séquence écarte les cellules déjà masquées
par la fenêtre glissante. La capture du contexte entier les conserve.
À la restauration, l’API de contexte range les cellules occupées de
façon contiguë et remet la tête d’écriture du cache à zéro.

## Taille du cache KV pendant le décodage

Cette série force F16 ou Q4_0 pour les clés et les valeurs dans le
prototype. Le moteur conserve ses noyaux habituels. Le chemin Q8_0
bénéficie des noyaux spécialisés du projet. Q4_0 emprunte le chemin
CPU générique. Les trois formats reconstruisent leur propre état de
séquence, puis chaque passage restaure le préfixe de 4 096 tokens avant
de générer. Q4_0 désigne ici le format des clés et des valeurs. Les
poids du GGUF restent en Q4_K_M dans tous les passages.

| Format KV | Décodage (tok/s) | Écart apparié vs Q8_0 | Premier token (s) | Pic RSS (Mio) | État brut (Mio) | Texte identique au Q8_0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 actuel | 26,09 | — | 3,59 | 1 264 | 27,50 | — |
| F16 | 25,42 | −0,75 tok/s (−2,9 %) | 3,66 | 1 294 | 51,18 | 0/3 |
| Q4_0 | 22,66 | −3,43 tok/s (−13,2 %) | 7,82 | 1 248 | 14,88 | 0/3 |

Q4_0 économise 12,62 Mio sur le fichier brut (46 %) et environ 16 Mio
de pic RSS. Les trois passages ralentissent. Dans le passage de création
de l’état, le premier token arrive à 39,87 s en Q4_0, contre 22,78 s en
Q8_0 et 22,99 s en F16. Le réglage Q8_0 actuel est conservé pour ce
budget de contexte.

## Restauration avec conservation du placement du cache

Le dernier prototype enregistre les indices physiques des cellules
occupées et la tête d’écriture de chaque cache d’attention. Il restaure
les cellules aux mêmes indices. Il conserve ainsi l’ordre de lecture des
clés et des valeurs attentionnelles après la reprise, y compris dans le
cache circulaire de la fenêtre glissante. Le format expérimental reste
lié au même moteur, au même modèle et aux mêmes paramètres de contexte.

| Préfixe | Décodage recalcul → cache (tok/s) | Écart apparié (tok/s) | Premier token recalcul → cache (s) | Réponse recalcul → cache (s) | Pic RSS recalcul → cache (Mio) | Texte identique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 27,41 → 28,05 | +0,11 | 2,90 → 0,93 | 7,53 → 5,47 | 1 236 → 1 201 | 3/3 |
| 4 096 | 26,20 → 25,86 | −0,34 | 22,59 → 3,65 | 27,44 → 8,54 | 1 284 → 1 284 | 3/3 |

Les écarts appariés vont de −0,36 à +0,89 tok/s à 512 tokens et de
−0,48 à +0,09 tok/s à 4 096 tokens. Un nouveau passage sans restauration
pour la première consigne de chaque budget reproduit les deux sorties de
référence et varie de +0,85 tok/s à 512 et de −0,05 tok/s à 4 096. Le
fichier brut du prototype occupe respectivement 11,63 et 47,50 Mio.

Depuis le NVMe, le préfixe de 4 096 tokens se restaure en 49,9 ms en
médiane, contre 19,9 ms lorsque le fichier est en cache de pages. Le
premier token arrive en 3,67 s et le débit médian est de 25,97 tok/s.
Les trois sorties sont identiques à celles du recalcul.

## Bilan

Le cache de préfixe avec conservation du placement économise près de
19 secondes avant le premier token à 4 096 tokens réutilisés. Le délai
de réponse complet baisse de 69 % et le pic RSS médian reste à
1 284 Mio. Les mesures de décodage varient d’un passage à l’autre.
Les formats F16 et Q4_0 ralentissent le décodage par rapport au Q8_0
sur ce document. Zstandard gagne environ 9 % d’espace sur les fichiers
de séquence mesurés et augmente leur temps de restauration, y compris
depuis le NVMe testé.

Le bénéfice concerne les sessions qui reprennent un préfixe commun. Les
tours successifs d’une conversation réutilisent déjà l’état en mémoire.

## Essai d’intégration retiré

Une version intermédiaire du chat a testé la restauration locale avec une
vérification d’intégrité, une identité de modèle et du binaire, et un
remplacement atomique du fichier. Cette intégration a été retirée. Les
mesures ci-dessous documentent l’essai.

La vérification utilise les mêmes consignes, graines, limites, modèle et
machine que la campagne. Elle compare trois paires par budget avec le
benchmark de l’application. Les passages de référence désactivent le cache.
Le fichier d’état a été créé lors d’un premier passage séparé. Les six
paires produisent exactement le même texte.

| Préfixe | Premier token sans → avec le cache (s) | Réponse de 128 tokens (s) | Décodage (tok/s) | Écart apparié (tok/s) | Pic RSS (Mio) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 2,82 → 0,89 | 7,39 → 5,53 | 27,63 → 27,36 | −0,12 | 1 236 → 1 201 |
| 4 096 | 22,23 → 3,60 | 27,04 → 8,52 | 26,54 → 25,82 | −0,72 | 1 284 → 1 284 |

Le fichier pèse 11,63 Mio à 512 tokens et 47,50 Mio à 4 096. Le
gain mesuré sur le document long vient de la lecture du prompt évitée.
Le débit après le premier token est inférieur de 0,55 à 0,83 tok/s dans
les trois paires longues de cette série. Le cache persistant a été écarté de l’application.

Les essais du chat couvrent le redémarrage, `/new`, la poursuite d’une
conversation, la reprise en terminal ncurses et le retour au calcul normal
avec un contexte différent ou un fichier corrompu. Le lancement en terminal
diffère toujours le chargement du moteur, du GGUF et du cache jusqu’à la
première demande. Un contrôle F16 supplémentaire réutilise 2 048 tokens,
de 11,30 à 3,45 s avant le premier token, avec les mêmes 32 tokens générés.

Les relevés de cette série et les essais d’intégration sont dans
`/tmp/mini-prefix-integration.h5JL4u`.

## Reproduction du prototype initial

Les sources des prototypes, consignes exactes, sorties, mesures JSONL
et le diff du sampler de départ sont dans `/tmp/mini-lmcache.ZgQ8vq`.
Les scripts utilisent un build Ninja natif de la base `f1d9567` avec le
diff `sampler-start.patch`. Exécuter les commandes depuis un checkout de
cette base. La compilation du prototype demande les en-têtes et la
bibliothèque Zstandard.

```sh
cmake --build build --target mini-inference-bench -j 4
study=/tmp/mini-lmcache.ZgQ8vq
python3 "$study/build_probe.py" "$study"
cp "$study/bench" "$study/bench-full"
python3 "$study/build_exact.py" "$study"
for phase in cache whole formats disk repeat exact exact-disk; do
  python3 "$study/run.py" "$phase" >"$study/$phase.jsonl" || break
done
python3 "$study/summarize.py"
```
