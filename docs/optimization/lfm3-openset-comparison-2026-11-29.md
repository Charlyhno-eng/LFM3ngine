# Benchmarks CPU inspirés d’OpenSet LLM

## Correspondance entre les deux moteurs

OpenSet publie son débit pour Ternary-Bonsai-2-27B, basé sur Qwen
et servi avec ses noyaux PTQ1_0 et une tête de prédiction multitoken
(MTP). Mini Inference utilise le GGUF LFM3 1.7B Q4_K_M, dont le
répertoire des tenseurs contient 136 tenseurs Q4_K, 18 Q6_K et 133 F32.
Le GGUF et le chargeur LFM3 de cette version ne fournissent pas de tête
MTP. Les deux moteurs ont donc des charges différentes, même en
décodage sur CPU. [OpenSet LLM, révision examinée](https://github.com/opensetlabs/openset-llm/tree/d47281c2c63a0c95e807def18d93d6279da15aca)

- **Projections.** Le noyau VNNI du brouillon d’OpenSet répartit les
  poids en panneaux de 16 lignes. Le prototype l’applique aux
  multiplications éligibles en décodage à un token, d’abord pour Q4_K
  seul, puis pour Q4_K et Q6_K. Il garde le chargement et le préremplissage
  de Mini Inference. Les panneaux sont construits au premier usage
  et gardés en RAM. La requantification facultative Q6_K vers Q4_K est
  désactivée. [Noyaux OpenSet Q4_K et Q6_K](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/kernels/x1-q4k.inc)
- **Attention.** Mini Inference partage déjà les lectures du cache
  K/V entre quatre têtes de requête. Un témoin revient à l’attention
  de ggml tête par tête, avec le même format de cache. L’autre
  variante s’inspire du préchargement L2 d’OpenSet. Elle précharge
  les 16 positions K/V suivantes à chaque groupe de 16 positions,
  dans les chemins F16 et Q8_0 existants. [Noyau d’attention OpenSet](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/kernels/attn-fast.inc)
- **Décodage spéculatif.** La tête d’OpenSet provient d’un modèle Qwen
  compatible. Aucun portage n’a été mesuré. L’expérience précédente
  sur LFM3 utilisait le modèle lui-même pour proposer des tokens et
  avait ralenti le décodage. [Assemblage MTP d’OpenSet](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/scripts/graft_mtp.py) · [Expérience spéculative de Mini Inference](lfm3-cpu-speculation.md)
- **Traitement de plusieurs requêtes et reprise de préfixe.** Le
  premier vise le débit cumulé entre conversations. La seconde réduit
  le temps de préremplissage. Le benchmark réutilise déjà le contexte
  entre deux tours et chronomètre le décodage de la conversation.
  [Documentation OpenSet](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/README.md)

## Remplacement du moteur complet

Le script d’OpenSet à la révision `d47281c` applique ses dix correctifs
au fork PrismML `e3de715`, daté du 13 octobre 2026. Ce fork contient
LFM2 et LFM2-MoE. Le support LFM3 est arrivé dans llama.cpp en amont
après cette révision. [Révision PrismML](https://github.com/PrismML-Eng/llama.cpp/tree/e3de715222b2667c54a267441159a5729f11155e) · [Ajout de LFM3 dans llama.cpp](https://github.com/ggml-org/llama.cpp/pull/31252)
L’arbre de la branche par défaut de PrismML, consulté à `43f31f400`,
contient également les fichiers LFM2 et LFM2-MoE et aucun fichier
de modèle LFM3. [Arbre des modèles de PrismML](https://github.com/PrismML-Eng/llama.cpp/tree/43f31f400/src/models)

Le serveur exact d’OpenSet a été compilé en Release natif, avec la
configuration statique de son installateur. Lancé en local avec
`llama-server -m "$model" -ngl 0 -t 4 -c 4096 --host 127.0.0.1`,
il a quitté avec le code 1 et le message
`unknown model architecture: 'lfm3'`. Le benchmark Mini Inference,
compilé avec les en-têtes du fork et lié à ses bibliothèques statiques
corrigées, a donné la même erreur. Aucun token n’a été généré.

## Protocole

Intel Core i7-1195G7, quatre cœurs physiques avec AVX-512 VNNI et
VBMI, Linux 6.8.0-147, gouverneur `powersave` et préférence
`balance_performance`. Les binaires Release natifs utilisent GCC
13.3 et llama.cpp b11960, à partir de Mini Inference `cfd80f8`.
Tous les passages ouvrent le même GGUF local de 1 099 627 808 octets,
avec les pages du fichier déjà en cache, quatre threads, une seule
conversation par processus, la graine 2026 et l’échantillonnage
par défaut. Les configurations passent en série et leur ordre tourne.

Les scénarios courts reprennent le récit martien, l’explication du
cache de pages Linux et la file de tâches SQLite de l’étude Kinetic.
Le contexte est de 4 096 tokens avec le cache F16 et une limite de
96 tokens par réponse. Le scénario documentaire fournit les guides
d’architecture et d’utilisation puis demande une procédure de
diagnostic. Il réserve 8 192 tokens de contexte avec le cache Q8_0 et
128 tokens par réponse. [Questions de l’étude Kinetic](kinetic-cpu-comparison-2026-11-29.md#prompts)

Le débit d’une conversation combine les intervalles entre le premier
et le dernier token de chaque réponse. Les temps au premier token
proviennent du benchmark après ouverture du modèle. Le RSS maximal
provient de GNU `time` et inclut les pages du GGUF mappé. Les sorties
complètes des conversations sont comparées par SHA-256.

## Portage du noyau d’attention complet

Le prototype charge le même modèle avec Mini Inference, puis applique
le noyau `attn-fast.inc` complet d’OpenSet au cache F16. Il reprend ses
tuiles de 32 positions, son softmax vectorisé et sa répartition par
tête K/V et segment de contexte. Les adaptations raccordent le
noyau au graphe et prévoient la mémoire de travail nécessaire aux
résultats partiels. Le format Q8_K d’OpenSet demande des dimensions
de tête multiples de 256, alors que LFM3 utilise ici 128. Le noyau
Q8_0 actuel reste donc hors de cette comparaison. [Code du noyau d’OpenSet](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/kernels/attn-fast.inc)

Le scénario documentaire utilise le même texte d’entrée que la
première étude, avec un contexte de 4 096 tokens en F16 et deux
réponses de 128 tokens. Les variantes appliquent le noyau au
préremplissage, au décodage ou aux deux. Les essais courts reprennent
les sections à 96 tokens avec 4 096 tokens de contexte. Une compilation
Release avec optimisation à l’édition des liens (LTO) sert de piste
indépendante. Un prototype AVX-512 accélère la recherche des candidats
parmi les scores de sortie, en conservant l’ordre d’examen des scores
qui peuvent entrer dans le tas.

### Conversation documentaire en F16

Deux séries en ordre inversé. Toutes les réponses atteignent 128 tokens.
Les écarts de débit sont les médianes appariées et leurs plages, et les
autres colonnes donnent les médianes par variante.

| Configuration | Débit | Écart apparié (min. à max.) | Premier token | Durée totale | RSS max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mini Inference | 25,47 tok/s | — | 7,68 s | 18,29 s | 1 200 Mio |
| Noyau OpenSet au décodage | 25,73 tok/s | +1,07 % (−1,67 à +3,80 %) | 8,14 s | 18,66 s | 1 200 Mio |
| Noyau OpenSet au préremplissage | 26,01 tok/s | +2,18 % (−0,46 à +4,83 %) | 8,02 s | 18,34 s | 1 202 Mio |
| Noyau OpenSet sur les deux phases | 25,68 tok/s | +0,86 % (−1,09 à +2,82 %) | 7,75 s | 18,20 s | 1 202 Mio |
| Compilation LTO | 25,90 tok/s | +1,72 % (−0,46 à +3,90 %) | 8,13 s | 18,55 s | 1 200 Mio |

Les gains du noyau changent de signe d’une paire à l’autre. Ses trois
variantes changent le texte sur les deux paires. Le noyau OpenSet
utilise une accumulation F32 pour les valeurs du cache et un softmax
par tuile. Le noyau F16 actuel conserve l’ordre d’opérations de
llama.cpp. Le portage reste expérimental. La compilation LTO a
reproduit le texte de référence.

### Conversations courtes en F16

Six séries appariées, à raison de deux pour le récit, Linux et
SQLite. Toutes les réponses atteignent 96 tokens.

| Configuration | Débit | Écart apparié (min. à max.) | Premier token | Durée totale | RSS max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mini Inference | 27,20 tok/s | — | 0,50 s | 8,00 s | 1 125 Mio |
| Noyau OpenSet au décodage | 27,07 tok/s | −0,63 % (−1,35 à +1,12 %) | 0,49 s | 8,02 s | 1 125 Mio |
| Compilation LTO | 27,13 tok/s | −0,30 % (−0,91 à +0,54 %) | 0,50 s | 7,98 s | 1 125 Mio |
| Recherche AVX-512 dans les scores | 27,29 tok/s | +0,35 % (−0,55 à +1,09 %) | 0,50 s | 7,98 s | 1 125 Mio |

Le noyau OpenSet change le texte dans les six cas. La compilation LTO
et la recherche AVX-512 conservent les textes dans les six cas.
La LTO et la recherche AVX-512 sont écartées au vu des écarts appariés.

## Réglage du contexte sur le moteur actuel

Le même binaire Mini Inference a été relancé avec des budgets de
4 096 et 8 192 tokens. Sur ce CPU et à quatre threads, le premier
réglage utilise le cache F16 et le second le cache quantifié Q8_0.
Le document standard est testé deux fois. Le document étendu ajoute
la [note sur le préremplissage](lfm3-full-model-prefill-2026-11-28.md)
aux deux guides et est testé une fois. Les deux questions et la graine
sont identiques pour les deux configurations de chaque paire.

| Document | 4 096 F16 → 8 192 Q8_0 | Écart apparié | RSS max F16 → Q8_0 |
| --- | ---: | ---: | ---: |
| Deux guides | 26,02 → 26,24 tok/s | +0,86 % (+0,46 et +1,25 %) | 1 200 → 1 187 Mio |
| Deux guides et note technique | 25,24 → 25,66 tok/s | +1,67 % | 1 231 → 1 204 Mio |

Le gain médian des trois paires est de +1,25 %. L’économie de RSS
allant de 12 à 27 Mio concerne les pages réellement touchées. La
durée totale augmente de 0,40 s sur une paire et baisse de 0,13 s
et de 0,21 s sur les deux autres. Les deux réponses atteignent
128 tokens dans chaque essai. Le texte diffère entre F16 et Q8_0
dans les trois comparaisons. Les essais mesurent le débit, la
latence et la mémoire. La qualité des réponses n’a pas été notée.

Ce réglage est disponible pour le chat depuis la racine du dépôt.

```sh
MINI_CONTEXT=8192 ./build/mini-inference
```

## Panneaux Q4_K et Q6_K

Deux séries de trois configurations par scénario donnent six
comparaisons appariées pour chaque variante. Le débit global est la
médiane des six conversations, et l’écart apparié est la médiane
des six rapports variante / référence, moins 1.

| Configuration | Récit, tok/s | Linux, tok/s | SQLite, tok/s | Global, tok/s | Écart apparié (min. à max.) | RSS max médian |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mini Inference, GGUF mappé | 26,51 | 27,06 | 27,02 | 27,03 | — | 1 124 Mio |
| Panneaux OpenSet Q4_K | 23,35 | 23,77 | 23,22 | 23,62 | −12,44 % (−15,22 à −11,27 %) | 1 826 Mio |
| Panneaux OpenSet Q4_K + Q6_K | 22,09 | 21,99 | 22,03 | 22,03 | −18,32 % (−19,01 à −15,24 %) | 2 183 Mio |

Au deuxième tour, une fois les panneaux déjà construits, les écarts
appariés sont de −7,84 % et −11,79 %. Le délai médian au premier
token du premier tour est de 0,49 s sur la référence, 0,50 s avec
les panneaux Q4_K et 0,81 s avec les deux formats. La durée
totale des deux tours passe de 8,04 s à 9,08 s ou 10,00 s.
Les deux variantes produisent un texte différent de la référence
dans chacune des six conversations, pour le même nombre de tokens.
OpenSet signale un ordre de calcul flottant différent dans ses noyaux
du brouillon. Les deux variantes ont été écartées.

## Attention avec les caches F16 et Q8_0

Trois séries comparent les trois configurations de la conversation
documentaire. Elles utilisent le même binaire instrumenté et le même
format de cache. Le gain du regroupement compare la version groupée
au chemin tête par tête. L’écart du préchargement compare son ajout
au chemin groupé.

| Comparaison | Débit médian avant → après | Écart apparié (min. à max.) | RSS max médian avant → après |
| --- | ---: | ---: | ---: |
| F16, tête par tête → quatre têtes groupées | 26,92 → 27,16 tok/s | +1,07 % (+0,73 à +1,24 %) | 1 125 → 1 125 Mio |
| F16, quatre têtes groupées → avec préchargement L2 | 27,16 → 27,17 tok/s | −0,21 % (−1,93 à +1,90 %) | 1 125 → 1 125 Mio |
| Q8_0, tête par tête → quatre têtes groupées | 25,17 → 26,43 tok/s | +4,99 % (+2,22 à +5,11 %) | 1 187 → 1 187 Mio |
| Q8_0, quatre têtes groupées → avec préchargement L2 | 26,43 → 26,07 tok/s | −1,27 % (−1,32 à −0,34 %) | 1 187 → 1 187 Mio |

En F16, deux séries de trois configurations par scénario donnent six
paires pour chaque comparaison. La faible différence entre les
médianes brutes avec et sans préchargement s’inverse après
appariement des passages. La durée médiane des deux tours est de
8,04 s tête par tête, 7,98 s avec regroupement et 7,99 s avec
regroupement et préchargement.

Les réponses d’une conversation sont identiques entre les trois
configurations d’attention, avec le même nombre de tokens. En
Q8_0, le délai médian au premier token du premier tour reste
voisin de 8,1 s. Le regroupement fait passer la durée médiane de
la conversation de 18,80 s à 18,33 s. L’ajout du préchargement la
porte à 18,47 s. Le moteur actuel conserve le regroupement sur
les deux formats. Le préchargement expérimental est écarté.

## Reproduire la référence

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target mini-inference-bench --parallel 4
/usr/bin/time -f 'RSS max %M Kio | durée %e s' \
  ./build/mini-inference-bench --model "$model" -t 4 -c 4096 -n 96 -s 2026 \
  -p "$first" -p "$second"
```

Définir `model` sur le GGUF local et renseigner les deux questions
de la conversation dans `first` et `second`. Pour le scénario
documentaire, utiliser `-c 8192 -n 128` et ajouter le contenu de
`docs/architecture.md` puis de `docs/linux.md` après
« Documentation: », en ramenant les espaces et retours à la ligne
à un seul espace entre les mots.

> Write a maintainer onboarding guide based on the following project documentation. Cover the build, model loading, terminal workflow and lifecycle of an answer. Write in paragraphs, with specific commands and concrete details. Documentation:

> Based on the same documentation, write a checklist for diagnosing a model that opens successfully but appears to stall during an interactive reply. Explain what to inspect and how to reproduce with redirected input.
