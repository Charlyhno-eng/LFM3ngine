# Débit d’attention sur les conversations longues

À chaque token généré, les couches d’attention consultent les clés et les
valeurs des positions précédentes. Le travail augmente avec la quantité
d’historique utilisée. Les mesures ci-dessous portent sur ce débit de
décodage, calculé à partir du deuxième token de chaque réponse. Le délai
au premier token inclut la préparation du tour.

## Conditions

LFM3 1.7B Q4_K_M, GCC 13.3.0 en Release natif et llama.cpp b11960, quatre
threads sur un Core i7-1195G7 sous Linux 6.8, sur secteur. La référence est
`f1d9567` avec la modification locale du sampler déjà présente, partagée
par toutes les variantes. Les benchmarks utilisent le sampler du chat et
le fichier du modèle en cache. Le RSS est le pic reporté par GNU time.

## Mesure de la baisse

Le scénario SQLite atteint 448 tokens par tour et conserve le contexte
sur les huit tours. Les mesures de référence, en tokens/s, sont 32,11,
31,68, 31,04, 31,29, 30,59, 30,43, 30,54 et 29,81. Le débit du
dernier tour est inférieur de 7,2 % à celui du premier. Le premier
token du dernier tour arrive en 0,39 s. Une partie des essais
exploratoires a coïncidé avec des compilations locales.

## Essais documentaires

Les premiers messages contiennent 3 172, 6 869 ou 14 834 tokens de
documents. Le deuxième message demande un plan de validation basé sur
la réponse. Les deux passages à 8 192 tokens emploient des graines et
des limites de génération différentes pour varier les réponses. Le
tableau compare chaque build à la référence de son propre passage.

| Cache et budget | Variante | Débit du premier tour, tok/s | Débit du suivi, tok/s | Pic RSS, Mio de la référence puis de la variante |
| --- | --- | ---: | ---: | ---: |
| F16 · 4 096 | Scores par paires et accumulation par quatre vecteurs | 29,17 → 25,71 | 25,79 → 27,09 | 1 292 → 1 292 |
| Q8_0 · 8 192 | Accumulation des valeurs par groupes de positions | 28,85 → 27,67 | 28,91 → 27,41 | 1 310 → 1 309 |
| Q8_0 · 16 384 | Accumulation des valeurs par groupes de positions | 23,51 → 18,86 | 20,77 → 22,36 | 1 418 → 1 418 |
| Q8_0 · 8 192 | Accumulation groupée et une tête K/V par thread | 27,13 → 27,96 | 28,05 → 28,22 | 1 310 → 1 310 |
| Q8_0 · 8 192 | Variante précédente avec une passe dédiée aux scores | 27,13 → 28,01 | 28,05 → 25,76 | 1 310 → 1 310 |

Les réponses comparées sont identiques octet pour octet. Les mesures
F16 et Q8_0 à 8 192 de 192 tokens utilisent la graine 711. Le premier
essai à 8 192 et celui à 16 384 utilisent la graine 2026 et 128 tokens
par réponse.

## Mesures isolées et choix final

Le premier prototype F16 modifie à la fois le calcul des scores et
l’accumulation des valeurs. Avec le document de 3 172 tokens suivi de
cinq questions à 96 tokens par réponse et les workers fixés sur quatre
cœurs physiques, deux passages dans chaque ordre donnent une médiane
de 27,66 tok/s pour la référence et 26,93 tok/s pour ce prototype.

Un build instrumenté exécute les quatre combinaisons sur les mêmes
tenseurs, en faisant tourner leur ordre à chaque appel. La mesure
additionne le temps CPU de chaque worker dans le noyau pour un contexte
d’attention d’au moins 3 072 positions. Sur 8 360 appels par variante,
la référence prend 198,5 µs par appel, les scores par paires prennent
210,7 µs et la combinaison prend 195,1 µs. L’accumulation seule prend
185,7 µs (−6,4 %). Elle traite quatre vecteurs par tête à la fois et
réutilise chaque diffusion du poids sur quatre vecteurs. Cette
modification est retenue. Le calcul des scores par paires est écarté.

Une paire de validation à 4 096 tokens, avec la seule modification
retenue et le document de 3 172 tokens, donne 27,76 → 28,10 tok/s au
premier tour (+1,2 %) et 27,56 → 27,75 tok/s au suivi (+0,7 %). Les
deux réponses de 192 tokens sont identiques octet pour octet, avec
la graine 711. Le délai au premier token du suivi est de 0,37 s dans
les deux builds. Le pic RSS est de 1 292 Mio dans les deux builds et
la durée totale passe de 28,63 à 28,21 s. L’écart de débit global
reste petit par rapport aux variations observées entre les passages.
Les 20 comparaisons directes du noyau F16 donnent les mêmes résultats
bit pour bit avec des masques absents, partiels et complets. Le chat
en entrée redirigée a traité une question, son suivi et une nouvelle
question après `/new` à 4 096 et 8 192 tokens.

La même instrumentation sur 8 360 appels Q8_0 donne 296,4 µs pour la
référence, 281,8 µs pour l’accumulation groupée, 300,9 µs avec la
répartition par tête K/V et 278,6 µs avec une passe supplémentaire pour
les scores. Les variantes Q8_0 sont écartées, car les gains mesurés
dans le noyau ou sur un tour ne se répètent pas de façon cohérente
à l’échelle des réponses.

## Reproduction

Compiler le benchmark en Release et passer explicitement le modèle.
L’essai de conversation réutilise le même contexte pour les huit tours.

```sh
cmake --build build --target mini-inference-bench -j 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
/usr/bin/time -f 'RSS %M KiB | wall %e s' ./build/mini-inference-bench \
  --model "$model" -t 4 -c 4096 -s 2026 -n 448 --report-every 128 \
  -p 'Explain how a SQLite-backed task queue can survive crashes. Discuss transaction boundaries, leases and idempotency in depth, with concrete examples.' \
  -p 'Develop the schema and SQL transaction for claiming jobs in that queue. Walk through concurrent workers and failure cases in depth.' \
  -p 'Write a Python worker for the same queue, including retries and graceful shutdown. Explain the reasoning behind the design in detail.' \
  -p 'How would you instrument the worker and the queue? Develop a practical observability plan and walk through an incident in detail.' \
  -p 'Design the recovery procedure for expired leases and jobs with ambiguous external side effects. Use concrete examples from our design.' \
  -p 'Review how the system behaves when it reaches heavy load. Discuss WAL checkpoints, contention, backpressure and what we should measure.' \
  -p 'Write an integration test plan for the design, with examples that reproduce failures at the transaction boundaries.' \
  -p 'Prepare an operational runbook for the system we have designed. Explain how to diagnose and recover from several realistic incidents.'
```

Les essais documentaires reprennent les consignes longues de la campagne
CPU du 30 novembre. Le cas F16 prend les 12 000 premiers caractères de
la consigne à 8 192 tokens et coupe à la dernière fin de ligne. Ajouter
un second `-p` à la même invocation avec la question ci-dessous.
[Campagne de débit CPU](lfm3-throughput-campaign-2026-11-30.md#attention-avec-un-historique-long)

> Expand on one of the trade-offs from your answer and develop a concrete validation plan based on the reports.

Les mesures brutes et scripts de cette session sont dans
`/tmp/mini-long-chat.qdYGsd`.
