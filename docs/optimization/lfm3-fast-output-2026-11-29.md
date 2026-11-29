# Projection de sortie rapide pour LFM3 sur CPU

Ce rapport décrit la première version, avec un facteur d’échelle pour
64 poids. Le moteur actuel regroupe les poids par blocs de 256.
[Mesures de la version actuelle](lfm3-output-blocks-2026-11-29.md)

LFM3 classe 128 000 tokens à chaque étape de génération. La matrice Q6_K
qui attribue ces scores pèse 215 040 000 octets dans le GGUF testé. Le
moteur construit en mémoire une représentation à 2 bits de cette
matrice. Il présélectionne 512 tokens par thread, puis recalcule leur
score avec la matrice Q6_K d'origine. Il recalcule aussi le score des
tokens de fin de génération. Les poids du modèle et les embeddings
d'entrée viennent du GGUF d'origine.

Mini Inference active automatiquement cette accélération au lancement
habituel. Elle nécessite quatre threads, un GGUF compatible et un build
GCC x86-64 avec AVX-512BW, AVX-512VL et VNNI. Le moteur alloue environ
70 Mio à la première utilisation et réutilise les poids à 2 bits sur les
tours suivants. Il calcule le score de tout le vocabulaire lorsque
l'accélération est indisponible. Le tri approximatif peut écarter un
candidat viable et modifier le texte généré.

## Protocole

CPU Intel Core i7-1195G7, Linux, GCC 13.3 Release natif, llama.cpp
b11960, quatre threads et pages du modèle déjà en cache. Toutes les
mesures utilisent `mini-inference-bench` et le même
`LFM3-1.7B-Q4_K_M.gguf` de 1 099 627 808 octets. Chaque essai repart
d'un nouveau processus avec un contexte de 4 096 tokens et un cache
d'attention F16. L'ordre de passage des deux configurations alterne.
Le débit exclut le premier token. La RAM est le pic de RSS du processus.
Le temps total couvre le chargement, la génération et la sortie.

Les consignes de débit sont une horlogère sur une île pendant une
tempête, une explication française de l'éviction des pages mémoire
sous Linux et une file de tâches Python avec SQLite. Deux autres
consignes, sur le transfert thermique en français et la récupération
d'eau dans une ville côtière en espagnol, servent à vérifier le mode
greedy.

## Résultats du binaire final

Les réponses de 192 tokens utilisent l'échantillonnage du chat avec la
graine 2026. Le récit plus long s'arrête de lui-même après 304 tokens.
Pour cette campagne, le même binaire permettait de comparer le calcul
complet et le tri avec la même consigne.

| Réponse | Calcul complet, tok/s | Tri accéléré, tok/s | Gain de débit | Temps total |
| --- | ---: | ---: | ---: | ---: |
| Récit, 192 tokens | 24,57 | 27,27 | +10,99 % | 8,53 → 7,92 s |
| Cache mémoire Linux, 192 tokens | 24,91 | 28,14 | +12,97 % | 8,56 → 7,84 s |
| Code Python et SQLite, 192 tokens | 25,31 | 27,44 | +8,42 % | 8,40 → 8,00 s |
| Récit complet, 304 tokens | 25,75 | 28,02 | +8,82 % | 12,59 → 11,79 s |

Sur les trois paires de 192 tokens, le gain apparié médian est de
10,99 % en débit et de 7,15 % en temps total. Le premier token arrive
0,15 à 0,18 s plus tard. Le pic de RSS augmente d'environ 70 Mio.
Les quatre paires reproduisent le même texte à l'octet près.
Les deux réponses greedy supplémentaires de 96 tokens sont aussi
identiques. Sur le transfert thermique, le débit passe de 24,42
à 28,37 tok/s. Sur le récit en espagnol, il passe de 25,64 à
27,48 tok/s.

Une première version à préparation scalaire avait donné +8,92 %
en médiane sur six paires de 192 tokens avec deux graines, avec le
même texte dans chaque paire. La préparation vectorisée de la
version finale réduit le délai au premier token de 0,57 à 0,58 s
par rapport à cette version dans les trois comparaisons sur 128 tokens.

Le test du chat en entrée redirigée a vérifié le chargement différé,
deux tours, puis une nouvelle réponse après réinitialisation et
rechargement du GGUF. Au démarrage, le processus occupait 2 084 Kio
de RSS. Le moteur et le modèle étaient chargés à la première question.

## Vérification de l’activation par défaut

Trois essais appariés de 192 tokens, sur le même CPU et le même GGUF,
comparent l’ancien calcul complet au binaire actuel en lançant le
benchmark sans variable d’environnement `MINI_*`.

| Réponse | Calcul complet, tok/s | Binaire actuel, tok/s | Gain |
| --- | ---: | ---: | ---: |
| Cache mémoire Linux | 24,79 | 28,07 | +13,2 % |
| Récit | 25,57 | 28,00 | +9,5 % |
| Code Python et SQLite | 25,75 | 27,79 | +7,9 % |

Le texte est identique à l’octet près dans les trois paires. Le pic
de RSS augmente de 70 à 71 Mio et le premier token arrive 0,11 à 0,18 s
plus tard. L’activation automatique est conservée.

Le lancement direct du chat sans réglage a également été vérifié. Le
moteur et le GGUF restent absents de la mémoire au démarrage (2 084 Kio
de RSS). Les trois réponses du test, dont une après rechargement,
atteignent 28,76 à 28,81 tok/s.

## Autres essais

| Variante | Débit sur les réponses naturelles | Décision |
| --- | --- | --- |
| Projections FFN et SwiGLU fusionnées, tuiles de 64 | +0,71 % à +4,02 % sur trois essais courts | Prototype séparé |
| Projection à 4 bits, avec recalcul des lignes près du seuil | −5,03 % à −10,80 % | Écartée |
| Projection à 1 bit, 8 192 candidats | +0,07 % sur le récit et −5,14 % sur Linux, par rapport au prototype à 2 bits | Écartée |
| Tri à 2 bits, 1 024 candidats au total | +9,25 % à +13,57 % sur trois essais courts, huit scores manquants dans le top 50 du test Linux | Élargi à 2 048 candidats |

Dans la variante à 4 bits, une borne fondée sur la norme du résidu
fait recalculer entre 22 % et 65 % du vocabulaire avec les poids
d'origine. Le coût de ces lectures s'ajoute à celui de la projection
approchée. En 1 bit, le tri écarte un candidat du top 50 sur chacune
des deux consignes auditées.

Le tri à 2 bits de 2 048 candidats conserve le premier candidat et
le top 50 sur les 480 étapes auditées à 96 tokens pour chacun des
trois prompts de débit et des deux prompts supplémentaires. Il écarte
20 candidats sur l'ensemble des 54 720 scores du top 114. Cet audit
conserve le calcul complet pour séparer la couverture du tri de ses
effets éventuels sur la suite de la réponse.

## Reproduction

Pour reproduire la comparaison, utiliser un binaire de référence qui
calcule le score de tout le vocabulaire et le binaire actuel.

```sh
cmake --build build --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
question='Explique en profondeur comment Linux décide quelles pages mémoire évincer sous pression. Développe avec un exemple concret qui oppose les pages anonymes et celles associées à des fichiers.'
reference=/path/to/reference/mini-inference-bench
/usr/bin/time -f '%M KiB %e s' "$reference" \
    --model "$model" --threads 4 --context 4096 --seed 2026 --max-tokens 192 --prompt "$question"
/usr/bin/time -f '%M KiB %e s' ./build/mini-inference-bench \
    --model "$model" --threads 4 --context 4096 --seed 2026 --max-tokens 192 --prompt "$question"
```

Les mesures brutes, les binaires de comparaison et les scripts de la
campagne sont dans `/tmp/mini-lfm3-max/`.
