# Blocs de 256 poids pour la projection de sortie LFM3

La projection à 2 bits du vocabulaire partage désormais un facteur d’échelle
entre 256 poids. Le bloc correspond à un bloc d’activation Q8_K. Le noyau
additionne les quatre produits entiers SIMD avant d’appliquer le facteur
d’échelle. Chaque thread prépare une fois par token la correction qui
convertit les codes non signés en niveaux signés. L’instruction GFNI
décode les bits des poids quand elle est disponible à la compilation.
La variante AVX-512 utilise des décalages et des masques.

La projection du vocabulaire passe de 70,31 à 64,45 Mio. Pour chaque token
généré, le moteur recalcule les scores des 2 048 candidats et des tokens de
fin de génération avec les poids Q6_K du GGUF. Les nouveaux facteurs
d’échelle peuvent modifier la présélection. L’accélération est automatique
avec la [commande de base](../linux.md#automatic-generation-acceleration).

## Protocole

Les essais utilisent exclusivement `LFM3-1.7B-Q4_K_M.gguf` sur un
Intel Core i7-1195G7 sous Linux, sur secteur. Les deux binaires utilisent
llama.cpp b11960, GCC 13.3 en Release avec les instructions natives,
quatre threads et les pages du GGUF déjà en cache. La référence est la
version `2246aa0` avec la projection à 2 bits par blocs de 64, déjà
activée par défaut.

Les six paires de comparaison génèrent jusqu’à 192 tokens avec le
sampler par défaut, la graine 2026 et un contexte de 4 096 tokens en F16.
Les processus sont lancés en série et l’ordre alterne entre les consignes.
Les mesures de débit excluent le premier token. GNU `time` mesure
le temps total et le pic de RSS. Les comparaisons de texte utilisent le
SHA-256 de la sortie standard.

## Débit de génération

| Réponse | Blocs de 64, tok/s | Blocs de 256, tok/s | Gain |
| --- | ---: | ---: | ---: |
| Éviction des pages mémoire sous Linux | 25,01 | 25,82 | +3,24 % |
| Récit de l’horlogère et du phare | 25,49 | 26,42 | +3,65 % |
| File de tâches Python et SQLite | 25,58 | 27,09 | +5,90 % |
| Diagnostic des pertes de chaleur d’une maison | 26,40 | 27,35 | +3,60 % |
| Tampon circulaire en C11 | 25,27 | 25,90 | +2,49 % |
| Récit en espagnol sur la récupération d’eau | 25,95 | 26,66 | +2,74 % |

Le gain apparié médian est de 3,42 % en débit et le temps total baisse
de 3,01 %. Le premier token arrive entre 0,00 et 0,04 s plus tôt. Le pic
de RSS diminue de 5,6 à 6,1 Mio. Les six paires donnent le même texte
à l’octet près. Les blocs de 256 sont conservés.

Sur le récit prolongé à 320 tokens, le benchmark compilé dans le dépôt
passe de 25,32 à 26,51 tok/s (+4,70 %) avec le même texte. Le temps
total passe de 13,65 à 13,07 s et le pic de RSS baisse de 6,1 Mio.

## Vérification des candidats

Un benchmark instrumenté a recalculé les 128 000 scores Q6_K à chaque
étape des six consignes, limitées à 64 tokens. Il a comparé les meilleurs
scores avec ceux couverts par la présélection, avant la pénalité de
répétition. Les trois variantes ont généré le même texte.

| Taille du bloc | Meilleurs tokens écartés sur 384 étapes | Top 50 écartés sur 19 200 | Top 114 écartés sur 43 776 |
| --- | ---: | ---: | ---: |
| 64 | 0 | 0 | 30 |
| 128 | 0 | 1 | 34 |
| 256 | 0 | 1 | 46 |

Les deux chemins SIMD, avec et sans GFNI, ont reproduit les scores d’un
calcul scalaire de la projection à 2 bits sur 16 384 lignes de test. Le
binaire compilé dans le dépôt a reproduit les sorties du prototype à
quatre threads avec le sampler par défaut et en greedy. À trois threads,
il a reproduit la sortie de la version de référence.

Le lancement sans arguments a laissé le moteur et le GGUF hors de la
mémoire jusqu’à la première question. Le processus occupait 2 052 Kio de
RSS à l’accueil. Le test a généré deux réponses dans la même conversation
puis une nouvelle réponse après réinitialisation et rechargement.

## Autres essais

| Variante | Écart médian de débit lors du premier essai, sur trois consignes | Décision |
| --- | ---: | --- |
| Projection transposée, 16 lignes SIMD | +0,55 % | Écartée |
| Projection transposée, quatre lignes SIMD | +0,63 % | Écartée |
| Fusion des deux projections FFN et du SwiGLU | −0,11 % | Écartée |
| Recalcul Q6_K dans l’ordre du fichier avec prélecture | −3,59 % | Écartée |
| Présélection en deux passes, moitié des dimensions puis projection complète sur 8 192 candidats | −0,83 % | Écartée |
| Projection sur 1 536 dimensions et recalcul de 2 048 candidats | +1,16 % | Écartée, débit variable |
| Pages mémoire de 2 Mio pour la projection | −1,24 % | Écartée |
| Filtre SIMD du sampler | −3,33 % | Écarté |

Face aux blocs de 64, les prototypes de 128 et 256 poids ont donné
respectivement +4,14 % et +6,95 % en médiane sur six paires de 192 tokens
avec deux graines. Les mesures ont varié avec la charge de la machine.
Sur le profilage de l’explication Linux, le thread principal a consacré
3,68 ms par étape au calcul des scores approchés et à la sélection des
candidats avec les blocs de 64, 2,91 ms avec 128 et 2,62 ms avec 256.
Le binaire final prépare aussi la correction au niveau du bloc de 256.

Un prototype du cache d’attention Q8_0 a regroupé 32 positions pour
garder l’accumulation des valeurs dans les registres SIMD. Deux paires
de 128 tokens, dans un contexte de 8 192, demandaient de construire un
protocole à partir des guides d’architecture et d’utilisation sous Linux.
Les deux variantes utilisaient la projection de référence par blocs de 64. Le débit a
évolué de 25,05 à 25,19 puis de 25,44 à 25,55 tok/s. Les textes ont
correspondu exactement. Ce gain de 0,43 à 0,56 % sur une seule consigne
est resté au stade du prototype.

## Reproduction

Sauvegarder le benchmark de référence, puis compiler la version actuelle.
Alterner les deux binaires avec la même consigne et comparer leur sortie.

```sh
cmake --build build --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
prompt='Explique en profondeur comment Linux décide quelles pages mémoire évincer sous pression. Développe avec un exemple concret qui oppose les pages anonymes et celles associées à des fichiers.'
reference=/path/to/reference/mini-inference-bench
/usr/bin/time -f '%M KiB %e s' "$reference" --model "$model" \
  --threads 4 --context 4096 --seed 2026 --max-tokens 192 --prompt "$prompt" > /tmp/lfm3-before.txt
/usr/bin/time -f '%M KiB %e s' ./build/mini-inference-bench --model "$model" \
  --threads 4 --context 4096 --seed 2026 --max-tokens 192 --prompt "$prompt" > /tmp/lfm3-after.txt
cmp /tmp/lfm3-before.txt /tmp/lfm3-after.txt
```

Les scripts et les mesures brutes de cette campagne sont dans
`/tmp/mini-lfm3-next/`.
