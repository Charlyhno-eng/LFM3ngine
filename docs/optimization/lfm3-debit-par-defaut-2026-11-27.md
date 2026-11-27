# Débit de génération de LFM3 avec les réglages par défaut

27 novembre 2026. Mesures sur un Core i7-1195G7 sous Linux avec
LFM3 1.7B Q4_K_M, llama.cpp b11960 et un build Release natif GCC 13.3.
Le témoin inclut les [changements OpenSet précédents](lfm3-openset-cpu-2026-11-27.md).
Le GGUF est mappé et chaud dans le cache de pages. Le contexte est de
4 096 tokens, avec quatre threads automatiques et le sampler standard.
La graine 2026 fixe les réponses. Le bureau demeure actif.

Les questions demandent un récit sur Mars, une explication en français
du cache de pages Linux et une implémentation de cache LRU en Python.
Le débit couvre l’intervalle entre le premier et le dernier token
échantillonné. Le temps au premier token démarre à la soumission du
prompt une fois le modèle chargé. Le RSS maximal provient de
`/usr/bin/time`. [Consignes complètes](reference-cpu-2026-11-27.md#reproduire-la-mesure-de-référence)

## Présélection exacte avant le tirage

Le moteur garde les 114 meilleurs logits bruts du vocabulaire de
128 000 entrées. La pénalité de répétition peut abaisser au plus 64
de ces scores. Le sampler de llama.cpp applique cette pénalité sur la
liste réduite puis le moteur trie à nouveau pour isoler les 50 candidats.
Il vérifie que le 50ᵉ score corrigé dépasse le meilleur score brut
écarté. En cas d’égalité dans le classement utile ou à sa limite,
le sampler d’origine reprend la sélection. La température et le tirage
sont toujours calculés par llama.cpp.

Le moteur utilise un tableau de 256 candidats sur la pile. À chaque
remplissage, il relève le seuil à partir du 115ᵉ score brut et réutilise
le tableau pour la suite du balayage. Le tableau complet du vocabulaire
est réservé aux cas qui empruntent le sampler d’origine.

## Prototype de pénalité indexée

Le premier sampler reçoit les 128 000 candidats dans l’ordre du
vocabulaire. Le témoin recherche chaque ID dans la table des tokens
récents. L’optimisation parcourt les entrées de cette table, qui en
contient au plus 64, et indexe directement les candidats. Chaque
logit subit la même formule. Une chaîne qui a déjà réorganisé ou
filtré les candidats continue à chercher leurs IDs. Le top-50, la
température et le tirage utilisent les implémentations de llama.cpp.

Une sonde du moteur synchronise le backend avant d’isoler
`llama_sampler_sample`. Sur l’explication, deux paires de 96 tokens
avec affinité `0-3` donnent 0,836 et 0,935 ms par token pour le témoin,
puis 0,247 et 0,275 ms pour la variante. Les médianes passent de 0,886 à
0,261 ms, soit **0,625 ms économisée par token**. Le texte est identique.
Un contrôle compare également les logits bit à bit avec et sans
indexation après insertion, éviction et remise à zéro de l’historique.
Il couvre le cas d’un top-k placé avant la pénalité.

## Débit obtenu avec l’indexation seule

Quatre paires alternées de 128 tokens par question, sans affinité
imposée. La variation est la médiane des écarts au sein des paires.

| Réponse | Témoin, tok/s | Pénalité indexée, tok/s | Variation appariée | Premier token médian |
| --- | ---: | ---: | ---: | ---: |
| Récit sur Mars | 23,95 | 24,32 | +1,50 % | 0,56 → 0,56 s |
| Cache de pages Linux | 23,90 | 24,20 | +0,99 % | 0,61 → 0,61 s |
| Cache LRU en Python | 23,56 | 24,33 | +3,25 % | 0,62 → 0,62 s |

Les 12 paires reproduisent le texte et le nombre de tokens. Les
écarts du RSS maximal médian vont de −0,07 à +0,33 Mio.

Deux paires de sondage supplémentaires de 96 tokens donnent
+4,7 %, +0,8 % et +1,4 % pour la présélection face à l’indexation,
avec environ 1,5 Mio de RSS maximal économisé en médiane. Dans la
sonde isolée sur le cache Linux, les deux variantes passent
respectivement 0,253 et 0,137 ms par token à échantillonner.

## Mesure de la version finale

Quatre nouvelles paires de 128 tokens par question, avec les réglages
de l’application et l’ordre de passage alterné. Le tableau compare
les médianes. Le pourcentage indique l’écart médian au sein des paires.

| Réponse | Témoin, tok/s | Présélection, tok/s | Variation appariée | Premier token médian |
| --- | ---: | ---: | ---: | ---: |
| Récit sur Mars | 23,74 | 24,50 | +2,68 % | 0,555 → 0,560 s |
| Cache de pages Linux | 23,86 | 24,41 | +2,13 % | 0,600 → 0,605 s |
| Cache LRU en Python | 23,65 | 24,30 | +1,93 % | 0,620 → 0,620 s |

Le binaire final est plus rapide dans les 12 paires. Le texte et le
nombre de tokens coïncident dans chacune. Le RSS maximal médian baisse
de 1,48 à 1,67 Mio selon la question. Ces écarts ont été mesurés sur un
seul CPU. La présélection est activée par défaut.

Une sonde compare les 50 candidats et leurs logits à ceux du sampler
complet sur 373 jeux de scores. Elle vérifie le repli en cas d’égalité,
de NaN ou de vocabulaire trop petit. Un essai de conversation arrête
un récit à 24 tokens, vérifie le contexte au tour suivant puis confirme
la remise à zéro. Les builds terminal et GTK passent et l’accueil X11
conserve son empreinte SHA-256.

## Noyaux et réglages explorés

- **Threads et attente du pool.** Deux séries alternées de 72 tokens
  par question. Passer à cinq threads donne +2,8 %, +3,6 % et −2,4 %
  en médiane appariée sur le récit, l’explication et le code. Huit
  threads reculent de 16 à 21 %. Le niveau de polling 10 donne +6,2 %,
  +2,6 % et −2,2 %. Les quatre threads automatiques et l’attente
  bloquante restent actifs par défaut.
- **Projections Q4_K/Q6_K et activations Q8_K.** Deux séries de 96
  tokens. La variante qui écrit le produit scalaire directement
  dans le vecteur de sortie donne +1,2 %, −6,3 % et +0,3 % en médiane
  appariée. La quantification d’activation AVX2 donne +1,1 %, −8,9 %
  et −1,4 %. Les sorties coïncident avec celles du témoin.
- **Fusion du FFN et attention groupée F16.** Les essais reprennent
  l’idée de regrouper les projections de l’entrée et de partager
  l’élargissement des clés et valeurs entre les têtes. La fusion
  seule donne −5,4 %, −7,0 % et +6,0 % sur deux séries de 96 tokens.
  L’attention groupée F16 seule donne −1,2 %, −19,3 % et −0,7 %
  sur deux séries de 160 tokens avec affinité `0-3`. La combinaison
  avec le sampler et la quantification AVX2 donne +6,7 %, +3,9 %
  et −13,4 % dans ces séries. Ces chemins restent expérimentaux.
  [Fusion OpenSet](https://github.com/opensetlabs/openset-llm/blob/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/patches/0002-k6-decode-state-fusions.patch) · [Attention OpenSet](https://github.com/opensetlabs/openset-llm/blob/1a69e6bb306c534ff5c48b3688f4d680e7a8d0ca/kernels/attn-fast.inc)
- **Projection et quantification locale par thread.** Ce prototype
  combine la fusion FFN, la quantification AVX2 dans chaque worker
  et la pénalité indexée. Face à l’indexation seule, deux paires de
  96 tokens donnent +3,9 %, −0,02 % et +1,0 % en médiane appariée.
  Les sorties coïncident. La variante reste expérimentale.
- **Pénalités appliquées sur une copie des logits bruts.** Cette
  variante copie les 128 000 scores dans un tableau de flottants puis
  indexe directement les tokens récents avant le top-50. Elle gagne
  +2,9 %, +0,8 % et +1,0 % face à l’indexation seule, sur deux paires de
  96 tokens. La présélection affiche des débits comparables avec un
  RSS médian inférieur sur ces trois questions. La copie reste à l’état
  de prototype.

## Reproduire

Conserver le binaire témoin construit avant le changement. Recompiler
la cible `mini-inference-bench` en Release, sans le mode expérimental
de décodage spéculatif. Employer la même question pour chaque paire.

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --context 4096 --seed 2026 \
  --runs 4 --tokens 128
```
