# Décodage spéculatif de LFM3 sur CPU

27 novembre 2026. Le prototype propose des tokens à partir du même GGUF,
puis les vérifie par lots de deux à quatre positions. Il reste accessible
dans `mini-inference-bench` avec `MINI_SPECULATIVE_BENCH=ON`. Les builds
standard de l’application utilisent le décodage à une position.

## Implémentation

Le brouillon part de l’état d’attention et de convolution de la séquence
vérifiée. Il saute certaines branches FFN et choisit son argmax. Par
défaut, le masque `0x222222` saute les branches des couches 1, 5, 9, 13,
17 et 21 en numérotation à partir de zéro. Le modèle complet vérifie le
bloc à partir du dernier token émis, avec le sampler habituel et des
logits pour chaque position. Au premier rejet, le moteur retire la suite
du bloc et restaure l’état récurrent lors du décodage suivant. Si l’arrêt
intervient avant la fin d’un bloc ou de la restauration, le tour suivant
rejoue le préfixe déjà décodé token par token depuis le préremplissage
sauvegardé. Le prototype utilise un seul modèle mappé. [Draft & Verify](https://aclanthology.org/2024.acl-long.607/)

## Mesures

Core i7-1195G7, LFM3 1.7B Q4_K_M, quatre threads CPU, contexte de 4 096
tokens, un lancement à la fois avec le modèle en cache de pages. Build
Release natif, llama.cpp b11960. Le scénario reprend les trois questions
de référence, avec sélection greedy pour le récit et le code, puis
échantillonnage de graine 2026 pour l’explication. Les mesures du débit
couvrent l’intervalle du premier au dernier token échantillonné. Le temps
au premier token commence après l’ouverture du modèle. Le RSS maximal
provient de `/usr/bin/time`. [Référence CPU et pistes d’architecture](reference-cpu-2026-11-27.md)

Le premier passage génère 64 tokens par question pour explorer les
largeurs 2, 3 et 4. Le masque `0xffc0` saute les FFN des couches 6 à 15.
Avec une seule proposition par bloc, il en fait accepter 32 sur 93 contre
55 avec le masque par défaut. Le témoin `--skip-ffn 0` utilise le réseau
complet pour proposer. Il accepte 47 propositions sur 47 pour le récit
et le code en greedy, pour 19,89 et 19,76 tok/s, respectivement.

La mesure principale génère 128 tokens, à raison de trois passages par
question et par configuration. L’ordre des configurations est inversé au
deuxième passage. Les largeurs testées sont 2, la plus rapide dans le
premier passage parmi les masques qui sautent des FFN, et 4, celle de la
sonde à 49 tok/s.

| Réponse | Référence, tok/s | Largeur 2, tok/s | Largeur 4, tok/s | Acceptées à 2 | Acceptées à 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Récit sur Mars | 24,16 (23,82–24,19) | 18,57 (18,39–18,83) | 12,32 (12,21–12,34) | 29/63 | 39/141 |
| Cache de pages Linux | 23,72 (23,63–23,73) | 19,50 (19,40–19,72) | 13,54 (13,46–13,58) | 38/63 | 48/127 |
| Cache LRU en Python | 24,42 (24,18–24,50) | 21,97 (21,93–22,04) | 16,92 (16,90–17,03) | 53/63 | 71/108 |

Le débit est donné en médiane et étendue. Les compteurs par passage sont
identiques entre les trois passages d’une configuration. Les 18
générations spéculatives reproduisent le texte et le nombre de tokens de
leur référence. La médiane du premier token est comprise entre 0,56 et
0,62 s pour les trois configurations. Par rapport à la référence, le RSS
maximal médian augmente de 2,7 à 3,3 Mio à la largeur 2 et de 7,4 à
8,0 Mio à la largeur 4. À la largeur 2, le débit baisse de 10 à 23 %
selon la réponse. Le prototype est conservé pour le benchmark.

Un test direct du moteur vérifie l’arrêt après trois tokens, deux tours
de reprise, la réinitialisation manuelle et le renouvellement automatique
d’un contexte de 256 tokens. Sur ces cas greedy, le texte et l’état de
fin concordent avec le moteur standard, avec le masque par défaut et le
brouillon complet. Un test échantillonné avec un document de 8 500 octets
comme entrée donne un texte différent à graine identique dès le 14ᵉ
token. Réserver les mêmes buffers en gardant le décodage à une position
reproduit les 128 000 logits des 24 positions à l’identique. La
vérification groupée produit des logits différents dès le deuxième
token, avec un écart absolu maximal de 0,79 à cette position. Rejouer
les tokens déjà connus par groupes de quatre, sans lancer la branche de
brouillon, reproduit le même écart. L’équivalence des sorties reste à
établir au-delà des cas mesurés.

## Coût du brouillon

Les 49 tok/s de la sonde précédente correspondent à la vérification par
lots de quatre de tokens connus d’avance. Le brouillon avec six FFN
sautées coûte environ 35 ms par proposition. En combinant ce coût avec
les quelque 50 ms et 82 ms des vérifications à deux et quatre positions,
le débit serait d’environ 23,5 et 21,4 tok/s même si chaque proposition
était acceptée. Ces estimations excluent la restauration après rejet.

Un brouillon entraîné à prédire tout un bloc en une passe attaque
directement ce coût. Pour LFM3, Lottolabs publie un exemple DFlash avec
157,3 millions de paramètres supplémentaires, soit 314,6 Mo en BF16.
Ses résultats portent sur Tenstorrent Blackhole P150. Une éventuelle
adaptation CPU devrait chiffrer le coût d’un bloc de bout en bout et la
mémoire de ses poids et buffers avec le GGUF de Mini Inference. [Brouillon DFlash pour LFM3](https://huggingface.co/Lottolabs/LFM3-1.7B-DFlash-Drafter)

## Reproduire l’essai

```sh
cmake -S . -B build-speculative -DMINI_GUI=OFF -DMINI_SPECULATIVE_BENCH=ON
cmake --build build-speculative --target mini-inference-bench --parallel

model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
prompt='Write a detailed science fiction story about an explorer visiting Mars. Develop the characters, explore the landscape, and include dialogue. Write at least 1000 words.'
/usr/bin/time -f 'RSS max %M KiB' build-speculative/mini-inference-bench \
  --model "$model" --threads 4 --context 4096 --max-tokens 128 --greedy \
  --prompt "$prompt" --spec-width 2
```

Retirer `--spec-width 2` pour la référence sans brouillon. Utiliser
`--spec-width 4` pour la vérification à quatre positions et ajouter
`--skip-ffn 0` pour le témoin avec brouillon complet. Le compteur de
propositions inclut la partie du bloc perdue après un rejet. Les durées
`draft` et `verify` comptent, respectivement, les tentatives de brouillon
et les passes de vérification de plusieurs positions.
