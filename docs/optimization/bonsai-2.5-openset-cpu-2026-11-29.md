# OpenSet LLM sur Ternary Bonsaï 2.5 27B

## Modèle et moteurs

Le test utilise le fichier local `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`
de 5 993 834 848 octets. Le chargeur de Mini Inference échoue sur
`output.weight` avec `invalid ggml type 143`. Ce type correspond au
format PTQ1_0 de PrismML. [Fiche du modèle et formats GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)

Les moteurs qui acceptent le fichier sont OpenSet `d47281c` avec
ses dix correctifs, PrismML `e3de715` sans ces correctifs et le
binaire CPU officiel de PrismML `prism-b12232-f702476`. Les deux
premiers sont compilés en Release natif, GCC 13.3, avec les mêmes
options CMake. Le binaire officiel est compilé avec GCC 11.4 et
sélectionne son module CPU au lancement. Le témoin à révision
identique permet de mesurer l’effet de l’ensemble des correctifs.
[OpenSet](https://github.com/opensetlabs/openset-llm/tree/d47281c2c63a0c95e807def18d93d6279da15aca) ·
[Révision PrismML épinglée](https://github.com/PrismML-Eng/llama.cpp/tree/e3de715222b2667c54a267441159a5729f11155e) ·
[Version PrismML récente](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12232-f702476)

## Protocole

Intel Core i7-1195G7 sur secteur, 4 cœurs et 8 threads matériels,
AVX-512 VNNI et VBMI, 15 Gio de RAM utilisables sous Linux. Chaque
serveur local tourne seul, sans GPU, à quatre threads pour la lecture
de la question et la génération. Il utilise un contexte de
4 096 tokens avec cache K/V F16, Flash Attention et un seul slot.
Le test décode avec température 0 en mode chat sans raisonnement.
Le cache de préfixe entre les requêtes est désactivé. Une courte
requête de chauffe par lancement est exclue des mesures.

Les demandes portent sur le cache de pages Linux, l’ouverture d’un
récit martien et une fonction Python qui récupère atomiquement une
tâche SQLite. Le serveur reçoit respectivement 53, 64 et 60 tokens.
Les réponses sont plafonnées à 64 tokens. Le débit de génération
vient du champ `timings.predicted_per_second` de l’API locale. Le
débit de préremplissage vient de `timings.prompt_per_second`. Le
temps total est la durée HTTP après démarrage du serveur. Le maximum
RSS provient de `VmHWM` et inclut les pages mappées résidentes.

Configuration commune, pour chaque binaire et le GGUF sans tête de
prédiction multitoken (MTP).

```sh
llama-server -m "$model" -ngl 0 -t 4 -tb 4 -c 4096 -b 2048 -ub 256 -np 1 \
  -ctk f16 -ctv f16 -fa on --cache-ram 0 --ctx-checkpoints 1 \
  --reasoning off --spec-type none --no-webui --no-warmup \
  --host 127.0.0.1 --port 18761
```

Les requêtes `POST /v1/chat/completions` utilisent `temperature: 0`,
`seed: 2026`, `max_tokens: 64`, `cache_prompt: false` et
`chat_template_kwargs.enable_thinking: false`. Pour OpenSet,
`LLAMA_RESUME=0` désactive la reprise des états depuis le disque.

<details>
<summary>Demandes exactes</summary>

- Explique à un développeur débutant comment fonctionne le cache de pages sous Linux. Donne un exemple concret qui distingue mémoire disponible et mémoire libre, puis dis comment interpréter la sortie de free -h.
- Écris le début d'un récit de science-fiction en français. Dans une station martienne, une technicienne découvre que les prévisions météo ont été écrites à la main. Construis la scène avec des détails concrets et un bref dialogue.
- Write a Python function using sqlite3 that claims the oldest queued job from a jobs table with id, status, and created_at columns. Show how to make claiming atomic across workers, and explain what your function returns when no jobs are queued.

</details>

## Décodage standard sur le GGUF local

Une passe par moteur sur chacune des trois demandes. Les neuf
réponses atteignent 64 tokens et aucune des requêtes chronométrées
ne réutilise de préfixe. Toutes les colonnes donnent des médianes.

| Moteur | Décodage | Préremplissage | Durée HTTP | RSS max | Prêt après |
| --- | ---: | ---: | ---: | ---: | ---: |
| PrismML `e3de715` | 1,04 tok/s | 1,26 tok/s | 107,90 s | 6,29 Gio | 3,55 s |
| PrismML `f702476` | 2,30 tok/s | 2,93 tok/s | 47,91 s | 6,29 Gio | 1,86 s |
| OpenSet `d47281c` | 4,31 tok/s | 18,69 tok/s | 17,88 s | 6,61 Gio | 16,31 s |

L’écart de débit médian apparié atteint **+313,8 %** face au même
fork sans correctifs (+302,7 à +314,4 %) et **+87,7 %** face à la
version PrismML récente (+83,3 à +88,1 %). Face à la version récente,
le préremplissage gagne +542,1 % en apparié et la durée HTTP baisse
de 62,5 %. Le pic RSS augmente de 336 Mio. OpenSet reconditionne
les poids au démarrage et retient 6,17 Gio de mémoire anonyme après
une réponse, contre 0,70 Gio pour PrismML récent, qui conserve
surtout des pages du fichier mappé.

Le texte décodé est identique octet pour octet pour une demande sur
trois face au fork de départ et pour deux sur trois face au binaire
récent. Le protocole mesure le débit, sans évaluation de la qualité.

| Demande | PrismML `e3de715` (tok/s) | PrismML `f702476` (tok/s) | OpenSet (tok/s) | Écart face à `f702476` |
| --- | ---: | ---: | ---: | ---: |
| Cache de pages Linux | 1,04 | 2,29 | 4,19 | +83,3 % |
| Récit martien | 1,04 | 2,30 | 4,31 | +87,7 % |
| File de tâches SQLite | 1,04 | 2,30 | 4,32 | +88,1 % |

## Prédiction multitoken sur le même modèle de base

Le GGUF local ne contient pas de tête MTP. Le GGUF officiel
`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` a été reconstruit sous
`/tmp` avec les 851 tenseurs du fichier local et les 15 tenseurs de
la tête officielle. Les poids de base sont identiques octet pour
octet. Le SHA-256 de l’ensemble correspond au fichier publié
(`e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`).
[Variante MTP publiée par PrismML](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf)

Les deux configurations utilisent ce même fichier. La première
garde le décodage standard. La seconde applique les paramètres
`serve` d’OpenSet, avec `--spec-type draft-mtp`, trois tokens
proposés à chaque étape et son vocabulaire de proposition de 65 536
tokens. Le moteur vérifie les propositions avant de les accepter.
[Paramètres de lancement OpenSet](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/serve)

Deux passes en ordre inversé donnent six paires de 64 tokens.
Les débits par demande sont des médianes, comme les écarts relatifs
entre demandes appariées.

| Demande | MTP désactivée | MTP activée | Gain apparié | Propositions acceptées |
| --- | ---: | ---: | ---: | ---: |
| Cache de pages Linux | 4,23 tok/s | 6,05 tok/s | +43,4 % | 35,9 % |
| Récit martien | 4,25 tok/s | 4,99 tok/s | +17,5 % | 23,9 % |
| File de tâches SQLite | 4,29 tok/s | 9,47 tok/s | +120,7 % | 76,8 % |
| Ensemble | 4,29 tok/s | 6,05 tok/s | +43,4 % | — |

Les six paires gagnent entre +13,3 et +125,6 %. La durée HTTP médiane
passe de 18,10 à 13,43 s et le pic RSS de 6,61 à 7,37 Gio.
Quatre des six paires rendent le même texte octet pour octet. Les
deux différences concernent le récit. Aucun des processus testés
n’a de pages en swap au relevé effectué après chaque réponse.

## Portée pour Mini Inference

OpenSet exploite ici des noyaux CPU qui réorganisent et décodent
les poids ternaires PTQ1_0, avec un gain supplémentaire quand le
modèle fournit une tête MTP. LFM3 utilise des poids Q4_K et Q6_K et
son GGUF est dépourvu de tête MTP. Les modifications de code de cet
essai restent dans les builds de benchmark isolés sous `/tmp`.
[Noyau PTQ1_0 d’OpenSet](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/kernels/ptq1-fast.inc) ·
[Mesures précédentes sur LFM3](lfm3-openset-comparison-2026-11-29.md)
