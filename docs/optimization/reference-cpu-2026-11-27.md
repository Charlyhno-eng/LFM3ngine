# Débit CPU de référence et pistes d’architecture

27 novembre 2026. Mini Inference atteint **23,12 à 24,13 tokens/s en médiane**
selon la question sur le Core i7-1195G7, avec LFM3 1.7B Q4_K_M. Ce relevé fixe
la référence pour les prochains essais. Les modifications de cette étude
portent sur la documentation et les sondes temporaires de benchmark.

## Génération en conversation unique

Cinq lancements par question, 256 tokens par lancement et une seule
génération à la fois. Le fichier modèle de 1 099 627 808 octets était déjà
en cache de pages. Le benchmark a utilisé quatre threads sans affinité
imposée, un contexte de 4 096 tokens et le backend CPU. Linux
6.8.0-147-generic, secteur branché, gouverneur `powersave` avec préférence
`balance_performance`. La température CPU relevée au début et à la fin
des lancements allait de 44 à 65 °C. L’activité de bureau n’était pas isolée.
Aucun accélérateur n’était exposé à cet environnement de mesure.

Build terminal Release natif avec GCC 13.3.0 et llama.cpp b11960, à
partir de `22c2899` et de la modification locale de préremplissage et de
réutilisation de l’état documentée dans [la mesure de latence](lfm3-ttft.md).
Le blob de `src/engine.c` mesuré était
`7456fc405491927191101c4d8e09da622d9d4845`.

| Réponse | Débit médian et étendue, tok/s | Premier token médian, s | RSS maximal médian, Mio |
| --- | ---: | ---: | ---: |
| Récit sur Mars, greedy | 23,84 (21,82–24,50) | 0,56 | 1 128,3 |
| Explication du cache de pages Linux, graine 2026 | 23,12 (22,45–23,81) | 0,60 | 1 128,2 |
| Implémentation d’un cache LRU en Python, greedy | 24,13 (23,47–24,29) | 0,61 | 1 128,3 |

Les débits individuels, dans l’ordre des passages, sont respectivement
23,60 / 24,50 / 23,84 / 21,82 / 24,26, puis 22,98 / 23,12 / 22,45 /
23,81 / 23,60, puis 23,47 / 24,13 / 24,29 / 24,23 / 24,00. Le texte et le
nombre de tokens sont identiques entre les cinq lancements de chaque
question. Le débit couvre l’intervalle entre les premier et dernier tokens
échantillonnés. Le temps au premier token commence après ouverture du
modèle, à la soumission de la question. Le RSS maximal de `/usr/bin/time`
inclut les pages résidentes du modèle mappé.

### Écart avec la mesure précédente

Trois paires alternées sur le récit, à 128 tokens, comparent la source
`src/engine.c` commitée à `22c2899` et celle du répertoire de travail.
Les deux binaires sont liés aux mêmes bibliothèques statiques du backend.

| Build | Débit médian et étendue, tok/s | Premier token médian, s |
| --- | ---: | ---: |
| `22c2899` | 23,79 (23,61–23,88) | 0,58 |
| État mesuré | 23,75 (23,61–24,45) | 0,56 |

Le texte varie entre les deux builds et reste identique entre les passages
d’un même build. Le débit diffère de −0,17 %, dans la dispersion des mesures.
Le changement de préremplissage n’explique donc pas la différence avec
[les 12–13 tok/s de l’étude précédente](etude-cpu-kinetic-2026-11-26.md).
Le test de lecture mémoire ci-dessous a aussi donné un débit supérieur à
celui de l’ancienne étude. Les charges et les protocoles de lecture diffèrent.
La cause de l’écart entre sessions reste indéterminée.

### Coût de la lecture des poids

L’inventaire GGUF donne 1 091 380 480 octets de tenseurs. Les projections
`gate`, `up` et `down` des 24 couches FFN en représentent
**685,7 Mo (62,8 %)**. Le tenseur Q6_K partagé avec l’embedding et utilisé
comme tête de sortie en représente **215,0 Mo (19,7 %)**. Un test de lecture
séquentielle du même fichier mappé a donné **33,1 Go/s en médiane**
(27,0–34,4 Go/s). Quatre workers AVX2 lisent chacun une plage contiguë,
avec réduction XOR des données lues. Le premier balayage est écarté et
15 balayages sont chronométrés.

Diviser ce débit par les 1,09 Go de tenseurs donne un ordre de grandeur
de **30 tok/s** si chaque token exige une lecture complète à ce débit.
À 23,84 tok/s, le volume théorique de poids parcouru équivaut à 26,0 Go/s.
Ce calcul éclaire l’intérêt de réutiliser les poids entre tokens. Il
suppose une lecture complète par token et omet l’attention, les
activations et la synchronisation. Le trafic DRAM réel et la part de
temps de chaque opération restent à mesurer. Les compteurs matériels
de `perf` étaient inaccessibles dans cette session.

## Coût d’une vérification par blocs

Une sonde temporaire réutilise le préremplissage et le backend de Mini.
Elle enregistre une réponse greedy de 65 tokens par question, puis
rejoue les 64 premiers tokens en blocs de 1, 2 ou 4, en calculant les
logits **à chaque position**. Chaque argmax est comparé au token suivant
de la trace, et celui du préremplissage au premier token. Chaque taille
de bloc est testée deux fois avec ordre inversé au second passage. Le
temps couvre le décodage synchronisé et la sélection greedy. La phase
de préremplissage est exclue.

| Trace | 1 token, tok/s | 2 tokens, tok/s | 4 tokens, tok/s |
| --- | ---: | ---: | ---: |
| Récit | 24,51 | 39,29 | 48,64 |
| Explication | 24,34 | 40,55 | 48,83 |
| Code | 24,50 | 39,89 | 48,90 |

Les valeurs sont les médianes des deux passages. Les 65 sélections de
chaque exécution coïncident avec la trace. Une passe coûte environ
**41 ms** pour une position, **50 ms** pour deux et **82 ms** pour quatre.
Les **49 tok/s** mesurent une vérification alimentée par les tokens déjà
connus. Un passage supplémentaire sur le récit donne 1 124,2 Mio de RSS
maximal aux largeurs un et deux, et 1 126,5 Mio à la largeur quatre.
Ce relevé exclut les buffers nécessaires au brouillon et aux rejets.

Une passe réelle doit aussi proposer les tokens et restaurer l’état de
l’attention et des convolutions après un rejet. Avant même d’ajouter
ces coûts, le seuil de rentabilité est d’environ 1,23 token émis par
passe de largeur deux et de deux tokens à largeur quatre. La comparaison
greedy sur traces teste la sélection des tokens sur ces entrées. Une
vérification en production doit aussi comparer les logits par position,
valider la distribution en mode échantillonné et couvrir les rejets
suivis de plusieurs tours.

Pour reproduire la sonde, utiliser une copie de `src/engine.c` liée au
même benchmark. Porter `n_outputs_max_per_seq` à 4 et `n_outputs_max`
à 8 pour les trois tailles, enregistrer les IDs échantillonnés et faire
rejouer la trace sur la séquence de génération après le préremplissage.
Marquer toutes les positions du bloc dans `llama_batch.logits` et appeler
`llama_synchronize` avant de lire les sorties. La mesure de référence
utilise les limites d’origine.

## Techniques à transférer

| Moteur ou travail | Application à Mini Inference |
| --- | --- |
| **Kinetic 0.1** découple les kernels, le runtime et la spéculation. Le rapport publie 1,09× à 8K et 2,05× à 32K sur CPU pour le même modèle, par rapport à son llama.cpp de référence. | C’est le comparateur direct à reprendre avec entrées, sorties et chronométrages alignés. À court contexte, [l’essai local](etude-cpu-kinetic-2026-11-26.md) montre des débits proches et environ 141 Mio de RSS supplémentaires pour Shortlist. Le principe transférable est la vérification de plusieurs positions avec un ordre de réduction stable. [Rapport Kinetic](https://veloresearch.com/reports/kinetic-technical-report.pdf) |
| **Strata 0.2.22** répartit les experts de ses modèles MoE entre RAM et VRAM, chevauche leurs calculs et utilise les couches de prédiction de plusieurs tokens des modèles qui en disposent. | Le LFM3 testé est dense et son GGUF n’expose pas de tête MTP. L’idée à reprendre est la spécialisation par famille de modèle et l’organisation du travail autour des données réutilisables. [Architecture Strata](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md) · [Version 0.2.22](https://github.com/Niko1221/Strata/releases/tag/v0.2.22) |
| **Basalt 0.5.7** spécialise l’exécution pour NVIDIA Blackwell et choisit, sur DeepSeek avec DSpark, la taille de bloc selon l’acceptation attendue et le coût mesuré des blocs. | Reprendre la règle de décision. Les meilleurs blocs sur une machine sont ceux qui valident le plus de tokens par milliseconde, en incluant le brouillon, les rejets et la restauration d’état. Le jeu de modèles publié ne comprend pas LFM3. [Politique DSpark](https://github.com/jesdga95/basalt/blob/main/docs/models/deepseek41.md#drafting) · [Version 0.5.7](https://github.com/jesdga95/basalt/releases/tag/v0.5.7) |
| **T-MAC** utilise des tables de sommes partielles pour accélérer les produits à poids de faible précision sur CPU. | Point de départ pour comparer un autre type de noyau aux produits Q4_K/Q6_K actuels. Mesurer le calcul et le coût de préparation des tables avec les tenseurs d’origine. Toute disposition alternative doit tenir dans le budget mémoire. [Article EuroSys](https://arxiv.org/abs/2407.00088) |
| **Draft & Verify** évalue un brouillon qui saute certaines couches du même modèle. Une étude ultérieure sur matériel grand public montre que l’avantage disparaît si le brouillon ou la vérification coûtent trop cher. | Mesurer l’acceptation sur texte inédit en réutilisant les poids mappés. Avec 13 convolutions courtes, cinq couches à fenêtre glissante et six à attention globale, LFM3 exige de valider séparément l’état récurrent et le cache d’attention. [Draft & Verify](https://aclanthology.org/2024.acl-long.607/) · [Lossless but Not Free](https://arxiv.org/abs/2607.17283) · [Architecture LFM3](https://huggingface.co/LiquidAI/LFM3-1.7B#model-details) |

## Suite des essais

1. **Prototype de vérification de deux à quatre tokens.** Réutiliser les poids
   des projections au sein du bloc, puis mesurer si un brouillon issu du même
   GGUF fournit assez de tokens acceptés sur ces trois charges. Tester une
   largeur adaptative et mesurer séparément le coût des rejets. La génération
   de référence à un token sert de repli lorsque le coût prédit dépasse le gain.
2. **Exécuteur CPU spécialisé LFM3 avec comparaison composant par composant.**
   Évaluer un plan d’exécution pour une conversation avec des buffers
   réutilisés et des noyaux spécialisés par forme de projection. Commencer
   par les FFN et la tête de sortie. Comparer à calcul et format équivalents
   derrière l’interface C actuelle. Pour les contextes longs, mesurer
   séparément le préremplissage et l’évolution du débit, avant de décider si
   l’attention devient prioritaire.
3. **Critères d’intégration.** Confirmer le gain dans des paires alternées
   avec récits, explications et code, à court et long contexte, en greedy et
   en échantillonnage. Relever aussi le RSS au repos et modèle chargé, le
   premier token, l’intervalle entre émissions et la latence d’arrêt.
   Vérifier la première question mise en file, les réponses successives, la
   réinitialisation et le changement de modèle. Répéter sur le matériel
   embarqué avant de choisir un backend par défaut.

Le binaire X11 du build GTK conserve ses dépendances directes sur XCB et
la libc. Les **2,77 Mio** au repos correspondent à la référence X11
existante. Le RSS de l’accueil sous KWin n’a pas été remesuré ici, car la
session n’avait pas accès à l’affichage.

## Reproduire la mesure de référence

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --model "$model" --threads 4 --context 4096 --runs 5 --tokens 256
```

Le récit utilise le prompt par défaut. L’explication utilise `--seed 2026`
et le prompt suivant.

> Explique en cinq paragraphes détaillés comment le cache de pages du noyau Linux accélère la lecture de fichiers, puis illustre le comportement sous pression mémoire.

Le script de benchmark utilise greedy par défaut pour le code.

> Implement a generic LRU cache in Python with O(1) get and put operations using a dictionary and a doubly linked list. Provide the complete code with type hints and explain the invariants.

Pour retrouver le RSS maximal et alterner les questions, appeler
`mini-inference-bench` directement sous `/usr/bin/time -f '%M %e'`.
Remplacer `--tokens 256` par `--max-tokens 256`, passer `--greedy` ou
`--seed 2026` et fournir le prompt explicitement. Faire tourner la
première question des cinq séries dans l’ordre récit, explication, code.
Pour la comparaison de révisions, passer le binaire `22c2899` par
`--reference` à `tools/bench_decode.py`, avec `--runs 3 --tokens 128
--allow-output-differences`.
