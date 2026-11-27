# Noyaux CPU et lecture sélective de la projection de sortie

27 novembre 2026. Cette étude mesure la génération d'une seule réponse à
la fois avec LFM3 1.7B Q4_K_M. Les binaires expérimentaux ont été construits
dans un répertoire temporaire à partir de l'état de travail de Mini
Inference sur `22c2899`. Le blob de `src/engine.c` est
`d3d39644cb40cb05b874ce0684cb0bd2ff73be97`.

## Mesure initiale

Core i7-1195G7, Linux 6.8.0-147-generic, GCC 13.3.0, build terminal Release
natif, llama.cpp b11960, décodage spéculatif désactivé. Machine sur secteur,
gouverneur `powersave` et préférence `balance_performance`. Le GGUF de
1 099 627 808 octets est mappé et chaud dans le cache de pages. Le benchmark
utilise quatre workers CPU et un contexte de 4 096 tokens. Linux place les
workers. Le bureau reste actif. Les compteurs matériels de `perf` sont
inaccessibles dans la session.

Chaque lancement génère une réponse avec le moteur de l'application.
Le débit est mesuré du premier au dernier token. Le temps au premier
token part de la soumission de la question, modèle ouvert. Le RSS
maximal provient de `/usr/bin/time` et inclut le GGUF mappé.
Le récit sur Mars et le code de cache LRU utilisent greedy. L'explication
en français du cache de pages Linux utilise la graine 2026 et le sampler
habituel. Les trois questions proviennent de la [référence CPU](reference-cpu-2026-11-27.md).

| Réponse | Passages à 192 tokens, tok/s | Médiane, tok/s | Premier token médian, s |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 25,36 / 24,74 / 26,58 | 25,36 | 0,54 |
| Cache de pages Linux | 24,37 / 25,16 / 19,89 | 24,37 | 0,57 |
| Cache LRU en Python | 24,62 / 26,37 / 25,99 | 25,99 | 0,59 |

Les sorties restent identiques entre passages d'une même question. Le RSS
maximal médian par question est d'environ 1 127 Mio. Les variations
du témoin justifient les comparaisons par séries alternées.

## Noyaux et réglages explorés

- **Q4_K VNNI.** Dépaqueter deux groupes de 32 poids dans un registre de
  512 bits. Former les sommes de quatre produits avec `VPDPBUSD`, appliquer
  les échelles de groupe et réunir les deux moitiés en entier. Conserver
  l'accumulation FMA et la réduction flottante du noyau de référence.
- **Q6_K VNNI.** Traiter deux groupes adjacents de 32 poids par instruction.
  Charger les champs de poids bas et hauts au format GGUF et appliquer les
  échelles signées de 16 poids. Soustraire le biais entier avant la même
  réduction flottante que le témoin.
- **Conversion F16 native.** Remplacer les accès à la table de conversion
  des échelles par `_cvtsh_ss` dans les noyaux Q4_K et Q6_K, avec ou sans
  les deux noyaux VNNI. Les dispositions des poids et des activations sont
  identiques au témoin.
- **Argmax sur les logits.** En mode greedy, parcourir directement le
  vecteur de logits et garder le premier indice en cas d'égalité. La
  boucle évite de matérialiser les 128 000 structures du sampler.
- **Taille du pool.** Rejouer le même benchmark avec trois, cinq puis
  six workers au lieu de quatre.

Les deux noyaux VNNI produisent chacun des résultats bit à bit identiques
au noyau de référence sur 10 000 lignes de test quantifiées, de 256 à
8 192 valeurs. Ces lignes servent au contrôle numérique. Tous les débits
de l'étude proviennent de réponses naturelles.

### Essais courts

Chaque case donne un passage de 96 tokens. Le témoin et les variantes
se succèdent avec ordre inversé entre le récit et l'explication.

| Comparaison | Mars, tok/s | Cache de pages, tok/s |
| --- | ---: | ---: |
| Témoin de la première série | 24,00 | 22,31 |
| Q4_K VNNI | 26,14 | 22,30 |
| Q6_K VNNI | 26,10 | 22,38 |
| Q4_K et Q6_K VNNI | 26,53 | 22,97 |
| Trois workers | 24,01 | 20,08 |
| Cinq workers | 25,57 | 23,39 |
| Six workers | 27,02 | 22,30 |
| Témoin de la seconde série | 26,14 | 26,70 |
| Q4_K VNNI | 23,89 | 27,51 |
| Q6_K VNNI | 26,34 | 26,64 |
| Q4_K et Q6_K VNNI | 23,78 | 27,97 |
| Conversion F16 native | 26,77 | 27,03 |
| Q4_K et Q6_K VNNI avec F16 native | 27,41 | 26,63 |

L'argmax direct a donné 22,16 et 22,57 tok/s sur deux passages de 128
tokens du récit, contre 22,38 et 20,31 pour leurs témoins. Sur le code,
il a donné 21,77 contre 21,96 tok/s. Les trois réponses sont identiques
au témoin. Le changement du débit est irrégulier.

### Comparaison répétée des conversions et des noyaux

Quatre séries par réponse, chacune à 144 tokens. Chaque série comprend
le témoin, la conversion F16 native seule et la conversion F16 native avec
les deux noyaux VNNI. Le sens de passage change entre les séries. La
température du package relevée en début et fin de lancement s'étend de
59 à 72 °C. Le tableau donne les médianes suivies des étendues. Les
pourcentages donnent la médiane des rapports variante/témoin dans
chaque série.

| Réponse | Témoin, tok/s | F16 native, tok/s et écart apparié | VNNI avec F16 native, tok/s et écart apparié |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 26,64 (22,54–27,26) | 24,56 (21,09–26,70), −0,17 % | 25,82 (22,87–26,28), −3,08 % |
| Cache de pages Linux | 22,24 (21,40–26,02) | 22,05 (21,57–27,32), +0,24 % | 22,46 (21,90–26,32), +0,98 % |
| Cache LRU en Python | 24,18 (21,54–26,74) | 22,81 (18,83–26,35), −6,14 % | 24,22 (21,18–26,60), +0,67 % |

Les 24 générations des variantes reproduisent le texte et le nombre de
tokens de leur témoin. En médiane, les variantes déplacent le temps au
premier token de 0 à 0,03 s et le RSS maximal de moins de 0,3 Mio.
Le débit du témoin varie jusqu'à 5,20 tok/s au sein d'une même question.
Les résultats ne justifient pas d'intégrer les noyaux, les conversions
ou les autres réglages du premier passage.

Un essai avec un document de 5 092 octets en entrée ajoute la
[note sur la mémoire](lfm3-cpu-memory.md) et une demande de plan
expérimental avant la question sur le cache Linux. Deux paires à 128
tokens comparent le témoin à la combinaison VNNI et F16 native. Les
débits passent de 19,61 à 20,86 tok/s dans la première paire et de
20,28 à 19,90 dans la seconde. Le premier token médian passe de 7,72 à
7,85 s et le RSS de 1 155,52 à 1 155,21 Mio. Le texte et le nombre de
tokens correspondent dans les deux paires.

## Élimination de lignes dans la projection de sortie

La projection finale parcourt 128 000 lignes de 2 048 poids Q6_K,
soit 215,0 Mo dans le GGUF. Une ligne comporte huit blocs de 256 poids.
La sonde enregistre les activations Q8_K qui entrent dans cette projection
pour les 24 premiers tokens de chacune des trois réponses. Elle rejoue
ensuite la projection avec deux bornes par ligne.

- **Suffixe différé.** Évaluer six ou sept blocs du Q6_K d'origine. Ajouter
  au score partiel la somme des produits des normes L2 des poids et
  des activations des blocs restants. Cette borne de Cauchy-Schwarz
  permet de rejeter une ligne dont le meilleur score possible est
  inférieur au seuil. On mesure d'abord le potentiel avec un seuil
  fourni par les logits complets. Une deuxième sonde applique la borne
  dans Mini Inference avec un seuil établi en cours de calcul.
- **Plans de bits.** Remplacer les deux bits de poids de faible valeur
  par la constante 2, en gardant les échelles Q6_K. Le produit approché
  est borné par les normes L2 de l'erreur et des activations, bloc par
  bloc. Une disposition séparant les deux plans permettrait de différer
  la lecture des bits de correction jusqu'à la sélection des candidats.
  La sonde calcule les bornes et compte les candidats en rejouant les
  activations. Elle applique une marge numérique de 0,001 et compare
  aux logits complets. Aucun dépassement de la borne n'a été observé sur
  les 72 vecteurs.

### Nombre de lignes restant à évaluer

Les valeurs sont les médianes des 24 positions, rapportées aux 128 000
lignes de la projection. Pour le suffixe, le seuil idéal est le meilleur
logit ou le 50ᵉ logit brut du calcul complet. Pour les plans de bits et
le top-50, la sonde évalue exactement les 128 premiers candidats du
classement grossier pour établir le seuil. Elle applique une borne
conservatrice qui suppose une pénalité de répétition de 1,1 pour
chacune de ces lignes, conformément au facteur du sampler.

| Variante et seuil | Mars | Explication | Code |
| --- | ---: | ---: | ---: |
| Suffixe de deux blocs, seuil greedy idéal | 28,92 % | 39,34 % | 1,79 % |
| Suffixe d'un bloc, seuil greedy idéal | 0,073 % | 0,042 % | 0,003 % |
| Suffixe d'un bloc, seuil top-50 brut idéal | 16,49 % | 38,68 % | 11,24 % |
| Plans de bits, top-50 issu de 128 candidats vérifiés | 5,22 % | 16,69 % | 5,05 % |

Pour comparer, fixer le seuil top-50 uniquement avec les bornes
inférieures de la projection grossière laisse de 55,6 % à 99,8 % des
lignes en médiane selon la trace. Calculer quelques logits exacts au
départ améliore nettement le seuil.

Séparer les plans de bits ramènerait les données du premier passage à
146 octets par bloc pour les poids grossiers et leurs échelles, plus
4 octets de norme. Avec les taux de présélection ci-dessus, relire 210
octets par bloc pour chaque candidat donne un volume théorique d'environ
164 à 190 Mo pour la projection, contre 215 Mo à l'origine. Le calcul
suppose un premier passage réellement compact, une mise en page
séparée, et omet le trafic dû aux alignements, aux lectures indirectes
et à la sélection. Le tri de la sonde est effectué hors moteur. Ce
volume théorique ne mesure ni le débit ni le RSS d'une telle disposition.

### Essai du suffixe dans le moteur

Le premier prototype greedy conserve le GGUF mappé. Chaque worker traite
un segment contigu du vocabulaire. Il établit un maximum local à partir des
64 premières lignes complètes de son segment, puis calcule les sept
premiers blocs des autres lignes. Une ligne dont la borne tombe sous
ce maximum reçoit un logit de moins l'infini. Les candidats restants
repassent dans le noyau d'origine pour conserver l'ordre des opérations
flottantes. Le tableau de normes du dernier bloc occupe 0,49 Mio pour
le modèle et est calculé au premier appel. Supprimer un bloc par ligne
éviterait au plus 26,9 Mo de poids par token, soit 2,46 % des octets de
tenseurs du modèle, avant les effets de cache.

| Réponse | Témoin, tok/s | Suffixe d'un bloc, tok/s | Écart apparié médian | Premier token médian |
| --- | ---: | ---: | ---: | ---: |
| Récit sur Mars | 22,31 (22,25–22,39) | 22,72 (22,44–23,52) | +2,11 % | 0,59 → 0,63 s |
| Cache LRU en Python | 22,42 (20,47–22,85) | 22,40 (19,70–22,53) | −1,97 % | 0,66 → 0,68 s |

Trois paires alternées par question, 144 tokens et même texte pour les six
comparaisons. Le RSS maximal médian augmente de 0,56 Mio sur le récit
et de 0,41 Mio sur le code.

Le second prototype examine la borne après six puis sept blocs dans
le noyau Q6_K. Il garde l'accumulateur du noyau d'origine pour calculer
la suite sans refaire les produits déjà effectués. Deux paires à 144
tokens par question donnent les résultats suivants.

| Réponse | Témoin, tok/s | Deux seuils, tok/s | Écart apparié médian |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 21,44 / 22,08 | 21,61 / 21,77 | −0,31 % |
| Cache LRU en Python | 21,97 / 22,14 | 21,11 / 21,36 | −3,72 % |

Les quatre réponses sont identiques à leurs témoins. Le premier token
médian passe de 0,625 à 0,66 s sur le récit et de 0,70 à 0,715 s sur
le code. Le RSS maximal médian augmente respectivement de 0,92 et
1,06 Mio. Les deux prototypes restent hors de l'application.

## Décision

Aucun des essais exécutés dans le moteur ne donne un gain reproductible
sur plusieurs types de réponse. La simulation par plans de bits établit
une baisse possible du volume de poids parcouru pour le sampler top-50.
Le débit réel dépendrait d'une disposition compacte mappée, du coût
de la sélection et de la correction exacte, et du RSS d'une projection
partagée avec les embeddings. Aucune optimisation de cette étude
n'est intégrée.

## Reproduire la mesure de référence

```sh
cmake -S . -B build-cli-perf -DMINI_GUI=OFF -DMINI_SPECULATIVE_BENCH=OFF
cmake --build build-cli-perf --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
python3 tools/bench_decode.py build-cli-perf/mini-inference-bench \
  --model "$model" --threads 4 --context 4096 --runs 3 --tokens 192
```

Pour les autres questions, passer `--prompt` puis `--seed 2026` pour
l'explication. Pour comparer une variante temporaire au témoin, conserver
ce binaire et utiliser `--reference` avec le même GGUF et la même question.
Pour les mesures mémoire, exécuter directement le benchmark sous
`/usr/bin/time -f '%M %e %U %S'`. Les sources expérimentales sont restées
hors du code de Mini Inference.
