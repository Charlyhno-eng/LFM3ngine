# Étude CPU et mémoire : LFM3 1.7B et Kinetic

Date : 26 novembre 2026. Cette étude ne modifie pas le moteur. Son objectif est
le débit d'une conversation unique sur CPU et une faible consommation mémoire,
pas le débit agrégé de plusieurs utilisateurs. Les suggestions ci-dessous sont
des hypothèses d'architecture, pas des fonctionnalités implémentées ni des
gains promis.

## Référence initiale

Avant les comparaisons, trois lancements successifs du binaire existant ont
généré 256 tokens de récit naturel : **11,58, 12,31 et 12,84 tokens/s**, soit
**12,31 tokens/s en médiane**. Le premier token est arrivé en médiane après
0,86 s. L'étendue de 1,26 token/s montre qu'il faut interpréter prudemment les
petites différences. Cette mesure utilise la sélection automatique de quatre
threads, le mode greedy et un contexte de 4 096 tokens.

## Conditions et limites

- Core i7-1195G7, 4 cœurs physiques / 8 threads logiques, Linux x86-64,
  secteur branché, gouverneur `powersave`, 15 GiB de RAM et swap actif.
  La machine n'était pas isolée de toute activité de bureau.
- Même fichier `LFM3-1.7B-Q4_K_M.gguf` local, 1 099 627 808 octets ; modèle
  déjà présent dans le cache de pages. Aucun autre modèle et aucun GPU utilisés.
- Mini Inference : révision `c9bf44be8847097a87f7298d62b1bf5769da4456`,
  binaire `build-cli-verified/mini-inference-bench`, compilation Release native,
  llama.cpp b11960. Kinetic : archive CPU officielle v0.1.0, SHA-256 vérifié
  avec le fichier `SHA256SUMS` de la release, source taguée `c1a11c2fec64c5a4db89037265335938d4754acf`.
- Quatre threads, contexte de 4 096 tokens, requêtes naturelles, un processus
  à la fois. Chaque scénario court a été répété deux fois ; l'ordre des quatre
  configurations a été inversé lors du second passage. Les réponses courtes
  atteignent toutes 128 tokens. Le RSS indiqué est le maximum par processus
  de `/usr/bin/time` : il inclut les pages mappées résidentes, n'est pas une
  mesure de mémoire privée et dépend de la longueur effectivement utilisée.
- Le débit Mini est mesuré entre le premier et le dernier token échantillonnés.
  Kinetic affiche son propre débit de génération, arrondi au dixième ; les
  fenêtres de chronométrage ne sont pas garanties identiques. Même message
  système, même question et mode greedy ont été demandés, mais les réponses
  diffèrent entre moteurs : les détails de template, de calcul et de
  chronométrage ne sont pas harmonisés. Les comparaisons inter-moteurs sont
  donc indicatives, pas des benchmarks à sortie ou travail strictement identiques.
- Les trois questions courtes sont celles de `tools/bench_decode.py` et de
  [l'étude précédente](lfm3-q4-k-m-decode.md) : récit de Mars, explication en
  français du cache de pages Linux, implémentation Python d'un cache LRU.
  Pas de charge conçue pour forcer la répétition.

## Débit sur réponses naturelles

Médiane des deux passages, puis les deux valeurs individuelles entre parenthèses.
« Kinetic normal » garde Shortlist mais coupe RAD-1 et le cache persistant ;
« sans Shortlist » coupe également Shortlist ; « RAD-1 » active la spéculation,
toujours sans cache persistant. Le mode par défaut de Kinetic construit Shortlist
à la demande ; le mode sans Shortlist évite cette copie. Dans chaque ligne,
les six sorties Kinetic sont identiques octet pour octet. Les sorties Mini sont
identiques entre leurs deux passages, mais diffèrent de celles de Kinetic.

| Question | Mini, tok/s | Kinetic normal, tok/s | Kinetic sans Shortlist, tok/s | Kinetic avec RAD-1, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Récit | 13,00 (12,97 ; 13,03) | 12,65 (12,6 ; 12,7) | 12,45 (12,5 ; 12,4) | 12,60 (12,6 ; 12,6) |
| Explication | 13,04 (13,17 ; 12,91) | 12,75 (12,7 ; 12,8) | 12,80 (12,8 ; 12,8) | 13,10 (13,5 ; 12,7) |
| Code | 12,76 (13,16 ; 12,35) | 12,90 (12,9 ; 12,9) | 12,95 (12,7 ; 13,2) | 13,05 (12,8 ; 13,3) |

Par rapport à Mini, Kinetic normal varie de **−2,7 %, −2,2 % et +1,1 %**
respectivement. Les intervalles se recoupent, les réponses et chronomètres
diffèrent et deux répétitions ne suffisent pas pour établir un classement.
Les valeurs ne prouvent pas de gain transférable au projet.

L'effet mesuré de Shortlist à l'intérieur de Kinetic, par rapport à la même
configuration sans Shortlist, est de **+1,6 %, −0,4 % et −0,4 %** selon la
question. Le RSS maximal médian augmente respectivement de **140,6, 141,9 et
140,5 Mio** : la copie Q4_K supplémentaire coûte cher pour une cible IoT.
Le temps total médian du processus pour ces trois questions passe de 11,91 à
12,35 s, de 11,64 à 12,51 s et de 11,44 à 12,26 s. Il inclut le chargement et
la construction de la copie ; ce n'est pas un temps au premier token isolé.
Le cache persistant est désactivé et chaque essai démarre un nouveau processus.

Avec RAD-1, les changements de débit par rapport à Kinetic normal sont **−0,4 %,
+2,7 % et +1,2 %** ; la variation entre passages est du même ordre. Aucune
conclusion robuste sur un gain de spéculation en prose nouvelle. Ces essais ne
mesurent ni taux d'acceptation ni nombre de tokens proposés ; le drapeau activé
ne démontre pas qu'une proposition ait été acceptée.

### Échantillonnage

Sur l'explication française, deux passages alternés supplémentaires utilisent
la graine 2026, une température de 0,1, top-k 50 et une pénalité de répétition
de 1,1. Kinetic reçoit aussi top-p 1 et min-p 0 ; les implémentations des
échantillonneurs et des templates peuvent différer. Les réponses de Mini et
de Kinetic diffèrent, mais les deux modes Kinetic produisent la même sortie à
chaque passage.

| Configuration | Débit médian et passages, tok/s | RSS maximal médian |
| --- | ---: | ---: |
| Mini | 12,75 (12,85 ; 12,65) | 1 125,6 Mio |
| Kinetic, RAD-1 coupé | 12,80 (12,8 ; 12,8) | 1 279,3 Mio |
| Kinetic, RAD-1 activé | 13,30 (13,2 ; 13,4) | 1 279,4 Mio |

RAD-1 présente ici un gain apparent de **3,9 %** par rapport au même moteur
sans RAD-1. L'essai est trop court pour en établir la cause ou le généraliser ;
il justifie de mesurer l'acceptation et de répéter sur plusieurs requêtes.

## Document long, puis réponse

La question demande d'analyser les guides d'architecture et de mémoire du
projet ; leur contenu réel est joint une fois, sans texte répété artificiellement.
Deux passages alternés, 64 tokens générés, greedy, même contexte et mêmes
quatre threads. Kinetic sans RAD-1 ni Shortlist indique 2 203 tokens d'entrée.

| Mesure | Mini | Kinetic sans Shortlist |
| --- | ---: | ---: |
| Débit de génération médian | 12,04 (11,91 ; 12,17) tok/s | 11,30 (11,4 ; 11,2) tok/s |
| Durée totale médiane du processus | 21,05 (20,85 ; 21,25) s | 27,70 (27,49 ; 27,90) s |
| RSS maximal médian | 1 169,3 Mio | 1 233,2 Mio |

Mini indique un premier token après 15,08 et 15,60 s, à partir de la soumission
après ouverture du modèle. Kinetic rapporte un préremplissage de 103,4 et
101,9 tokens/s ; ces deux mesures ne correspondent pas à la même fenêtre.
La durée totale Kinetic est ici supérieure de 31,6 %, mais ce n'est pas une
mesure isolée de Burst : les moteurs, leurs templates et leur chargement
complet diffèrent. Une évaluation d'un noyau préfill devrait compter les mêmes
tokens, comparer les mêmes résultats numériques et séparer chargement,
préremplissage et génération.

## Architecture proposée à évaluer

1. **Conserver le chargement tardif et l'interface C**, en gardant le lanceur
   X11 indépendant du moteur. Définir sous `mini-engine` une frontière interne
   entre format GGUF/tokenisation, exécution LFM3, état de conversation et
   politique d'échantillonnage. Comparer des backends derrière cette frontière
   avant de décider d'une réécriture. Garder `mmap` pour les poids et la
   pagination à la demande pour l'état, afin de préserver le faible RSS au repos.
2. **Spécialiser la passe de décodage CPU LFM3**, par forme et type Q4_K/Q6_K,
   avec pool de threads persistant, répartition par plages contiguës, sélection
   ISA à l'exécution et sans copie systématique des poids. Examiner les
   multiplications matrice-vecteur, les barrières et la bande passante avant
   d'écrire des kernels. Ces mécanismes existent en partie dans le backend actuel.
   Mesurer cycles, trafic mémoire, température et débit sur plusieurs CPU, dont
   la cible ARM réelle ; le précédent essai local de lecture séquentielle à
   quatre threads atteignait 17,71 Go/s, mesure indicative et non preuve que
   toute la génération est limitée par la mémoire.
3. **Séparer clairement préremplissage et décodage** : pour les longues entrées,
   évaluer des tuiles de plusieurs tokens, comme Burst, en réutilisant le
   décompactage des poids. Cela vise surtout la latence avant réponse ; les
   kernels de préremplissage existent déjà dans llama.cpp. Notre test ne démontre
   pas qu'un portage de Burst l'améliorerait. Mesurer des prompts de longueurs
   variées et le coût de premier token, y compris le surcoût sur les courts.
4. **Explorer une tête de sortie bornée en mémoire**, inspirée de Shortlist :
   une représentation compacte estime les logits et des bornes sûres déterminent
   les lignes exactes nécessaires à greedy ou top-k. Il faut un repli complet
   pour les échantillonneurs qui exigent d'autres logits, et des tests de
   correction numérique et de cas limites. La variante Kinetic testée ajoute
   environ 141 Mio de RSS sans gain stable ici : priorité basse en l'état ; ne
   l'envisager qu'avec budget mémoire explicite et gains mesurés.
5. **Spéculation adaptative seulement après mesure des propositions utiles** :
   instrumentation hors interface pour le taux d'acceptation, le coût de
   proposition/vérification et les snapshots de l'état de convolution LFM3 ;
   comparer prompts de prose et de code ordinaires. Un petit modèle de brouillon
   demanderait mémoire et bande passante supplémentaires et n'a pas été testé.
   Prévoir arrêt automatique quand la spéculation ralentit ; prouver correction
   pour greedy et pour la distribution d'échantillonnage. Les présents essais
   n'établissent aucun gain robuste.
6. **État de conversation compact et checkpoints bornés** : Mini réutilise déjà
   le préfixe et l'état entre tours ; éviter de présenter ce mécanisme comme
   absent. Pour une future restauration ou pour les retours arrière spéculatifs,
   séparer cache d'attention et état récurrent, borner les instantanés et tester
   reset, arrêt, annulation et reprise. Cela vise la latence de reprise, pas un
   gain prouvé en tokens/s. Les caches persistants et le prétraitement pendant
   la frappe ajouteraient de la complexité et de l'activité ; ils n'ont pas été
   mesurés ici.

Le batching multi-utilisateurs de Kinetic, les graphes GPU et l'accélération
sur édition de fichiers répétitive ne répondent pas à l'objectif prioritaire
pour cette étude. Le résultat vendeur de 4,6× pour LFM3 concerne une édition
sur un autre CPU et ne s'applique pas à nos réponses naturelles ; le rapport
Kinetic présente séparément 1,16× en génération brute sur ce système, avec
charge de fond, et demande lui-même des vérifications en machine inactive.

## Protocole de décision pour la suite

Priorité à un profilage reproductible, puis à un prototype isolé des noyaux
matrice-vecteur et de préremplissage. Avant adoption : au moins cinq paires
alternées sur récit, explication et code, réponses longues, prompts courts et
longs, mode greedy et échantillonné, mesure du RSS maximal et du premier token,
et validation des sorties, annulations et conversations successives. Pour les
petits écarts, contrôler charge, température et fréquences ; tester également
sur le matériel IoT ciblé. Garder une optimisation seulement si le gain dépasse
la dispersion et si son coût mémoire convient au budget de l'appareil. Aucune
des pistes proposées ici n'a été intégrée au moteur.

## Sources et reproduction

- [Kinetic v0.1.0, source et releases](https://github.com/Veloresearch/kinetic/tree/v0.1.0).
- [Rapport technique Kinetic](https://veloresearch.com/reports/kinetic-technical-report.pdf),
  sections Shortlist, RAD-1, Warm Start, Burst et benchmarks.
- [Études locales antérieures](lfm3-q4-k-m-decode.md) et
  [mémoire CPU](lfm3-cpu-memory.md) : elles documentent notamment les essais
  déjà menés sur les threads, la fusion de projections, les vecteurs SIMD,
  l'attention Q8, les pages et le placement CPU ; ne pas additionner leurs gains.

Référence initiale, avec le chemin du modèle passé explicitement :

```sh
python3 tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --model /home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf \
  --runs 3 --tokens 256 --context 4096
```

Pour répéter les comparaisons, lancer en alternance le benchmark Mini avec
`--threads 4 --context 4096 --max-tokens 128 --greedy` et Kinetic v0.1.0 avec
`run --device cpu --threads 4 --ctx-size 4096 --n-predict 128 --temp 0
--reasoning off --no-prompt-cache`. Fournir à chacun le même `--model`, la
même question `--prompt`, et à Kinetic le message système défini dans
`src/engine.c` via `--system`. Comparer les variantes Kinetic `--off rad1`,
`--off rad1,shortlist`, puis sans `--off`. Préfixer par
`/usr/bin/time -f 'RSS_KIB %M WALL %e'` et enregistrer texte, métriques,
ordre et état de la machine. Pour le document long, joindre à la question le
contenu de `docs/architecture.md` et de `docs/optimization/lfm3-cpu-memory.md`
et fixer la réponse à 64 tokens.

Pour l'essai échantillonné, remplacer `--greedy` côté Mini par `--seed 2026` ;
côté Kinetic, remplacer `--temp 0` par `--temp 0.1 --top-k 50 --top-p 1
--min-p 0 --repeat-penalty 1.1 --seed 2026` et comparer avec et sans `--off rad1`.
