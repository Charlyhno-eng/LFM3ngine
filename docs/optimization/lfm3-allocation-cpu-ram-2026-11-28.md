# Allocation CPU et RAM de LFM3

Le moteur choisit ses threads à l’ouverture du modèle. Sur Linux, il
combine l’affinité du thread d’inférence et les quotas CPU de son cgroup
v2 et de ses parents sous `/sys/fs/cgroup`. Le plus petit plafond s’applique
à la limite habituelle de quatre threads. Un quota fractionnaire est arrondi
à l’entier inférieur, avec un minimum d’un thread. Le réglage explicite
`--threads` du benchmark reste prioritaire. [Contrôleur CPU de Linux](https://docs.kernel.org/admin-guide/cgroup-v2.html#cpu)

Le tokenizer BPE conserve le texte des fusions dans une seule zone
contiguë. Les clés de la table des rangs pointent vers cette zone, et la
recherche utilise des vues sur les chaînes existantes. Les rangs et le
format de sérialisation sont conservés. À la fermeture, le moteur
demande à glibc de rendre les pages libres du tas. Le GGUF reste mappé
pendant l’utilisation du modèle. [Pages libres du tas glibc](https://man7.org/linux/man-pages/man3/malloc_trim.3.html)

## Conditions

Le témoin est `a47a530`. Les deux builds utilisent llama.cpp b11960,
GCC 13.3, Release natif, glibc 2.39 et Linux 6.8.0-147. Le Core
i7-1195G7 est sur secteur, sous le gouverneur `powersave` avec la
préférence `balance_performance`. Le GGUF LFM3 1.7B Q4_K_M est en
cache de pages. Le contexte F16 contient 4 096 tokens et le sampler
habituel utilise la graine 2026. Les passages alternent l’ordre
témoin/variante. Le débit couvre les intervalles entre tokens après le
premier. Le temps au premier token est mesuré après le chargement du
modèle. Le temps CPU cumule le temps utilisateur et système.

## Débit et RAM sans quota CPU

Trois paires par consigne, 144 tokens par réponse. Les neuf paires
produisent exactement le même texte. Les tableaux donnent les médianes.

| Réponse | Témoin (tok/s) | Version mise à jour (tok/s) | Premier token avant → après |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 26,51 | 26,39 | 0,70 → 0,72 s |
| Cache de pages Linux | 27,11 | 27,17 | 0,66 → 0,67 s |
| File de tâches Python et SQLite | 27,26 | 27,21 | 0,68 → 0,66 s |
| Moyenne harmonique | 26,96 | 26,92 | |

Les valeurs de mémoire viennent de `/proc/self/smaps_rollup` dans
une sonde du benchmark. La PSS anonyme mesure la RAM du tas et des
autres régions anonymes, avec répartition des pages partagées.

| État | PSS anonyme avant → après | RSS avant → après |
| --- | ---: | ---: |
| Modèle ouvert, avant la première question | 58,7 → 52,2 Mio | 1 106,2 → 1 099,6 Mio |
| Après la génération | 77,3 → 70,8 Mio | 1 125,7 → 1 119,2 Mio |
| Après remise à zéro du chat | 71,2 → 64,7 Mio | 1 119,6 → 1 113,0 Mio |
| Après fermeture du modèle | 62,9 → 3,4 Mio | 70,7 → 11,1 Mio |

Le RSS maximal médian, mesuré par `/usr/bin/time`, passe de 1 125,0 à
1 118,4 Mio. Sur fichier chaud, le chargement médian passe de 210 à
196 ms. L’économie du tokenizer se maintient pendant la conversation.
La restitution du tas s’applique quand le modèle
est déchargé, notamment lors d’un changement de modèle dans GTK.

## Débit avec un quota CPU de 200 %

Un cgroup transitoire limite chaque processus benchmark à l’équivalent
de deux CPU. Les deux versions utilisent leur réglage automatique.
Le témoin crée quatre threads et la version mise à jour en crée deux.
Chaque consigne utilise deux paires de 112 tokens. Le tableau donne
les médianes.

| Réponse | Témoin (tok/s) | Version mise à jour (tok/s) | Temps CPU avant → après |
| --- | ---: | ---: | ---: |
| Récit sur Mars | 8,87 | 22,82 | 32,88 → 12,22 s |
| Cache de pages Linux | 9,22 | 23,18 | 30,49 → 11,90 s |
| File de tâches Python et SQLite | 9,42 | 23,09 | 29,66 → 11,93 s |
| Moyenne harmonique du débit | 9,16 | 23,03 | |

Le débit augmente de **151 %**. La médiane du temps CPU par processus
passe de 31,34 à 11,96 s (−62 %), et celle du temps au premier token
de 3,22 à 1,07 s. Le récit change lorsque le nombre de threads change.
Le témoin produit le même récit que la version mise à jour avec
deux threads explicites. L’explication et le code coïncident dans
toutes les paires.

## Sondages

### Réglages CPU

Le premier sondage a utilisé 112 tokens par consigne. Avec quatre
threads, restreindre la conversation aux CPU logiques `0-3` ou `4-7`
donne des résultats variables selon la consigne. Avec deux threads et
sans quota, le débit se situe entre 22,79 et 23,35 tok/s. Avec trois
threads, il va de 25,32 à 26,10 tok/s. Avec cinq threads, il va de
26,02 à 26,69 tok/s et le coût CPU augmente. Le moteur conserve quatre
threads en l’absence de restriction. Les essais de polling et de
répartition des projections n’ont pas établi de gain stable.

Sous un quota de 150 %, deux threads donnent 16,74–16,94 tok/s pour
10,93–10,94 s CPU sur 96 tokens, contre 15,37–15,52 tok/s et
8,34–8,43 s CPU avec un thread. L’arrondi inférieur privilégie la
consommation CPU et le risque de suspension par le noyau. À 250 %,
deux threads devancent trois sur les deux consignes de sondage,
22,63–22,95 contre 20,72–21,00 tok/s, avec environ 24 % de temps CPU
en moins. Ces mesures sont un passage par consigne et réglage.
Le sondage du témoin à 100 % avec quatre threads a atteint le délai
maximal de 30 s et est exclu des comparatifs.

### Autres variantes mémoire

- Supprimer le préchargement du GGUF fait passer le RSS après
  l’ouverture d’environ 1 106 à 65 Mio dans le sondage sur fichier chaud.
  Le RSS remonte au même niveau pendant une réponse. Selon la consigne,
  le temps au premier token passe de 0,70 à 0,96 s, de 0,67 à 0,76 s
  et de 0,66 à 0,67 s. Le préchargement reste actif.
- Réduire les lots de préparation de 64 à 32 économise environ
  4,3 Mio de RAM anonyme après 112 tokens. Le premier token arrive
  0,10 à 0,15 s plus tard et les trois textes diffèrent. Des lots de
  128 occupent environ 8,6 Mio de plus et affichent des débits
  variables. La taille reste de 64.
- Demander la restitution du tas juste après le chargement économise
  environ 0,24 Mio. La restitution est appliquée à la fermeture.

## Vérification

La sérialisation de toutes les fusions et la tokenisation d’un corpus
de 1 023 lignes de texte multilingue, de documentation et de code
coïncident octet pour octet. Les comparaisons de tokenisation incluent
la reconnaissance des tokens spéciaux activée et désactivée.

Une sonde compte les threads réellement créés avec une affinité
limitée à un CPU, des quotas de 60 % et 250 %, un quota hérité du
parent et un réglage explicite de quatre threads. La génération
avec arrêt, le tour suivant, la remise à zéro et la réouverture
du modèle passent. Les builds terminal et GTK passent et le lanceur
X11 reste identique octet pour octet.

## Reproduction

Conserver le binaire construit depuis `a47a530` avec les mêmes réglages.
L’essai normal et l’essai à 200 % utilisent le même réglage automatique
des threads dans le témoin et dans la version mise à jour.

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
bench=build-cli-verified/mini-inference-bench
/usr/bin/time -f 'RSS %M KiB CPU %U user %S system' \
  "$bench" --model "$model" --seed 2026 --context 4096 \
  --max-tokens 144 --prompt "$question"
systemd-run --user --scope --quiet -p CPUQuota=200% \
  /usr/bin/time -f 'RSS %M KiB CPU %U user %S system' \
  "$bench" --model "$model" --seed 2026 --context 4096 \
  --max-tokens 112 --prompt "$question"
```

Les trois consignes emploient du texte naturel.

> Écris une longue nouvelle de science-fiction sur Mars. Une ingénieure capte une voix qu’elle croyait disparue sous un dôme abandonné. Développe les scènes avec des dialogues et un dénouement. Commence directement la nouvelle.

> Explique en détail le cache de pages Linux en français, avec des scénarios concrets de lecture et d’écriture, les pages sales, la pression mémoire, la relation avec mmap et la méthode pour diagnostiquer un ralentissement.

> Write a detailed engineering chapter on building a reliable local task queue with Python asyncio and SQLite. Explain transactions, retry policy, stale task recovery, contention, indexes and tests. Include illustrative code for each stage.
