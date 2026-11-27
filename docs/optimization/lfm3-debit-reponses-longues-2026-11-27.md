# Débit au fil d’une réponse longue

L’ancien indicateur GTK affichait la moyenne depuis le premier token. Une tranche plus lente fait baisser cette moyenne même lorsque la suivante accélère un peu. GTK affiche désormais le débit calculé sur les 32 derniers intervalles entre tokens pendant la génération et la moyenne de la réponse à la fin ou après un arrêt. Le terminal conserve la moyenne finale.

## Coût du contexte

Le GGUF testé comporte onze couches d’attention. Cinq limitent leur attention à une fenêtre de 256 positions. Les six autres lisent de plus en plus de clés et de valeurs à mesure que l’historique s’allonge. En mode F16, ggml répartissait le cache par tranches entre les threads. Le remplissage par blocs de 256 et les positions masquées pouvaient concentrer le calcul sur certains threads. Chaque tête de requête reconvertissait aussi en F32 les clés et valeurs qu’elle partage avec trois autres têtes.

Le noyau intégré répartit les quatre groupes de têtes K/V entre quatre threads. Chaque thread traite les tranches du cache de son groupe et partage chaque conversion entre les quatre têtes de requête correspondantes. Le découpage, l’arrondi de l’accumulateur F16 à chaque mise à jour et l’ordre de réduction sont conservés. Le noyau s’active pour une seule position de requête avec une vue du cache d’au moins 512 cellules, sur AVX‑512F et F16C sans AVX‑512 FP16, avec 16 têtes de requête, quatre têtes K/V et 128 valeurs par tête. Les lots de plusieurs positions, le cache Q8_0 et les autres configurations utilisent les noyaux existants. Le cache reste au format choisi à l’ouverture de la conversation. [FlashAttention-2, partage des têtes K/V](https://proceedings.iclr.cc/paper_files/paper/2024/file/98ed250b203d1ac6b24bbcf263e3d4a7-Paper-Conference.pdf)

## Protocole

LFM3 1.7B Q4_K_M, Core i7‑1195G7 branché sur secteur, GCC 13.3 Release natif, llama.cpp b11960, Linux 6.8.0-147, quatre threads et graine 2026. Le témoin est le commit `6c6f747` avec le même affichage par tranche dans le benchmark. Le GGUF est en cache de pages et les binaires sont exécutés successivement. `--report-every 128` mesure le débit réel par tranche après le premier token. Le modèle et l’échantillonnage sont identiques dans chaque paire.

```sh
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
prompt='Écris une longue nouvelle de science-fiction située dans un observatoire polaire abandonné. Une réparatrice de radio y découvre un signal qui semble anticiper ses décisions. Raconte toute la nouvelle, avec des scènes développées, des dialogues et un dénouement. Commence directement la nouvelle.'
build-cli-verified/mini-inference-bench --model "$model" --threads 4 \
  --context 4096 --seed 2026 --max-tokens 1025 --report-every 128 --prompt "$prompt"
```

La deuxième charge était un chapitre en anglais sur une file de tâches transactionnelle sous SQLite et `asyncio`, avec reprises, contention et exemples de code. La troisième charge demandait un rapport technique et un plan de reproduction à partir du guide d’architecture. [Guide d’architecture](../architecture.md)

## Mesures du noyau retenu

Une paire par charge, avec alternance de l’ordre des binaires et un budget de contexte F16 de 4 096 tokens. Les trois paires produisent exactement le même texte et le même nombre de tokens.

| Réponse | Tokens | Première tranche, témoin → intégré (tok/s) | Dernière tranche, témoin → intégré (tok/s) | Moyenne, témoin → intégré (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Nouvelle de science-fiction | 1 025 | 26,32 → 27,10 | 25,67 → 26,65 | 25,94 → 26,94 (+3,9 %) |
| Chapitre SQLite et asyncio | 1 025 | 27,09 → 27,14 | 26,28 → 26,28 | 26,40 → 26,86 (+1,7 %) |
| Rapport à partir du guide d’architecture | 513 | 26,03 → 26,66 | 25,54 → 26,41 | 25,80 → 26,59 (+3,1 %) |

Les écarts de délai au premier token vont de −0,01 à +0,01 s. Les écarts de RSS maximal restent sous 0,30 Mio. Les mesures sont prises avec le bureau actif. Le noyau F16 groupé est conservé. Une variante qui utilisait l’arrondi embarqué AVX‑512 pour éviter une fusion de la multiplication et de l’addition a été écartée après des résultats de débit moins réguliers sur les deux réponses de 1 025 tokens (−0,6 % et +2,4 %).

La dernière tranche du chapitre garde le même débit. Les couches d’attention complète continuent de parcourir l’historique à chaque token, et la fréquence CPU peut varier pendant une réponse.

## Vérification du noyau

Le test numérique compare bit à bit 208 000 valeurs intermédiaires de l’attention (maximum, somme du softmax et accumulateur V) contre le chemin ggml, avec 512 à 3 072 positions. Il inclut des masques avec un préfixe, un suffixe, des trous, des valeurs finies et des tranches entièrement masquées, ainsi qu’un calcul sans masque. Le code compile aussi avec les cibles Haswell, Skylake AVX‑512 et Sapphire Rapids. Les binaires terminal et GTK compilent et le lanceur X11 garde la même empreinte SHA‑256.

Sous GTK/X11, le débit récent a varié pendant une réponse de 340 tokens. L’arrêt a affiché la moyenne et une nouvelle question a produit ses propres mesures. Le terminal a réutilisé un détail du premier tour. À 8 192 tokens de budget, le contrôle Q8_0 a reproduit le texte du témoin sur 129 tokens.
