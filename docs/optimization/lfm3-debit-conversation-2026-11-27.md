# Débit de décodage sur plusieurs tours

Le benchmark accepte plusieurs options `--prompt` dans un même processus. Chaque question est envoyée au même moteur, et les statistiques sont remises à zéro par réponse. Une ligne signale une éventuelle réinitialisation du contexte. Les mesures par tranche excluent le temps d’obtention du premier token. Le cache F16 et les réponses des tours précédents restent en place tant que la conversation tient dans le budget de contexte.

LFM3 comporte six couches d’attention globale qui relisent l’historique à chaque nouveau token. Ses cinq couches à fenêtre glissante ont un coût borné par leur fenêtre de 256 positions. Le premier tour et le quatrième n’ont donc pas le même coût de décodage, même avec la réutilisation des réponses précédentes.

## Conditions de mesure

LFM3 1.7B Q4_K_M, Intel Core i7‑1195G7, quatre threads sans affinité imposée, GCC 13.3 en Release natif, llama.cpp b11960 et Linux 6.8.0-147. Machine sur secteur, pilote Intel P-state en mode `powersave` avec préférence `balance_performance`. Le GGUF est en cache de pages. Le témoin est le commit `033caca` compilé avec le même benchmark multi-tour. Les exécutions sont séquentielles.

Chaque conversation contient quatre questions liées et produit 705 tokens par réponse avec la graine 2026. Aucun tour n’a réinitialisé le contexte. Le tableau compare le débit moyen de chaque tour. Les médianes des tranches complètes du quatrième tour permettent de vérifier l’effet des ralentissements ponctuels.

| Conversation | Tour 1 | Tour 2 | Tour 3 | Tour 4 | Médiane des tranches du tour 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Réseau de chaleur, témoin | 26,05 | 25,41 | 25,98 | 25,13 | 25,45 |
| Réseau de chaleur, version retenue | 27,07 | 26,41 | 26,09 | 25,66 | 25,70 |
| Python et SQLite, témoin | 27,01 | 26,53 | 26,06 | 25,54 | 25,54 |
| Python et SQLite, version retenue | 26,83 | 26,54 | 26,09 | 25,68 | 25,74 |

Débits en tok/s. L’ensemble des réponses est identique octet pour octet entre les deux versions. Le quatrième tour gagne 0,14 à 0,53 tok/s en moyenne et 0,20 à 0,25 tok/s sur la médiane des tranches de 128 intervalles. L’écart entre les premier et quatrième tours baisse sur Python/SQLite et augmente sur le réseau de chaleur. Des compilations ont chevauché le premier passage témoin du réseau de chaleur. Le bureau restait actif.

## Changement retenu

Le noyau CPU F16 groupé traite les scores, la normalisation et l’accumulation en tuiles de 16 positions. Il conserve des paires de vecteurs d’accumulation dans les registres entre les positions et traite les changements de maximum à part. Les quatre workers parcourent les mêmes tranches dans le même ordre pour rapprocher leurs lectures en mémoire. Les tranches, leur réduction, le format du cache et les arrondis F16 restent les mêmes. La comparaison numérique couvre 449 280 valeurs intermédiaires jusqu’à 4 096 positions, avec des masques troués ou finis et deux dispositions du cache K/V.

## Document long et autres variantes

La consigne demande de produire un plan de vérification à partir des premiers paragraphes de la [référence CPU](reference-cpu-2026-11-27.md), coupés à la dernière séparation de paragraphes avant 10 400 caractères. Un passage par variante, 385 tokens en sortie et un budget de 4 096 tokens. Le contrôle Q8_0 utilise le budget de 8 192 tokens qui l’active déjà dans le projet.

| Variante | Débit (tok/s) | Premier token (s) | RSS maximal (Mio) | Texte identique au témoin |
| --- | ---: | ---: | ---: | --- |
| Témoin F16 | 25,22 | 14,26 | 1 190,5 | Référence |
| F16 par tuiles avec parcours aligné | 25,39 | 14,58 | 1 190,7 | Oui |
| F16 avec parcours aligné seul | 25,76 | 14,54 | 1 190,7 | Oui |
| Accumulateurs V en F32 avec parcours aligné | 25,65 | 14,59 | 1 191,0 | Non |
| Cache Q8_0 existant | 25,75 | 14,46 | 1 158,2 | Non |

Le premier prototype séparait le calcul des scores, le softmax et l’accumulation de V par groupes de 16 positions, avec le parcours circulaire des tranches du témoin. Au quatrième tour, il passe de 25,13 à 25,33 tok/s sur le réseau de chaleur et de 25,54 à 25,30 tok/s sur Python/SQLite. Le même découpage, avec un parcours aligné et le traitement des changements de maximum hors de la boucle d’accumulation, atteint respectivement 25,66 et 25,68 tok/s. Les deux prototypes reproduisent le texte du témoin. L’accumulation F32 et le format Q8_0 modifient le texte et ne sont pas sélectionnés pour le contexte par défaut.

Le parcours aligné sans tuiles a été plus rapide sur le document isolé. La comparaison multi-tour de cette variante a été interrompue avant le quatrième tour. La version retenue est celle mesurée sur les deux conversations complètes et sur le document.

## Reproduction

Le scénario « réseau de chaleur » enchaîne une étude de faisabilité, un plan de chantier, une procédure d’exploitation et une note au conseil municipal. Le scénario « Python/SQLite » enchaîne l’implémentation d’un importateur, son traitement transactionnel, un mode de simulation et un guide de maintenance.

```sh
./build-cli-verified/mini-inference-bench \
  --model /home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf \
  --threads 4 --context 4096 --max-tokens 705 --seed 2026 --report-every 128 \
  --prompt 'Design a small command-line application in Python to import CSV invoices into SQLite. Explain the data model and give a working implementation with validation, deduplication, and basic tests.' \
  --prompt 'For that importer, implement transactional staging and reporting of bad records. Include sample inputs, type hints and tests for interrupted imports.' \
  --prompt 'Extend the importer with a dry-run mode and concurrent workers. Explain the transaction boundaries in SQLite and provide implementation and examples for the tricky parts.' \
  --prompt 'Write a maintenance guide for the same tool that covers migrations, replaying a failed job, diagnosis, backups and automated integration tests. Include realistic examples.'
```
