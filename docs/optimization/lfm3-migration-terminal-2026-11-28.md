# Migration du chat vers le terminal

Le chat interactif utilise ncurses. Il charge le moteur et le GGUF à la
première question ou à la sélection d’un modèle. Le rendu Markdown et
les mesures en direct restent dans la boucle du terminal. La génération
s’exécute sur un thread de travail. La migration est conservée.

## Mémoire à l’accueil

Sur l’i7-1195G7, en Release natif, le RSS du terminal après trois secondes
est de **2,93 MiB** en médiane sur cinq lancements. Les mesures de
`/proc/<pid>/smaps_rollup` sont de 3 000, 2 996, 3 000, 2 996 et
3 000 KiB. Le pseudo-terminal avait 110 colonnes et 24 lignes, avec
`TERM=xterm-256color` et la locale `C.UTF-8`. Les mappages du processus
confirment que le module d’inférence et le GGUF restent absents à l’accueil.

La référence historique de l’accueil X11 était de **2,77 MiB** sur la même
machine, en médiane sur cinq lancements mesurés à trois secondes sous
KWin/X11.

## Contrôle du débit moteur

Le benchmark dédié compare la compilation terminal précédente et la nouvelle
compilation sur LFM3 1.7B Q4_K_M, avec quatre threads automatiques, le
contexte 4 096, la graine 2026 et 96 tokens par réponse. Les consignes sont
celles du [rapport sur l’allocation CPU et RAM](lfm3-allocation-cpu-ram-2026-11-28.md).
Les deux exécutables ont été lancés successivement pour chaque consigne,
en alternant leur ordre.

| Réponse naturelle | Avant | Après |
| --- | ---: | ---: |
| Récit sur Mars | 26,54 tok/s | 26,46 tok/s |
| Explication du cache de pages Linux | 26,41 tok/s | 26,45 tok/s |
| Code Python et SQLite | 25,94 tok/s | 26,33 tok/s |
| Moyenne harmonique | 26,29 tok/s | 26,41 tok/s |

Les trois sorties sont identiques octet pour octet. Ce contrôle comporte
une paire de mesures par consigne et porte sur le moteur via
`mini-inference-bench`.

## Comparaison des applications GTK et terminal

Un second essai compare l’ancienne application GTK, le terminal initial et
le terminal avec un rafraîchissement allégé. Le test lance les applications
elles-mêmes sur le même i7-1195G7, sous Xvfb pour GTK et dans un
pseudo-terminal de 180 colonnes par 31 lignes pour le chat terminal.
Chaque essai ouvre le modèle avant de soumettre la première question.
Un module de mesure fixe la graine à 2026 et limite la réponse à 256 tokens.
Le contexte reste à 4 096 tokens et les quatre threads sont sélectionnés
automatiquement. Chaque case donne la médiane de trois passages. L’ordre
des versions tourne entre les passages.

| Prompt | GTK | Terminal initial | Terminal allégé |
| --- | ---: | ---: | ---: |
| Biocomputing | 27,00 tok/s | 26,48 tok/s | 26,43 tok/s |
| Cache de pages Linux | 26,99 tok/s | 27,16 tok/s | 27,32 tok/s |
| File de tâches Python et SQLite | 27,04 tok/s | 27,32 tok/s | 27,35 tok/s |
| Moyenne harmonique | 27,01 tok/s | 26,98 tok/s | 27,03 tok/s |

Pour chaque prompt, le nombre de tokens et l’empreinte de la réponse
correspondent sur les neuf passages. Le débit utilise les intervalles entre
le premier et le dernier token de la réponse. Le débit en direct de GTK
s’affichait sur une fenêtre glissante de 32 intervalles avant de basculer
sur la moyenne en fin de réponse.

Le terminal regroupe les rafraîchissements de génération à 125 ms au lieu de
80 ms en l’absence de frappe. Il saute les images sans changement et limite
la mise à jour du panneau de réponse aux lignes de la réponse en cours.
Sur les neuf mesures du terminal, les octets écrits dans le pseudo-terminal
durant les réponses passent de 46 687 à 35 766, soit **−23,4 %**. Le
rafraîchissement allégé est conservé pour cette réduction du trafic
d’affichage. Le débit moyen reste proche entre les trois versions. L’écart
de 3 tok/s signalé ne se retrouve pas dans cette comparaison.

Consignes utilisées.

> que penses tu du biocomputing ?

> Explique en detail le cache de pages de Linux. Donne des exemples de lecture, d'ecriture et de pression memoire.

> Design a reliable local task queue in Python using asyncio and SQLite. Explain the transaction boundaries and include illustrative code.
