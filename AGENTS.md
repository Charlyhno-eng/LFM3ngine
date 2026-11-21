# Mini Inference

## But du projet

Faire tourner le modèle local Ternary Bonsai 2 2B (GGUF PQ2_0) dans un chat Linux léger, en vue d’un usage sur du matériel IoT. L’application est écrite en C11, avec une interface GTK 3 et un mode terminal. Elle appelle le moteur d’inférence C/C++ via son API C.

## Améliorations apportées

- L’utilisateur peut saisir et envoyer la première question pendant le chargement. Les réponses s’affichent au fil de la génération, avec arrêt et réutilisation du contexte entre les échanges.
- L’interface affiche le débit en tokens/s, la RAM résidente et le pourcentage CPU du processus.
- Sur x86-64, le moteur ik_llama.cpp optimisé pour Bonsai porte le débit médian de 21,5 à 45,1 tokens/s en terminal sur l’i7-1195G7 testé. L’option `--low-memory` réduit l’empreinte RAM, et `MINI_GUI=OFF` permet une compilation sans GTK pour l’embarqué. Les commandes et mesures sont dans le [README](README.md).
