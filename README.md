# mini-inference

Chat Linux pour le modèle local Ternary Bonsai 2 2B. Le programme cherche
`model/Ternary-Bonsai-2-2B-PQ2_0.gguf` par défaut. Pour utiliser un autre
emplacement, passez `--model CHEMIN`.

## Récupérer le modèle

Le GGUF est distribué par [Prism ML](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf).
Téléchargez-le après avoir cloné le dépôt. Ce fichier de 517 Mo est ignoré par Git.

```sh
mkdir -p model
model_file=model/Ternary-Bonsai-2-2B-PQ2_0.gguf
curl -fL --retry 3 -o "$model_file.part" \
  https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/683f7be2629342a50987627b40881e54761a2430/Ternary-Bonsai-2-2B-PQ2_0.gguf &&
  printf '%s  %s\n' d5f01a4ecaf49239653308ee732ad1a0c5f802c0ddb997549fc7b694c8b45928 "$model_file.part" |
  sha256sum --check - &&
  mv "$model_file.part" "$model_file"
```

## Compiler et lancer

Il faut CMake 3.22 ou plus récent, des compilateurs C et C++ et un accès
réseau lors de la première configuration pour télécharger le moteur.
L’interface graphique requiert aussi pkg-config et les en-têtes GTK 3
(`libgtk-3-dev` sous Debian et Ubuntu).

```sh
cmake -S . -B build-gtk-verified
cmake --build build-gtk-verified --target mini-inference --parallel 4
./build-gtk-verified/mini-inference
```

Pour compiler sans GTK avec le moteur Prism et tester une question en terminal :

```sh
cmake -S . -B build-cli-verified -DMINI_GUI=OFF -DMINI_IK=OFF
cmake --build build-cli-verified --target mini-inference --parallel 4
./build-cli-verified/mini-inference --low-memory --greedy --prompt 'Combien font 2 + 2 ?'
```

Si CMake signale que le projet a changé d’emplacement, configurez dans
un nouveau dossier avec `-B`, puis utilisez le même dossier pour la
compilation et le lancement. Le cache CMake conserve les anciens chemins
absolus.

## Mesurer le débit

Sur x86-64, la compilation par défaut utilise IK avec trois threads CPU.
Le moteur affecte les threads aux cœurs physiques autorisés en priorité.
Ajustez ce réglage avec `--threads N` pour votre machine.

```sh
./build-gtk-verified/mini-inference --greedy --max-tokens 128 \
  --prompt 'Write a detailed story about an explorer visiting Mars. Include many details and dialogue.'
```

Sur l’i7-1195G7, la médiane de trois essais pour cette commande est passée
de 23,17 à 24,50 tok/s avec le même GGUF. Le débit exclut le chargement et
le délai du premier token. Ce délai, mesuré après le chargement, est passé
de 0,28 à 0,33 s.

## Avertissement GTK sur le bus d’accessibilité

Si GTK signale un socket `at-spi/bus_0` absent alors que la session graphique
utilise systemd et AT-SPI, redémarrez le service dans votre session utilisateur
puis relancez le chat.

```sh
systemctl --user restart at-spi-dbus-bus.service
gdbus call --session --dest org.a11y.Bus --object-path /org/a11y/bus --method org.a11y.Bus.GetAddress
```
