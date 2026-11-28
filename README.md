# Mini Inference

Mini Inference is a lightweight terminal chat for local LiquidAI LFM text models on Linux.

```sh
./build/mini-inference
```

- `Ctrl+C` quitte le chat. `/stop` arrête la réponse en cours.
- `/new` ouvre une nouvelle conversation.
- `/model <chemin>` change de modèle.
- `/help` affiche les raccourcis. `Ctrl+D` quitte le chat quand l’invite est vide.

## Install on Debian or Ubuntu

```sh
sudo apt install build-essential cmake libncurses-dev ca-certificates
cmake -S . -B build
cmake --build build --target mini-inference --parallel 4
```
