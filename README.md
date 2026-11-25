# Mini Inference

Mini Inference is a lightweight Linux chat for running the Ternary Bonsai 2 2B model locally.

```sh
./build-gtk-verified/mini-inference
```

## Install on Debian or Ubuntu

```sh
sudo apt install build-essential cmake pkg-config libgtk-3-dev curl ca-certificates
```

```sh
mkdir -p model
model_file=model/Ternary-Bonsai-2-2B-PQ2_0.gguf
curl -fL --retry 3 -o "$model_file.part" \
  https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/683f7be2629342a50987627b40881e54761a2430/Ternary-Bonsai-2-2B-PQ2_0.gguf &&
  printf '%s  %s\n' d5f01a4ecaf49239653308ee732ad1a0c5f802c0ddb997549fc7b694c8b45928 "$model_file.part" |
  sha256sum --check - &&
  mv "$model_file.part" "$model_file"
```

```sh
cmake -S . -B build-gtk-verified
cmake --build build-gtk-verified --target mini-inference --parallel 4
```
