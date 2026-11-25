# Mini Inference

Mini Inference is a lightweight Linux chat that runs language models on your CPU. Choose a local GGUF file in the GTK interface and read replies as they are generated.

Tested models include **Qwen 3.5 0.8B**, **Ternary Bonsai 2 (2B, 4B, and 9B)**, and **Ternary Bonsai 2.5 (27B)**.

```sh
./build-gtk-verified/mini-inference
```

## Install on Debian or Ubuntu

```sh
sudo apt install build-essential cmake pkg-config libgtk-3-dev ca-certificates
```

```sh
cmake -S . -B build-gtk-verified
cmake --build build-gtk-verified --target mini-inference --parallel 4
```
