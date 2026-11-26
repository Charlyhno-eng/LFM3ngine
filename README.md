# Mini Inference

Mini Inference is a lightweight Linux chat for LiquidAI LFM3 1.7B. Choose the local GGUF in GTK and stream replies from your CPU.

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
