# Mini Inference

Mini Inference is a lightweight terminal chat for local LiquidAI LFM text models on Linux.

```sh
./build/mini-inference
```

## Install on Debian or Ubuntu

```sh
sudo apt install build-essential cmake libncurses-dev ca-certificates
cmake -S . -B build
cmake --build build --target mini-inference --parallel 4
```
