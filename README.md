# Mini Inference

Mini Inference is a lightweight terminal chat for running LiquidAI LFM3 locally on a Linux CPU.

```sh
./build/mini-inference
```

## Install on Debian or Ubuntu

```sh
sudo apt install build-essential cmake libncurses-dev
cmake -S . -B build
cmake --build build --target mini-inference --parallel 4
```
