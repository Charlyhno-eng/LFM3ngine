![LFM3ngine badge and wordmark. High-performance CPU-only inference.](docs/assets/lfm3ngine-banner.svg)

# LFM3ngine

LFM3ngine is a lightweight inference engine and terminal chat for Linux machines without a GPU. It runs Liquid AI’s 1.7-billion-parameter LFM3 model locally in Q4_K_M GGUF format. In our CPU-only tests, it delivered **twice the token generation throughput of llama.cpp**.

Native C clients can pass a prompt and an optional GBNF grammar to `mini_generate_grammar` and reuse the loaded model across requests. Constrained decoding uses the fast projection when available. Set `full_logits` to select the best valid token across the full vocabulary at each step. [C example](docs/native-api.md) · [Benchmark and reproduction commands](docs/optimization/lfm3-grammar-decode-2026-12-01.md)

[Download LFM3 1.7B Q4_K_M GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q4_K_M.gguf)

## Install on Debian, Ubuntu or Linux Mint

```sh
sudo apt update
sudo apt install build-essential cmake git libncurses-dev
git clone https://github.com/Charlyhno-eng/LFM3ngine.git
cd LFM3ngine
cmake -S . -B build
cmake --build build --target LFM3ngine --parallel 4
```

## Run in a terminal

```sh
./build/LFM3ngine
```

Enter `/model` in the chat followed by the local path to your GGUF. LFM3ngine remembers that path for future sessions.

```text
/model /path/to/LFM3-1.7B-Q4_K_M.gguf
```
