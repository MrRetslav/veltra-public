# Veltra

### Built by [Valtres](https://valtres.net) × [Retslav](https://retslav.net)

**Two companies, one mission: big AI models, fast, on your own CPU. No GPU, no cloud, your data stays with you.**

C++20 CPU inference engine for Hybrid DeltaNet + Mixture-of-Experts language models. Runs `Qwen3.6-35B-A3B`, `Qwen3-30B-A3B` and dense `Qwen3` (0.6B-8B) today; `Qwen4-35B-A3B` runs too, with a converter that has not been run end to end yet ([details](#qwen4-35b-a3b)). Memory-mapped `.vlt` / `.lbt` weights, hand-written AVX2 / AVX-512 / NEON kernels (only x86 is benchmarked), native Multi-Token Prediction (MTP) & speculative decoding, an OpenAI-compatible HTTP server, and a Windows desktop app (Dutch interface).

Apache-2.0 · no model weights included ([model card](MODEL_CARD.md)) · [third-party notices](THIRD_PARTY_NOTICES.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_v03/hero_vs_llama_dark.png">
  <img alt="Qwen3.6-35B-A3B decode on CPU: Veltra top-5 + MTP 52.16 tok/s vs llama.cpp 12.44 tok/s (4.2x, changes answers; not a like-for-like test)" src="docs/assets/apex_v03/hero_vs_llama.png">
</picture>

## Quickstart (30 seconds)

```sh
git clone https://github.com/MrRetslav/veltra-public && cd veltra-public
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target veltra veltra-server veltra-selftest

build/veltra setup      # scans the CPU, tunes threads / pinning / cache, picks a model, runs a smoke test
build/veltra run        # starts the server and opens the chat page (http://127.0.0.1:8080/chat)
```

`veltra setup` downloads and converts a small Qwen3 model if you have none. For the big models see [How to run Qwen3.6-35B-A3B and Qwen4-35B-A3B](#how-to-run-qwen36-35b-a3b-and-qwen4-35b-a3b).
Needs a C++20 compiler and CMake; the CPU must support AVX2 + FMA. Windows: [docs/WINDOWS_BUILD.md](docs/WINDOWS_BUILD.md).

| command | |
|---|---|
| `veltra setup` | hardware scan + auto-tune, mode, model, smoke test ([docs/SETUP.md](docs/SETUP.md)) |
| `veltra tune` | measure this machine again; `--json` prints the profile ([docs/CPU_TUNING.md](docs/CPU_TUNING.md)) |
| `veltra convert <hf_dir> -o model.vlt` | Hugging Face checkpoint to `.vlt` ([docs/CONVERSION.md](docs/CONVERSION.md)) |
| `veltra run [model.vlt] [--verbose]` | start the server and open the chat; `--verbose` shows what was decided and the full command |
| `veltra serve [model.vlt]` | the same, in this console |

Your command-line flags always win over the stored settings ([docs/CONFIG.md](docs/CONFIG.md)). The plain server is still there:

```sh
build/veltra-server --model model.vlt --port 8099 --threads 8
curl http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

## How to run Qwen3.6-35B-A3B and Qwen4-35B-A3B

*(This answers [issue #5](https://github.com/MrRetslav/veltra-public/issues/5).)*

### Qwen3.6-35B-A3B

There is no ready-made `.vlt` to download; you convert the official checkpoint once. You need about 67 GiB (checkpoint) + 11.4 GiB (GGUF) of downloads, 12 GiB for the result, and Linux for the converter (tested there only; Windows and macOS are untested, WSL works as Linux; the converted file also runs on Windows).

```sh
pip install numpy torch gguf huggingface_hub
hf download Qwen/Qwen3.6-35B-A3B --local-dir hf/qwen3.6-35b-a3b
hf download unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf --local-dir gguf
build/veltra convert hf/qwen3.6-35b-a3b --gguf gguf/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf -o models/qwen3.6-35b-a3b.vlt --threads 8
build/veltra run models/qwen3.6-35b-a3b.vlt --verbose
```

`veltra run` detects the model (hybrid DeltaNet + MoE with an MTP block) and turns on MTP drafting (`--mtp 1 --mtp-k 6`) by itself. Choose the trade-off with the mode of `veltra setup`
or with flags:

| goal | command | measured on the reference machine |
|---|---|---|
| native top-8 routing (`exact` mode) | `veltra run MODEL --apex-exact` (adds `--moe-k 8`) | 44.74 tok/s average, 3.60x llama.cpp; same tokens as the same config without MTP |
| fastest (`apex`): top-5 experts, **changes answers** vs top-8 | `veltra run MODEL --apex` | 52.16 tok/s average, 4.19x llama.cpp (throughput prompts; about 3.4x on 162 real tasks) |

The numbers above used `VELTRA_DN_F16=1 VELTRA_DN_NT=0` (fp16 DeltaNet state); `veltra run` does not set them for you. Details, flags and the exact measurement setup: [docs/CONVERSION.md](docs/CONVERSION.md),
[Benchmarks](#benchmarks) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Qwen4-35B-A3B

The `qwen4` architecture, the sparse outlier residuals (`VELTRA_OUTL`) and adaptive drafting are in this tree. The engine loads the 37.54 GB R&D file and matches PyTorch on a tiny model
(9 parity gates); `veltra convert` accepts `qwen4_moe` ([docs/CONVERSION.md](docs/CONVERSION.md)). **Caveat:** the full 35B conversion needs about 75 GiB of downloads (the 25.8 GiB GGUF and about 49 GiB of Hugging Face shards) and was not run for this release,
so the converter is verified only for the first layer: a 1-layer run (`-- --max-layers 1`) is byte-identical to the corresponding tensors of the R&D file `q4_35b_qk.lbt`, which the development build of this converter produced.

```sh
pip install numpy torch gguf huggingface_hub
hf download Qwen/Qwen4-35B-A3B --include "*.json" "*.jinja" --local-dir hf/qwen4-35b-a3b
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q2_K_XL/*" --local-dir gguf   # both parts, 25.8 GiB
build/veltra convert hf/qwen4-35b-a3b --gguf gguf/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf -o models/qwen4-35b-a3b.vlt --threads 8
build/veltra run models/qwen4-35b-a3b.vlt --verbose
```

`veltra run` starts it with `--mtp 1 --mtp-k 1 --adaptive-draft`, `VELTRA_OUTL=5`, `VELTRA_ADAPT_NGRAM=1` and `VELTRA_MTP_MCOST_Q4=1` (flags and variables you set always win). The file is about 35 GiB and needs about 40 GiB of RAM
to stay in memory. Measured on this tree (reference machine, 9 December 2026, 4 prompts x 192 tokens, one run per configuration, other jobs idle): 19.98 tok/s without MTP, 27.19 with `--mtp 1 --mtp-k 1`,
27.37 with `--adaptive-draft`, 27.71 with `--adaptive-draft` + `VELTRA_ADAPT_NGRAM=1`; the greedy output was identical in all four (4/4 MD5, same configuration without drafting as the reference). The gain of adaptive drafting over
plain MTP here (+0.7% / +1.9%) is within run-to-run noise; the R&D report (+7.8% for the n-gram extension) was not reproduced on these short prompts.

## Hardware requirements

| model | `.vlt` size | RAM the start-up check wants free | measured here (reference machine, decode) |
|---|---:|---:|---|
| Qwen3-0.6B / 1.7B | 0.40 / 1.07 GiB | file + 3 GiB: 3.4 / 4.1 GiB | not measured in this release |
| Qwen3-4B | 2.35 GiB | 5.4 GiB | not measured in this release |
| Qwen3-8B | 4.92 GiB | 7.9 GiB | not measured in this release |
| Qwen3-30B-A3B (Instruct-2507, `q30b_qk`) | 11.14 GiB | 14.1 GiB | 19.5 tok/s default, 34.5 `--apex` ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)) |
| Qwen3.6-35B-A3B | 11.90 GiB | 14.9 GiB | 18.74 plain, 44.74 top-8 + MTP, 52.16 `--apex` + MTP |
| Qwen4-35B-A3B | 34.96 GiB | about 38 GiB | 27.7 tok/s (4 prompts, this tree); R&D 32.32 average |

- **RAM:** the model is memory-mapped. If the file plus 1 GiB does not fit in the free RAM, `veltra` warns that it will page from disk (far slower); with less than 3 GiB to spare it warns that it is tight.
  In practice: 16 GB of total RAM is usually not enough for the 30B/35B models, 24 GB is workable and 32 GB comfortable. This is derived from the check, not measured on those machines; all benchmarks ran with 128 GB.
- **CPU:** x86-64 with AVX2 + FMA (a CPU without it stops with exit code 3). ARM NEON kernels are compile-checked only. Decode speed is limited by memory bandwidth, so dual-channel (or more) RAM matters more than the
  core count; the reference machine reads 37.23 GB/s (DDR4-2666). `veltra tune` measures yours.
- **OS:** Linux (primary, all benchmarks), Windows 10/11 (desktop app and `veltra.exe`, Dutch interface; the Qwen3.6 converter is untested on Windows, use WSL), macOS untested.
- **Disk for conversion:** see [docs/CONVERSION.md](docs/CONVERSION.md); Python 3 with `numpy`, `torch` (and `gguf` for Qwen3.6) for the MoE converters, nothing for dense Qwen3.

## What is new in 0.3.0

**Veltra APEX v0.3** brings native Multi-Token Prediction (MTP), batched `f16` DeltaNet kernels and L3-resident speculative screening to hybrid DeltaNet + MoE models on consumer DDR4 CPUs:

- **Native top-8 routing + MTP (`--apex-exact --moe-k 8 --mtp 1 --mtp-k 6`):** 44.74 tok/s average / 49.68 peak (3.60x llama.cpp, 35.74 tok/s mixed real-world chat). Output is token-identical to the same configuration with `--mtp 0`
  (6/6 checks); that is parity of MTP drafting, not parity with the original model.
- **Engine pieces in this tree:** `--mtp-k` up to 7 with L3-resident draft screening (`MTP_SCREEN_V`), batched `f16` DeltaNet state (`VELTRA_DN_F16=1`) with batch-aware non-temporal stores (`VELTRA_DN_NT`), zero-copy rollback of the DeltaNet state and
  hybrid prompt caching, `VELTRA_OUTL` sparse outlier residuals, `QPAD`, `--adaptive-draft`. `NIB_MULTI` (named in the 0.3.0 notes) is still not in this tree, see [TODO_PORT_TO_PUBLIC.md](TODO_PORT_TO_PUBLIC.md) and the [CHANGELOG](CHANGELOG.md).
- **Qwen4-35B-A3B** results (32.88 tok/s single-stream, 74.9 tok/s 16-stream) are R&D numbers from the development build; the code is now in this tree but they were not re-measured, see below.

![Veltra APEX v0.3 Benchmark Overview](docs/assets/apex_v03/00_veltra_reddit_hero_card.png)

*The picture above also shows Qwen4 numbers; those are R&D results (code now in this repository, numbers not re-measured).*

## Benchmarks

### Fastest vs. `llama.cpp` (CPU-only)

> **Up to `4.19×` faster average decode (`+319%`) — `52.16 tok/s` avg / `58.38 tok/s` peak (`4.69×`, `59.28 tok/s` live burst = `4.77×`) vs. `llama.cpp` `12.44 tok/s`**  
> **`1.91×` faster prefill (`188.07` vs `98.24 tok/s`) · `-38%` Peak RAM (`7.47 GB` vs `12.09 GB`)**

| Metric | `llama.cpp` (`c212d25`) | Veltra APEX v0.3 (`--apex` Top-5 + MTP) | Difference |
|---|---:|---:|---|
| **Decode (mean)** | `12.44 tok/s` (`tg128`) | **`52.16 tok/s`** *(Native Top-8 routing + MTP: `44.74 tok/s` = **3.60×**)* | **`4.19×` faster (`+319%`)** |
| **Decode (peak / live burst)** | `12.44 tok/s` | **`58.38 tok/s`** *(live HTTP: `59.28 tok/s`)* | **`4.69×` – `4.77×` faster** |
| **Prefill (`pp512`)** | `98.24 tok/s` | **`188.07 tok/s`** | **`1.91×` faster (`+91%`)** |
| **Peak RAM (RSS)** | `12.09 GB` | **`7.47 GB`** | **`-38%` (`-4.62 GB`)** |

*Qwen3.6-35B-A3B on AMD Ryzen 9 3900 (12c/24t, DDR4-2666, CPU-only, 3-rep median). `--apex` (top-5 experts) changes answers vs native top-8 (`wiki.test.raw` PPL `9.55` vs `8.78` Native Top-8 / `8.00` `llama.cpp`); native top-8 routing (`--apex-exact --moe-k 8 + MTP`) achieves `3.60×` (`44.74 tok/s`). Full details below.*

> **Read this with the real-task result:** the table above compares a `tg128` run of llama.cpp (no speculative drafting) with Veltra on different prompts. On **162 real tasks with automatic checks**
> (same prompts, temperature 0), Veltra native top-8 + MTP was **2.99x** and top-5 + MTP **3.38x** faster than llama.cpp, with equal pass rates (154 / 153 vs 153 of 162). The fair real-task figure is about 3x;
> see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#162-real-tasks-8-december-2026).

### Measured results (APEX v0.3)

*Hardware & methodology: AMD Ryzen 9 3900 (Zen 2, 12c/24t, 64 MiB L3, AVX2) · 128 GB DDR4-2666 (~34.5 GB/s sustained read) · CPU-only · 12 physical cores pinned · 3-rep median · identical 16×512 `wiki.test.raw` half-window PPL (4,096 scored tokens).*

#### Qwen3.6-35B-A3B (`11.44 GiB` GGUF vs. `11.90 GiB` `.vlt`) - stable

| Engine / Config | `pp512` (tok/s) | Decode AGY Mean / Peak | Speedup | REAL Chat Mean (`code / nl / en / edit`) | `wiki.test.raw` PPL (16×512) | Peak RSS | Token parity (same config, MTP on vs off) |
|---|---:|---:|---:|---|---:|---:|---|
| **`llama.cpp` (`c212d25`, top-8, no drafting)** | 98.24 | 12.44 (`tg128`) | 1.00× | — | **8.0049 ± 0.325** | 12.09 GB | Baseline |
| **Veltra Native Top-8 (`--mtp 0`)** | — | 18.74 | 1.51× | — | 8.7787 | — | Plain baseline |
| **Veltra Native Top-8 (`--apex-exact --moe-k 8` + MTP)** | 155.69 | **44.74** / 49.68 | **3.60×** | **35.74** (`38.51 / 29.94 / 35.20 / 39.31`) | 8.7787 | 8.66 GB | **6/6 identical** to the same config with `--mtp 0` |
| **Veltra `--apex --moe-k 6 (+MTP)`** | 176.57 | **48.08** / 54.32 | **3.86×** | **40.52** (`42.44 / 31.40 / 42.09 / 46.17`) | 9.5338 | 7.96 GB | **6/6 identical** to `--moe-k 6 --mtp 0` |
| **Veltra `--apex` Top-5 (`+MTP`)** | **188.07** | **52.16** / **58.38** *(live 59.28)* | **4.19×** | **39.55** (`40.28 / 31.90 / 37.65 / 48.38`) | 9.5453 | **7.47 GB** (`-38%`) | **6/6 identical** to `--apex --mtp 0` |

<sub>*Experimental R&D note: `FWHT-64 + WH-3B` dense compression reaches `41.03 tok/s` REAL (`39.72 tok/s` NL chat, `49.41` AGY, PPL `9.7583`).*</sub>

> **Transparency & File-Size / PPL Breakdown (`UD-Q2_K_XL.gguf` vs. `.lbt` / `.vlt`):**
> - **Routing parity:** `--apex` (top-5 experts) and `--apex --moe-k 6` (top-6 experts) reduce active routed experts below native top-8 and **are not lossless** relative to native top-8 (disclosed above via `wiki.test.raw` PPL). Only `--apex-exact --moe-k 8` matches native top-8 routing.
> - **Why `q36_35b_qk.lbt` (`11.90 GiB`) is `+0.46 GiB` larger than `UD-Q2_K_XL.gguf` (`11.44 GiB`):** `+436 MB` embedded MTP draft block + `+390 MB` `int8` embeddings and `lm_head`.
> - **Why Native Top-8 PPL is `8.7787` vs `llama.cpp` `8.0049`:** Verified 4×512 ablation confirms `VELTRA_DN_F16=1`, `int8` KV cache, and CREST add zero PPL penalty; the `+0.77` delta comes from converting non-expert dense projections (`attn` / `deltanet` / `shexp`) from `Q5_K`/`Q6_K`/`Q8_0` to 4-bit `.n4`.
> - **Why `--apex` Top-5 (`9.5453`) nearly matches `--moe-k 6` (`9.5338`, `+0.0115`):** `--apex` applies `rc3_nrm=6` (router weight renormalization over the top-6 probability mass), preserving output quality at top-5 expert bandwidth while saving ~500 MB RSS and gaining +8.5% AGY decode speed.

#### Qwen4-35B-A3B Heavy Class (`37.54 GB`) - R&D numbers, not re-measured on this tree

These numbers were measured on the development build. Its `qwen4` architecture, `OUTL=5` and the batching code are now in this source tree, but the table was not re-measured on it
([TODO_PORT_TO_PUBLIC.md](TODO_PORT_TO_PUBLIC.md)); batched serving is `--batch-sched N` (default off).

| Mode (`OUTL=5 + batched f16 DeltaNet + batch-aware NT`) | Throughput (tok/s) | Notes |
|---|---:|---|
| T=1 single-stream (9 pinned threads) | 32.88 | `code 29.54 / nl 30.92 / en 29.48 / edit 41.57` |
| 16-stream live HTTP server | 67.7 | concurrent server aggregate |
| 8-stream batch (offline) | 68.86 | `116.18 ms` / 8-token batch |
| 16-stream batch (offline) | 74.9 | saturated DDR4 memory bandwidth |

Later R&D runs (Qwen3.6 `--adaptive-draft` v2, Qwen4 with adaptive n-gram drafting) are listed in [TODO_PORT_TO_PUBLIC.md](TODO_PORT_TO_PUBLIC.md), also labelled R&D.

#### Detailed charts (the bottom right chart shows R&D Qwen4 numbers)

<table>
  <tr>
    <td><img src="docs/assets/apex_v03/01_q36_decode_ladder.png" alt="Qwen3.6-35B-A3B Decode Speed Ladder"></td>
    <td><img src="docs/assets/apex_v03/02_q36_pareto_speed_vs_ppl.png" alt="Qwen3.6-35B-A3B Pareto Speed vs Perplexity"></td>
  </tr>
  <tr>
    <td><img src="docs/assets/apex_v03/03_q36_prefill_and_ram.png" alt="Qwen3.6-35B-A3B Prefill Speed and Peak RAM"></td>
    <td><img src="docs/assets/apex_v03/04_qwen4_heavy_showcase.png" alt="Qwen4-35B-A3B Heavy Class Single vs Batched Throughput"></td>
  </tr>
</table>

<details>
<summary>Previous Baseline: Qwen3-30B-A3B (APEX v0.2)</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_preview_dark.png">
  <img alt="How much faster than llama.cpp: ik_llama.cpp, Veltra, Pareto mode and APEX on Qwen3-30B-A3B, in percent" src="docs/assets/apex_preview.png">
</picture>

| engine | decode, tok/s | prompt processing, tok/s | tasks passed (of 160) | peak RAM |
|---|---|---|---|---|
| Veltra | 19.5 / 18.6 / 17.3 | 93 / 97 / 88 | 145 | 9.7 GiB |
| Veltra `--pareto-max` (beta, changes answers) | 25.6 / 24.7 / 22.0 | 105 / 127 / 111 | 140 | 9.4 GiB |
| llama.cpp | 17.0 / 15.6 / 11.9 | 57 / 66 / 57 | 148 | 13.6 GiB |
| Veltra `--apex` (v0.2, changes answers) | 34.5 / 31.0 / 26.6 | 130 / 150 / 127 | 148 (internal) | 9.4 GiB |

Prompts of 63 / 524 / 2088 tokens. Qwen3-30B-A3B, AMD Ryzen 9 3900, CPU only, 8 threads, greedy, medians. Method and limits: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_by_task_dark.png">
  <img alt="APEX gain per kind of task on Qwen3-30B-A3B" src="docs/assets/apex_by_task.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_35b_dark.png">
  <img alt="APEX with native MTP on Qwen3.6-35B-A3B (v0.2)" src="docs/assets/apex_35b.png">
</picture>

</details>

## Status

| part | status |
|---|---|
| `veltra` command (`setup`, `tune`, `convert`, `run`, `serve`) | new, unit-tested (`veltra-selftest`), smoke-tested on one Linux machine |
| Standard mode, x86 kernels, speculative decoding, OpenAI-compatible server | working, measured |
| Qwen3.6-35B-A3B (`--apex`, `--apex-exact`, native MTP, f16 DeltaNet) | working, measured on the 0.3.0 release |
| Qwen3-30B-A3B (`--apex`, `--apex-exact`) | working, measured (v0.2); `--apex` needs the EAGLE-3 drafter file |
| Qwen4-35B-A3B | engine and `veltra convert` in this tree; engine verified on a tiny model and on the R&D file (greedy parity), **full conversion not run**; throughput table is R&D |
| `--apex` | changes answers (top-5 experts); off by default |
| `--pareto-max` | beta, off by default, changes answers |
| ARM (NEON) kernels | compile-checked only |
| GPU offload | experimental, not part of this release |

## Documentation

| | |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | `veltra setup`, `run`, `serve`, modes, exit codes, troubleshooting |
| [docs/CPU_TUNING.md](docs/CPU_TUNING.md) | what `veltra tune` detects and measures, thread/pinning/cache rules, overrides |
| [docs/CONFIG.md](docs/CONFIG.md) | `config.json`: location, every field, precedence |
| [docs/CONVERSION.md](docs/CONVERSION.md) | converting checkpoints: Qwen3, Qwen3-30B-A3B, Qwen3.6-35B-A3B |
| [TODO_PORT_TO_PUBLIC.md](TODO_PORT_TO_PUBLIC.md) | R&D results and features that are not in this repository yet |
| [docs/APEX.md](docs/APEX.md) | APEX presets, drafter set-up, flags, requirements |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | measurements, quality, memory, methodology, how to reproduce |
| [docs/ENGINE.md](docs/ENGINE.md) | techniques in the source tree, speed flags, model files, environment variables |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Pareto mode (beta), GPU offload, ideas that did not work |
| [docs/WINDOWS_BUILD.md](docs/WINDOWS_BUILD.md) | Windows desktop app build |
| [docs/INTERFACES.md](docs/INTERFACES.md) · [qk_format](docs/qk_format.md) · [i3_format](docs/i3_format.md) | file formats and interfaces |
| [docs/ROADMAP.md](docs/ROADMAP.md) · [CHANGELOG.md](CHANGELOG.md) | plans and release notes |
