# Veltra

### Built by [Valtres](https://valtres.net) × [Retslav](https://retslav.net)

**Two companies, one mission: big AI models, fast, on your own CPU. No GPU, no cloud, your data stays with you.**

C++20 CPU inference engine for Hybrid DeltaNet + Mixture-of-Experts language models (`Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, `Qwen3-30B-A3B`). Memory-mapped `.vlt` / `.lbt` weights, hand-written AVX2 / AVX-512 / NEON kernels (only x86 is benchmarked), native Multi-Token Prediction (MTP) & speculative decoding, an OpenAI-compatible HTTP server, and a Windows desktop app (Dutch interface).

Apache-2.0 · no model weights included ([model card](MODEL_CARD.md)) · [third-party notices](THIRD_PARTY_NOTICES.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_v03/hero_vs_llama_dark.png">
  <img alt="Qwen3.6-35B-A3B decode on CPU: Veltra top-5 + MTP 52.16 tok/s vs llama.cpp 12.44 tok/s (4.2x, changes answers; not a like-for-like test)" src="docs/assets/apex_v03/hero_vs_llama.png">
</picture>

## Fastest vs. `llama.cpp` (CPU-Only)

> **Up to `4.19×` faster average decode (`+319%`) — `52.16 tok/s` avg / `58.38 tok/s` peak (`4.69×`, `59.28 tok/s` live burst = `4.77×`) vs. `llama.cpp` `12.44 tok/s`**  
> **`1.91×` faster prefill (`188.07` vs `98.24 tok/s`) · `-38%` Peak RAM (`7.47 GB` vs `12.09 GB`)**

| Metric | `llama.cpp` (`c212d25`) | Veltra APEX v0.3 (`--apex` Top-5 + MTP) | Difference |
|---|---:|---:|---|
| **Decode (mean)** | `12.44 tok/s` (`tg128`) | **`52.16 tok/s`** *(Native Top-8 lossless: `44.74 tok/s` = **3.60×**)* | **`4.19×` faster (`+319%`)** |
| **Decode (peak / live burst)** | `12.44 tok/s` | **`58.38 tok/s`** *(live HTTP: `59.28 tok/s`)* | **`4.69×` – `4.77×` faster** |
| **Prefill (`pp512`)** | `98.24 tok/s` | **`188.07 tok/s`** | **`1.91×` faster (`+91%`)** |
| **Peak RAM (RSS)** | `12.09 GB` | **`7.47 GB`** | **`-38%` (`-4.62 GB`)** |

*Qwen3.6-35B-A3B on AMD Ryzen 9 3900 (12c/24t, DDR4-2666, CPU-only, 3-rep median). `--apex` (top-5 experts) changes answers vs native top-8 (`wiki.test.raw` PPL `9.55` vs `8.78` Native Top-8 / `8.00` `llama.cpp`); lossless Native Top-8 routing (`--apex-exact --moe-k 8 + MTP`) achieves `3.60×` (`44.74 tok/s`). Full details below.*

## Announcing Veltra APEX v0.3

**Veltra APEX v0.3** brings native Multi-Token Prediction (MTP), batched `f16` DeltaNet kernels, and L3-resident speculative screening to hybrid DeltaNet + MoE models on consumer DDR4 CPUs:

- **Lossless Native Top-8 routing (`--apex-exact --moe-k 8 --mtp 1 --mtp-k 6`):** **44.74 tok/s avg / 49.68 tok/s peak** (**3.60×** vs `llama.cpp`, `35.74 tok/s` mixed real-world chat), verified **6/6 bit-exact token parity** against plain `--mtp 0`.
- **`Qwen4-35B-A3B` Heavy Class (`37.54 GB`):** **32.88 tok/s** single-stream (`T=1`, 9 pinned cores) and **67.7 tok/s live / 74.9 tok/s offline** 16-stream batched decode (`OUTL=5` sparse outlier residuals + batched `f16` DeltaNet state + batch-aware non-temporal stores).
- **Key engine upgrades:** native `MTP-k=6` with L3-resident `MTP_SCREEN_V=32768`, `QPAD` + parallel plane-2 prep, `NIB_MULTI=16` fused nibble MoE, `IQ3_IDX=2` AVX2 kernels, batched `f16` DeltaNet state with zero-copy speculative rollback, and hybrid DeltaNet prompt caching.

![Veltra APEX v0.3 Benchmark Overview — Qwen3.6-35B-A3B & Qwen4-35B-A3B](docs/assets/apex_v03/00_veltra_reddit_hero_card.png)

## Measured Results (APEX v0.3)

*Hardware & methodology: AMD Ryzen 9 3900 (Zen 2, 12c/24t, 64 MiB L3, AVX2) · 128 GB DDR4-2666 (~34.5 GB/s sustained read) · CPU-only · 12 physical cores pinned · 3-rep median · identical 16×512 `wiki.test.raw` half-window PPL (4,096 scored tokens).*

### Qwen3.6-35B-A3B (`11.44 GiB` GGUF vs. `11.90 GiB` `.lbt` / `.vlt`)

| Engine / Config | `pp512` (tok/s) | Decode AGY Mean / Peak | Speedup | REAL Chat Mean (`code / nl / en / edit`) | `wiki.test.raw` PPL (16×512) | Peak RSS | Parity vs Plain `--mtp 0` |
|---|---:|---:|---:|---|---:|---:|---|
| **`llama.cpp` (`c212d25`, top-8)** | 98.24 | 12.44 (`tg128`) | 1.00× | — | **8.0049 ± 0.325** | 12.09 GB | Baseline |
| **Veltra Native Top-8 (`--mtp 0`)** | — | 18.74 | 1.51× | — | 8.7787 | — | Plain baseline |
| **Veltra Native Top-8 (`+MTP`)** | 155.69 | **44.74** / 49.68 | **3.60×** | **35.74** (`38.51 / 29.94 / 35.20 / 39.31`) | 8.7787 | 8.66 GB | **6/6 exact** vs `--mtp 0` |
| **Veltra `--apex --moe-k 6 (+MTP)`** | 176.57 | **48.08** / 54.32 | **3.86×** | **40.52** (`42.44 / 31.40 / 42.09 / 46.17`) | 9.5338 | 7.96 GB | **6/6 exact** vs `--moe-k 6 --mtp 0` |
| **Veltra `--apex` Top-5 (`+MTP`)** | **188.07** | **52.16** / **58.38** *(live 59.28)* | **4.19×** | **39.55** (`40.28 / 31.90 / 37.65 / 48.38`) | 9.5453 | **7.47 GB** (`-38%`) | **6/6 exact** vs `--apex --mtp 0` |

<sub>*Experimental R&D note: `FWHT-64 + WH-3B` dense compression reaches `41.03 tok/s` REAL (`39.72 tok/s` NL chat, `49.41` AGY, PPL `9.7583`).*</sub>

> **Transparency & File-Size / PPL Breakdown (`UD-Q2_K_XL.gguf` vs. `.lbt` / `.vlt`):**
> - **Routing parity:** `--apex` (top-5 experts) and `--apex --moe-k 6` (top-6 experts) reduce active routed experts below native top-8 and **are not lossless** relative to native top-8 (disclosed above via `wiki.test.raw` PPL). Only `--apex-exact --moe-k 8` matches native top-8 routing.
> - **Why `q36_35b_qk.lbt` (`11.90 GiB`) is `+0.46 GiB` larger than `UD-Q2_K_XL.gguf` (`11.44 GiB`):** `+436 MB` embedded MTP draft block + `+390 MB` `int8` embeddings and `lm_head`.
> - **Why Native Top-8 PPL is `8.7787` vs `llama.cpp` `8.0049`:** Verified 4×512 ablation confirms `VELTRA_DN_F16=1`, `int8` KV cache, and CREST add zero PPL penalty; the `+0.77` delta comes from converting non-expert dense projections (`attn` / `deltanet` / `shexp`) from `Q5_K`/`Q6_K`/`Q8_0` to 4-bit `.n4`.
> - **Why `--apex` Top-5 (`9.5453`) nearly matches `--moe-k 6` (`9.5338`, `+0.0115`):** `--apex` applies `rc3_nrm=6` (router weight renormalization over the top-6 probability mass), preserving output quality at top-5 expert bandwidth while saving ~500 MB RSS and gaining +8.5% AGY decode speed.

### Qwen4-35B-A3B Heavy Class (`37.54 GB`)

| Mode (`OUTL=5 + batched f16 DeltaNet + batch-aware NT`) | Throughput (tok/s) | Notes |
|---|---:|---|
| **T=1 Single-Stream (`9T` pinned)** | **32.88** | `code 29.54 / nl 30.92 / en 29.48 / edit 41.57` |
| **16-Stream Live HTTP Server** | **67.7** | Concurrent server aggregate |
| **8-Stream Batch (offline)** | **68.86** | `116.18 ms` / 8-token batch |
| **16-Stream Batch (offline)** | **74.9** | Saturated DDR4 memory bandwidth |

### Detailed Charts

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
| Standard mode, x86 kernels, speculative decoding, OpenAI-compatible server | working, measured |
| ARM (NEON) kernels | compile-checked only |
| `--pareto-max` | beta, off by default, changes answers |
| `--apex`, `--apex-exact` | v0.3 (`Qwen3-30B`, `Qwen3.6-35B`, `Qwen4-35B`; native MTP & batched `f16` DeltaNet); off by default; `--apex` changes answers |
| GPU offload | experimental, not part of this release |

## Quickstart

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target veltra-server veltra-gen veltra-selftest
build/veltra-server --model model.vlt --port 8099 --threads 8
curl http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

Chat page: `http://127.0.0.1:8099/chat`.

**Qwen3.6-35B-A3B (APEX v0.3 with native MTP & `f16` DeltaNet):**

```sh
# Lossless Native Top-8 routing + MTP
VELTRA_DN_F16=1 VELTRA_DN_NT=0 build/veltra-server --model models/qwen3.6-35b-a3b.vlt --threads 12 --apex-exact --moe-k 8 --mtp 1 --mtp-k 6

# Fast Pareto (--apex Top-5 + rc3_nrm=6 + MTP; changes answers vs Top-8)
VELTRA_DN_F16=1 VELTRA_DN_NT=0 build/veltra-server --model models/qwen3.6-35b-a3b.vlt --threads 12 --apex --mtp 1 --mtp-k 6
```

**Qwen3-30B-A3B (requires converted `.egl` EAGLE-3 drafter next to the model):**

```sh
build/veltra-server --model models/qwen3-30b-a3b.vlt --apex          # fastest, changes answers
build/veltra-server --model models/qwen3-30b-a3b.vlt --apex-exact    # same tokens as --pareto-max
```

## Documentation

| | |
|---|---|
| [docs/APEX.md](docs/APEX.md) | APEX presets, drafter set-up, flags, requirements |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | measurements, quality, memory, methodology, how to reproduce |
| [docs/ENGINE.md](docs/ENGINE.md) | techniques in the source tree, speed flags, model files, environment variables |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Pareto mode (beta), GPU offload, ideas that did not work |
| [docs/WINDOWS_BUILD.md](docs/WINDOWS_BUILD.md) | Windows desktop app build |
| [docs/INTERFACES.md](docs/INTERFACES.md) · [qk_format](docs/qk_format.md) · [i3_format](docs/i3_format.md) | file formats and interfaces |
| [docs/ROADMAP.md](docs/ROADMAP.md) · [CHANGELOG.md](CHANGELOG.md) | plans and release notes |
