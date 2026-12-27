# Veltra

### Built by [Valtres](https://valtres.net) × [Retslav](https://retslav.net)

**Two companies, one mission: big AI models, fast, on your own CPU. No GPU, no cloud, your data stays with you.**

C++20 CPU inference engine for Hybrid DeltaNet + Mixture-of-Experts language models. Runs `Qwen3.6-35B-A3B`, `Qwen3-30B-A3B` and dense `Qwen3` (0.6B-8B) today; `Qwen4-35B-A3B` runs too, with a converter that has not been run end to end yet ([details](#qwen4-35b-a3b)). Memory-mapped `.vlt` / `.lbt` weights, hand-written AVX2 / AVX-512 / NEON kernels (only x86 is benchmarked), native Multi-Token Prediction (MTP) & speculative decoding, an OpenAI-compatible HTTP server, and a Windows desktop app (Dutch interface).

Apache-2.0 · no model weights included ([model card](MODEL_CARD.md)) · [third-party notices](THIRD_PARTY_NOTICES.md)

<p align="center">
  <img alt="Qwen4-35B-A3B on CPU: Veltra v5_lossless 38.48 tok/s vs llama.cpp 8.77-12.74 tok/s (4.39x vs plain, 3.02x vs MTP-3, 14/14 bit-exact MD5)" src="docs/charts/qwen4_de1_vs_llamacpp.png" width="100%">
</p>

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

## Optional features

All of these are off by default.

| feature | how to turn it on | notes |
|---|---|---|
| MTP drafting with temperature > 0 | `--mtp 1` and `VELTRA_MTP_SAMP=1` (draft the most likely token) or `2` (draft a sampled token) | rejection sampling keeps the output distribution; the text differs from a run without it at the same seed. Short smoke test on Qwen3.6 only |
| screened output head with temperature > 0 | `VELTRA_SAMP_SCREEN=1` together with `--screen-head` or `--apex` | an approximation: tokens outside the screened set get no probability |
| larger request bodies | `VELTRA_BODY_MB=N` (1 to 256) for `/v1/chat/completions` and `/v1/completions`, default 1 MiB | the body is read before the token check, so raise it only on a trusted network |
| MTP fusion weights in f16 | `--mtp-fc f16` on `python/export_qwen4_stream.py` | no full conversion was run with this option yet |
| image input, Qwen4 only, experimental | `python python/export_qwen4_visual.py --mmproj mmproj-BF16.gguf --out <model name>.visual.vlt`, put the file next to the model (or set `VELTRA_VISION_SIDECAR`), send `image_url` parts with a base64 `data:` URI | request handling is tested, image answers are not. The text model uses plain positions for image tokens, not the 3D positions of the reference model, so answers can differ from it |

Image limits per request: at most 8 images, 16384 pixels per side, 64 megapixels and an aspect ratio of 200:1. Images do not work in batch mode. A photo often needs `VELTRA_BODY_MB` above the default.

## Hardware requirements

| model | `.vlt` size | RAM the start-up check wants free | measured here (reference machine, decode) |
|---|---:|---:|---|
| Qwen3-0.6B / 1.7B | 0.40 / 1.07 GiB | file + 3 GiB: 3.4 / 4.1 GiB | not measured in this release |
| Qwen3-4B | 2.35 GiB | 5.4 GiB | not measured in this release |
| Qwen3-8B | 4.92 GiB | 7.9 GiB | not measured in this release |
| Qwen3-30B-A3B (Instruct-2507, `q30b_qk`) | 11.14 GiB | 14.1 GiB | 19.5 tok/s default, 34.5 `--apex` ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)) |
| Qwen3.6-35B-A3B | 11.90 GiB | 14.9 GiB | 18.74 plain, 44.74 top-8 + MTP, 52.16 `--apex` + MTP |
| Qwen4-35B-A3B | 34.96 GiB | about 38 GiB | **38.48 tok/s** mean / **57.34** edit (`57.53` peak), `33.73` long_ctx (`14/14` MD5) |

- **RAM:** the model is memory-mapped. If the file plus 1 GiB does not fit in the free RAM, `veltra` warns that it will page from disk (far slower); with less than 3 GiB to spare it warns that it is tight.
  In practice: 16 GB of total RAM is usually not enough for the 30B/35B models, 24 GB is workable and 32 GB comfortable. This is derived from the check, not measured on those machines; all benchmarks ran with 128 GB.
- **CPU:** x86-64 with AVX2 + FMA (a CPU without it stops with exit code 3). ARM NEON kernels are compile-checked only. Decode speed is limited by memory bandwidth, so dual-channel (or more) RAM matters more than the
  core count; the reference machine reads 37.23 GB/s (DDR4-2666). `veltra tune` measures yours.
- **OS:** Linux (primary, all benchmarks), Windows 10/11 (desktop app and `veltra.exe`, Dutch interface; the Qwen3.6 converter is untested on Windows, use WSL), macOS untested.
- **Disk for conversion:** see [docs/CONVERSION.md](docs/CONVERSION.md); Python 3 with `numpy`, `torch` (and `gguf` for Qwen3.6) for the MoE converters, nothing for dense Qwen3.

## What is new in `veltra_v5_lossless` (Qwen4-35B-A3B) & APEX v0.3

- **Qwen4-35B-A3B (`veltra_v5_lossless`):** **38.48 tok/s** single-stream mean (**4.39×** vs `llama.cpp` plain `8.77 tok/s`, **3.02×** vs `llama.cpp` MTP `n=3` `12.74 tok/s`, **1.90×** raw DDR4-2666 DRAM bandwidth `L=1` `20.2 tok/s`), **57.34 tok/s** median (`57.53` peak) on `code_cpp_edit`, **33.73 tok/s** on `long_ctx` (2,362 prompt tokens), and **14/14 bit-exact greedy MD5 parity**.
- **Qwen3.6-35B-A3B (`APEX v0.3`):** **44.74 tok/s** mean (`3.60×` vs `llama.cpp` `c212d25`) with lossless Native Top-8 routing (`--apex-exact --moe-k 8 + MTP`), and **52.16 tok/s** mean / **58.38** peak (`4.19×`) with `--apex` Top-5.

## Benchmarks (`de-1`: Ryzen 9 3900, DDR4-2666, CPU-Only)

All benchmarks below were measured on the same reference machine: **AMD Ryzen 9 3900** (Zen 2, 12c/24t, 64 MiB L3, AVX2+FMA), **128 GB DDR4-2666** (~31 GB/s practical Qwen4 decode bandwidth, ~34.5 GB/s peak read), CPU-only. Raw numbers and log provenance are tracked in [benchmarks/de1_results.json](benchmarks/de1_results.json) and plotted by [scripts/generate_charts.py](scripts/generate_charts.py).

---

### Faster Qwen4 prefill (opt-in)

`VELTRA_HC_FUSE_TILE=1` reads prompts about **8.5% faster** on Qwen4-35B-A3B, with bit-identical output (AVX2, measured with MTP off).

![Qwen4-35B prefill: 130.0 to 139.8 tok/s at 512 tokens, 132.1 to 143.3 at 2048 tokens](docs/charts/prefill_hc_fuse.svg)

Method and raw figures: [docs/BENCHMARKS.md](docs/BENCHMARKS.md#qwen4-prefill-veltra_hc_fuse_tile-27-december-2026).

### 1. Qwen4-35B-A3B (`veltra_v5_lossless`, 9 Threads, 14/14 Bit-Exact MD5)

*Methodology: 9 pinned physical threads, `temp=0`, `n_predict=128`, 3-rep median across 4 fixed prompts (`code_cpp_gen`, `chat_nl`, `chat_en`, `code_cpp_edit`) + 2-rep `long_ctx` (2,362 prompt tokens). `llama.cpp` (`03ab4fa`, 2026-12-10) ran `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`, 2 shards, `32.8 GiB`, `-t 9 -c 4096 --parallel 1 -ngl 0`). Veltra ran `q4_35b_qk.lbt` (`--apex --moe-k 5`) with the 37.31 MB L3-resident EAGLE-3 drafter (`v5_bigft`) + `VELTRA_Q4_TREE=1`.*

![Qwen4-35B-A3B vs llama.cpp on de-1](docs/charts/qwen4_de1_vs_llamacpp.png)

| Engine / Config | Mean (4 prompts) | `code_cpp_gen` | `chat_nl` | `chat_en` | `code_cpp_edit` | `long_ctx` | Speedup vs `llama.cpp` | Greedy MD5 Parity |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`llama.cpp` (`03ab4fa`, Plain)** | 8.77 | 8.81 | 8.73 | 8.71 | 8.81 | — | 1.00× | Baseline (`UD-Q4_K_M`) |
| **`llama.cpp` (`03ab4fa`, MTP `n=2`)** | 11.35 | 9.90 | 12.16 | 10.82 | 12.52 | — | 1.29× | — |
| **`llama.cpp` (`03ab4fa`, MTP `n=3`)** | 12.74 | 11.05 | 13.86 | 11.53 | 14.53 | — | 1.45× | — |
| **Veltra `L=1` Plain** (`no spec`) | 20.2 | — | — | — | — | — | 2.30× | — |
| **Veltra prior (`claude_v7`)** | 35.04 | 31.77 | 30.55 | 30.11 | 47.71 | 29.51 | 4.00× / 2.75× | **14/14 OK** |
| **Veltra `v5_lossless`** | **38.48** | **33.46** | **31.66** | **31.45** | **57.34** *(peak 57.53)* | **33.73** | **4.39×** vs plain / **3.02×** vs MTP-3 | **14/14 OK** |

*`veltra_v5_lossless` achieves `tau = 2.90` (`71.9 ms/cyc`, `u_exp = 455.0`) on the 4-prompt suite and `tau = 2.783` (`82.5 ms/cyc`, `u_exp = 446.8`) on `long_ctx`, delivering **1.90× raw DRAM bandwidth** (`38.48` vs `20.2 tok/s`) with **zero token drift**.*

#### Multi-Stream Continuous Batching (`--bench-hybrid-batch`, no speculative decoding)

![Qwen4-35B-A3B Multi-Stream Continuous Batching on de-1](docs/charts/qwen4_de1_batch_scaling.png)

| Concurrent Streams | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| **Aggregate Throughput (tok/s)** | 20.2 | 30.4 | 38.1 | **59.1** |
| **Scaling vs 1 Stream** | 1.00× | 1.50× | 1.89× | **2.93×** |

#### Key Architecture Upgrades (`veltra_v5_lossless`) & Reproducibility

- **37.31 MB L3-Resident EAGLE-3 (`v5_bigft`) + `Q4_TREE` Verifier:** Multi-step speculative drafting (`VELTRA_EAGLE3_STOP=0.55`, `VELTRA_EAGLE3_CUM=0.35`) paired with a tree-aware DeltaNet/PLE/Attention/QSA verifier (`VELTRA_Q4_TREE=1`, `VELTRA_Q4_TREE_KMAX=4`) and lazy DeltaNet rollback.
- **Parallel 2-Level `lm_head` Screening:** Multi-threaded `prep`/`thr`/`merge` screening (`VELTRA_SCREEN1_K1=4096`, `VELTRA_SCREEN1_K2=64`) with per-worker histograms.
- **Wide-Batch AVX2 Nibble Kernels & HCW Fusions:** Tile-outer `E > 8` (`nibble_body.h`), fused `quant_ts` (`binary_gemv.cpp`), batched `mtp_fc`, and `HCW_F1..F6` fusions (`hcf_inj`-first scheduling + parallel `hc_down` split-K) built with LTO + PGO.
- **What did *not* help on Zen 2 DDR4-2666:** Sub-4-bit `IQ2_XS`/`Q2_K` expert/dense requantization (`32.50 tok/s`, became compute-bound on Zen 2 AVX2 and dropped `tau`), relaxed logit-margin acceptance (regressed `long_ctx`), and MoE router-threshold pruning (regressed throughput).

<details>
<summary>Exact CLI flags & environment variables for Qwen4-35B-A3B (`veltra_v5_lossless`)</summary>

```sh
VELTRA_OUTL=5 VELTRA_DN_F16=1 VELTRA_DN_NT=0 VELTRA_MTP_MCOST_Q4=1 VELTRA_ADAPT_NGRAM=1 DG_WARM=1 \
VELTRA_PIN=0,1,2,3,4,5,6,7,8,9,10,11 VELTRA_PREFILL_THREADS=12 \
VELTRA_HCW_F1=1 VELTRA_HCW_F2=1 VELTRA_HCW_F3=1 VELTRA_HCW_F4=1 VELTRA_HCW_F5=1 VELTRA_HCW_F6=1 VELTRA_HCW_MIX=4 \
VELTRA_HCW_NOFILL=0 VELTRA_HCW_TS=0 VELTRA_HCW_LAZY=1 \
VELTRA_HYBRID_NG_FIRST=4 VELTRA_HYBRID_NG_MATCH=6 VELTRA_HYBRID_NG_EMA=0.5 \
VELTRA_HYBRID_KMAX=14 VELTRA_HYBRID_NG_MAX=14 VELTRA_HYBRID_NG_LONG_MATCH=8 VELTRA_HYBRID_NG_PRE=1 \
VELTRA_EAGLE3_STOP=0.55 VELTRA_EAGLE3_CUM=0.35 VELTRA_EAGLE_SCREEN=512 \
VELTRA_SCREEN1_K1=4096 VELTRA_SCREEN1_K2=64 \
VELTRA_MTP_SCREEN_V=16384 VELTRA_MTP_K1=512 VELTRA_MTP_K2=32 \
VELTRA_Q4_TREE=1 VELTRA_Q4_TREE_SH=0 VELTRA_Q4_TREE_AGREE_MODE=1 \
VELTRA_Q4_TREE_KMAX=4 VELTRA_Q4_TREE_FAST=0.65 \
VELTRA_Q4_TREE_RTH=0.40 VELTRA_Q4_TREE_CTH=0.43 VELTRA_Q4_TREE_SIBMIN=0.33 \
VELTRA_Q4_TREE_NG_MATCH=3 VELTRA_Q4_TREE_NG_REACH=0.0 \
./veltra-gen --model q4_35b_qk.lbt --threads 9 --temp 0 --ctx 16384 --apex --moe-k 5 --thinking 0 \
  --adaptive-draft --mtp 1 --mtp-k 1 --eagle3-draft qwen4_eagle3_v5_d_v32768_i2560.e3
```

</details>

#### EAGLE-3 Drafter Download (Qwen4-35B-A3B)

- **Repository:** [mrretslav/veltra-qwen4-35b-a3b-eagle3-v5](https://huggingface.co/mrretslav/veltra-qwen4-35b-a3b-eagle3-v5) (`37,314,690` bytes / `37.31 MB`, drafter only — base `Qwen4-35B-A3B` `.lbt`/`.vlt` required separately)
- **SHA-256:** `cd917009d2a56dd20f00fe7354782bb4a3ef0a67d64b10ac61263f7a8659ec3d`
- **Download & flag:**

```sh
curl -L -o qwen4_eagle3_v5_d_v32768_i2560.e3 \
  https://huggingface.co/mrretslav/veltra-qwen4-35b-a3b-eagle3-v5/resolve/main/qwen4_eagle3_v5_d_v32768_i2560.e3
# Pass to veltra-gen with:
--eagle3-draft qwen4_eagle3_v5_d_v32768_i2560.e3
```

---

### 2. Qwen3.6-35B-A3B (`11.44 GiB` GGUF vs. `11.90 GiB` `.vlt`, 12 Cores)

*Methodology: 12 physical cores pinned, 3-rep median, identical 16×512 `wiki.test.raw` half-window PPL (4,096 scored tokens).*

![Qwen3.6-35B-A3B vs llama.cpp on de-1](docs/charts/qwen36_de1_vs_llamacpp.png)

> **Real-task comparison:** On **162 real tasks with automatic checks** (same prompts, temperature 0), Veltra Native Top-8 + MTP was **2.99×** and Top-5 + MTP **3.38×** faster than `llama.cpp`, with equal pass rates (`154/162` and `153/162` vs `153/162`). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md#162-real-tasks-8-december-2026).

| Engine / Config | `pp512` (tok/s) | Decode AGY Mean / Peak | Speedup | REAL Chat Mean (`code / nl / en / edit`) | `wiki.test.raw` PPL (16×512) | Peak RSS | Token parity (same config, MTP on vs off) |
|---|---:|---:|---:|---|---:|---:|---|
| **`llama.cpp` (`c212d25`, top-8, no drafting)** | 98.24 | 12.44 (`tg128`) | 1.00× | — | **8.0049 ± 0.325** | 12.09 GB | Baseline |
| **`ik_llama.cpp` (`acb18b1`, `-t 12 -fa 1 -rtr 1 -fmoe 1`)** | 158.20 | 16.46 (`tg128`) | 1.32× | — | — | 12.25 GB | — |
| **Veltra Native Top-8 (`--mtp 0`)** | — | 18.74 | 1.51× | — | 8.7787 | — | Plain baseline |
| **Veltra Native Top-8 (`--apex-exact --moe-k 8` + MTP)** | 155.69 | **44.74** / 49.68 | **3.60×** | **35.74** (`38.51 / 29.94 / 35.20 / 39.31`) | 8.7787 | 8.66 GB | **6/6 identical** to `--mtp 0` |
| **Veltra `--apex --moe-k 6 (+MTP)`** | 176.57 | **48.08** / 54.32 | **3.86×** | **40.52** (`42.44 / 31.40 / 42.09 / 46.17`) | 9.5338 | 7.96 GB | **6/6 identical** to `--moe-k 6 --mtp 0` |
| **Veltra `--apex` Top-5 (`+MTP`)** | **188.07** | **52.16** / **58.38** *(live 59.28)* | **4.19×** | **39.55** (`40.28 / 31.90 / 37.65 / 48.38`) | 9.5453 | **7.47 GB** (`-38%`) | **6/6 identical** to `--apex --mtp 0` |

> **Transparency & File-Size / PPL Breakdown (`UD-Q2_K_XL.gguf` vs. `.lbt` / `.vlt`):**
> - **Routing parity:** `--apex` (top-5 experts) and `--apex --moe-k 6` (top-6 experts) reduce active routed experts below native top-8 and **are not lossless** relative to native top-8 (disclosed above via `wiki.test.raw` PPL). Only `--apex-exact --moe-k 8` matches native top-8 routing.
> - **Why `q36_35b_qk.lbt` (`11.90 GiB`) is `+0.46 GiB` larger than `UD-Q2_K_XL.gguf` (`11.44 GiB`):** `+436 MB` embedded MTP draft block + `+390 MB` `int8` embeddings and `lm_head`.
> - **Why Native Top-8 PPL is `8.7787` vs `llama.cpp` `8.0049`:** Verified 4×512 ablation confirms `VELTRA_DN_F16=1`, `int8` KV cache, and CREST add zero PPL penalty; the `+0.77` delta comes from converting non-expert dense projections (`attn` / `deltanet` / `shexp`) from `Q5_K`/`Q6_K`/`Q8_0` to 4-bit `.n4`.
> - **Why `--apex` Top-5 (`9.5453`) nearly matches `--moe-k 6` (`9.5338`, `+0.0115`):** `--apex` applies `rc3_nrm=6` (router weight renormalization over the top-6 probability mass), preserving output quality at top-5 expert bandwidth while saving ~500 MB RSS and gaining +8.5% AGY decode speed.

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
