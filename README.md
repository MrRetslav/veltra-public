# Veltra

**A fast, zero-bloat C++20 inference engine built for Mixture-of-Experts models such as Qwen3-30B-A3B.** Memory-mapped `.vlt` weight files,
hand-written AVX2 / AVX-512 / NEON kernels (only x86 was benchmarked), speculative decoding, an OpenAI-compatible HTTP server and a native
Windows desktop app (the app's interface is in Dutch).
<!-- TODO: update once v0.3-vulkan-en is merged -->
The expert tensors reuse llama.cpp's K-quant formats; the kernels and the runtime that execute them are Veltra's own, with no external ML
framework ([third-party notices](THIRD_PARTY_NOTICES.md)).

Licence: Apache-2.0. **No model weights are included**; see the [model card](MODEL_CARD.md).

## Why Veltra
Standard mode on Qwen3-30B-A3B, CPU only, 8 threads, one server; the engines run different model files
([results](#measured-results), [limits](#limitations--methodology)).

- **Faster than llama.cpp:** +15.0% to +45.2% decode and +46.9% to +63.8% prompt processing (63 to 2,088 prompt tokens). Against
  ik_llama.cpp `-rtr`, decode at 2,088 tokens is roughly 12% faster (+11.6% in the same session, +12.7% across two sessions); at short prompts the
  two are roughly equal.
- **Smaller footprint:** 9.7 GiB peak RAM against 13.6 GiB (llama.cpp) and 12.2 GiB (ik_llama.cpp) in the speed run with default settings.
  The server binary with its own libraries is 2.9 MB, against 26.4 MB and 57.6 MB.
- **Open source by choice (Apache-2.0):** built by Valtres & Retslav and released openly with the raw benchmark logs, the reproduction scripts
  and the experiments that failed, so that local AI infrastructure can stay fast, verifiable and community-owned.

## Status
| part | status |
|---|---|
| **Standard mode** (the default, with n-gram speculation) | working; speed, quality and memory are measured below on one x86 server |
| x86 kernels, speculative decoding, OpenAI-compatible server | working; the ARM (NEON) kernels are only compile-checked |
| **Pareto mode** (`--pareto-max`) | **BETA, research preview:** optional, off by default, changes answers; [gains depend on hardware and model](#pareto-mode-beta-research-preview) |
| **APEX** (`--apex`, `--apex-exact`) | **release candidate (0.2.0):** optional, off by default; `--apex` changes answers, `--apex-exact` keeps the tokens of `--pareto-max`; [measured on one machine](#apex-release-candidate-020) |
| GPU offload | [experimental](#experimental-gpu-offload-not-part-of-this-release), not part of this release |

**All charts:** [APEX (release candidate)](#apex-release-candidate-020) · [Pareto mode (beta)](#pareto-mode-beta-research-preview) · [decode speed](#measured-results) ·
[difference in percent](#improvement-in-percent) · [prompt processing](#prompt-processing) · [quality next to speed](#quality-next-to-speed) ·
[memory and size](#memory-and-size) · [screened output head](#what-the-engine-does). Pareto is drawn hazy (translucent, dashed outline)
wherever it appears next to other settings.

## APEX: release candidate (0.2.0)
APEX is the speed release of the Veltra CPU engine for Qwen3-30B-A3B: two presets on top of `--pareto-max`. **This is a release candidate**:
the numbers come from one machine, and both presets are off by default. Details, flags and the drafter set-up: [docs/APEX.md](docs/APEX.md).

| preset | what it runs | output |
|---|---|---|
| `--apex-exact` | top-6 experts, EAGLE-3 drafts with a screened draft output layer, adaptive lookup chains, faster expert pipeline | the same greedy tokens as `--pareto-max` |
| `--apex` | as `--apex-exact`, plus top-5 experts (router weights of the top 6) and diff-tracking copy drafts | **changes answers**, like `--pareto-max` |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_preview_dark.png">
  <img alt="Decode speed of llama.cpp, Veltra, Pareto mode and the APEX presets on Qwen3-30B-A3B" src="docs/assets/apex_preview.png">
</picture>

**Speed table: the release-build measurement (9 prompts, 3 repetitions, same round) is still running and will be added here.**

- **`--apex` changes answers**, like Pareto mode: in an internal 160-task run it passed 148 tasks (`--pareto-max` 147 in the same run, on
  the research build; the release build was checked for identical tokens, not scored again).
- **`--apex-exact` is lossless only relative to `--pareto-max`**, which itself runs the top 6 of 8 experts and a screened output head.
- The drafter is a published EAGLE-3 head (MIT) that you convert once with `scripts/eagle_convert.py`; no weights ship with Veltra.
  Its draft vocabulary covers English and code better than Dutch, so the speed-up on Dutch text is smaller (see `nl_*` above).
- The APEX table uses its own model file (INT4 attention without calibration, [model card](MODEL_CARD.md)) and its own run; the comparison
  with the 0.1.0 table below, which used another export, is indicative.

### Running APEX on your own machine
- **Needs** an x86-64 CPU (AVX2 recommended), Windows 10/11 or Linux, about 14 GB of free RAM and 12 GB of disk for the model plus 93 MB
  for the drafter. APEX checks the free RAM before loading and stops with a message instead of paging the model from disk.
- **Threads and CPU features are chosen automatically:** the physical cores (only the performance cores on Intel hybrid CPUs), no core
  pinning; AVX-512, AVX2 or plain code is picked at run time, so one binary runs everywhere. `veltra-gen --apex-info` shows the choice.
- **Tuning is automatic:** the first greedy answer measures how long verify passes of 1..15 tokens take on your machine (about 1.5 s) and
  caches that timing table in the Veltra data folder. It is not a model calibration; `--apex-tune` measures again.
- **Speed depends on memory bandwidth** more than on the core count. **Laptop numbers are not measured yet.**

## Measured results
Qwen3-30B-A3B on an AMD Ryzen 9 3900 (Zen 2), CPU only, 8 threads, Ubuntu 24.04, 27 November 2026. llama.cpp is commit `c212d25`,
ik_llama.cpp `ff9b96b0`, both built natively with GCC 13.3 and run on Unsloth's `UD-Q2_K_XL` GGUF; Veltra runs its own `.vlt` file. Speeds
are medians; every prompt length was measured in two rounds of three repetitions per engine. Speeds are in tokens per second at prompts of
63 / 524 / 2088 tokens, 128 new tokens, greedy.

| engine | decode | prompt processing | 160-task score | peak RAM |
|---|---|---|---|---|
| Veltra, default | 19.5 / 18.6 / 17.3 | 93 / 97 / 88 | 145 (90.6%) | 9.7 GiB |
| Veltra, `--pareto-max` (beta) | 25.6 / 24.7 / 22.0 | 105 / 127 / 111 | 140 (87.5%) | 9.4 GiB |
| llama.cpp | 17.0 / 15.6 / 11.9 | 57 / 66 / 57 | **148 (92.5%)** | 13.6 GiB |
| ik_llama.cpp | 18.8 / 17.7 / 15.4 | 87 / 96 / 83 | **148 (92.5%)** | 12.2 GiB |
| ik_llama.cpp `-rtr` | 19.1 / 18.2 / 15.4 | 93 / 97 / 82 | not run | 12.2 GiB |

Veltra runs its own `.vlt` file and scored 145 of 160 tasks against 148 for llama.cpp and ik_llama.cpp
([Limitations & Methodology](#limitations--methodology)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/decode_speed_dark.png">
  <img alt="Decode speed at three prompt lengths for five engine settings" src="docs/assets/decode_speed.png">
</picture>

### Improvement in percent
`(Veltra / other engine - 1) x 100`, computed from the raw measurements by `benchmarks/make_charts.py`; all values, including those against
ik_llama.cpp without `-rtr`, are in [benchmarks/results/improvements.json](benchmarks/results/improvements.json). Each cell: 63 / 524 / 2088
prompt tokens.

| comparison | decode | prompt processing |
|---|---|---|
| default vs llama.cpp | +15.0% / +19.2% / +45.2% | +63.8% / +46.9% / +54.2% |
| default vs ik_llama.cpp `-rtr` (table values, two sessions) | +2.1% / +2.4% / +12.7% | -0.2% / +0.1% / +6.7% |
| default vs ik_llama.cpp `-rtr` (same session) | +1.6% / +2.8% / +11.6% | -2.2% / +1.3% / +6.2% |
| `--pareto-max` (beta) vs llama.cpp (changes answers) | +51.1% / +58.3% / +83.9% | +85.5% / +91.8% / +95.1% |
| `--pareto-max` (beta) vs ik_llama.cpp `-rtr` (changes answers, two sessions) | +34.2% / +36.0% / +42.8% | +13.0% / +30.7% / +35.0% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/improvement_percent_dark.png">
  <img alt="Speed difference in percent against llama.cpp and ik_llama.cpp -rtr" src="docs/assets/improvement_percent.png">
</picture>

**In words.**
- Against ik_llama.cpp `-rtr`, the default mode is **roughly equal at short prompts** (a few percent, which is within run-to-run noise) and
  ahead at 2,088 tokens (decode about +12 to +13%, prompt processing about +6 to +7%). ik_llama.cpp without `-rtr` was marginally faster than
  `-rtr` at that length: against it the default is +12.4% decode and +5.6% prompt processing.
- The default mode was faster than llama.cpp at all three prompt lengths, in both decode and prompt processing, and used less memory.
- `--pareto-max` (beta) decoded 27-33% faster than the default **on this server**, at a
  [quality cost; other machines gave different results](#pareto-mode-beta-research-preview).

### Prompt processing
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/prompt_processing_dark.png">
  <img alt="Prompt processing speed at three prompt lengths" src="docs/assets/prompt_processing.png">
</picture>

### Quality next to speed
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quality_vs_speed_dark.png">
  <img alt="Decode speed next to the score on 160 tasks" src="docs/assets/quality_vs_speed.png">
</picture>

| score by category (of 40) | math | Python code | JSON / tool calls | long prompts |
|---|---|---|---|---|
| Veltra, default | 39 | 36 | 36 | 34 |
| Veltra, `--pareto-max` (beta) | 39 | 34 | 32 | 35 |
| llama.cpp | 40 | 36 | 35 | 37 |
| ik_llama.cpp | 40 | 35 | 35 | 38 |

**160 tasks are too few to rank the expert settings.** With the same file, all 8 experts scored 145, `--moe-k 6` 139 and `--moe-k 5` 146,
although `--moe-k 5` moves the output much further from the full model (held-out KL 0.085 against 0.035, same most likely token in 88.9%
against 92.9% of positions). Treat differences of a few tasks with caution; the p-values do not correct for the number of comparisons.

### Memory and size
| | Veltra | llama.cpp | ik_llama.cpp |
|---|---|---|---|
| peak RAM, speed run (default settings) | 9.7 GiB | 13.6 GiB | 12.2 GiB |
| peak RAM, 160-task run (default settings) | 11.1 GiB | 20.1 GiB | 19.8 GiB |
| server binary plus its own libraries | 2.9 MB | 26.4 MB | 57.6 MB |
| model file used here | 11.96 GB | 11.79 GB | 11.79 GB |

Over the 160 tasks llama.cpp and ik_llama.cpp grew because llama-server keeps a prompt cache in memory by default (limit 8 GiB);
`--cache-ram 0` turns it off, which was not measured here.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/memory_and_footprint_dark.png">
  <img alt="Peak memory, binary size and model file size" src="docs/assets/memory_and_footprint.png">
</picture>

Raw runs, including every model answer: `benchmarks/results/raw/`. Summaries: `benchmarks/results/battle_3way.json` and
`benchmarks/results/pareto_sweep.json`.

## Limitations & Methodology
- **Quality:** llama.cpp and ik_llama.cpp passed 148 of the 160 tasks, Veltra 145 by default and 140 with `--pareto-max` (beta). For the default
  the gap cannot be told apart from chance (exact sign test p = 0.45 and 0.51). For `--pareto-max` it is statistically significant (p = 0.008
  against llama.cpp, p = 0.02 against ik_llama.cpp).
- **The model files differ, and part of the speed difference comes from the file, not the kernels.** Veltra takes the expert weights over from the
  GGUF. The rest differs: the GGUF keeps attention in 4 to 6 bits (Q4_K, Q5_K, Q6_K), the output head in 6 bits and the embedding in 4 bits;
  Veltra's file has 3-bit `q` and (in 42 of 48 layers) `o`, 4-bit for the other attention matrices, and an 8-bit embedding and head. Veltra
  therefore reads less attention data per token. The GGUF's higher-precision attention is a likely reason for its higher score (not isolated by
  a test).
- **One shared machine** that was running other work (load average about 8-14). No second or idle machine was measured; repeat it on yours
  before you rely on it.
- **Two sessions.** In the table and the bar charts, the Veltra and llama.cpp numbers come from one benchmark session and the ik_llama.cpp
  numbers from a second one on the same machine, which had its own interleaved Veltra default run
  ([same-session comparison](#improvement-in-percent)).
- **The 160-task set is small.** It compares settings; it is not a general intelligence benchmark.
- **Not exactly reproducible yet.** The measured model file is not published and there is no one-command rebuild of it; the summaries and
  charts can be rebuilt from the committed raw files (see the [model card](MODEL_CARD.md)).
- GPU (CUDA) code exists but was not part of these measurements.

## Pareto mode: BETA research preview
> **BETA — research preview; gains depend on hardware and model.** `--pareto-max` is optional, **off by default** and still being
> researched. It **changes answers**. Standard mode does not depend on it.

It is a preset of four flags that do less work per token or per pass: `--moe-k 6 --screen-head 2 --prefill-chunk 512 --lookup-n 8` (flags
you give yourself win). What each one does is described under [What the engine does](#what-the-engine-does).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pareto_beta_dark.png">
  <img alt="BETA research preview of --pareto-max: speed on the test server next to the 160-task quality cost, and the decode change on other hardware and models, drawn hazy; shaded ranges span measured values only" src="docs/assets/pareto_beta.png">
</picture>

### Speed gain and quality cost together
Qwen3-30B-A3B on the test server described under [Measured results](#measured-results). Decode tok/s at 63 / 524 / 2088 prompt tokens.

| | standard mode | `--pareto-max` (beta) | llama.cpp |
|---|---|---|---|
| decode | 19.5 / 18.6 / 17.3 | 25.6 / 24.7 / 22.0 (**+31.4% / +32.8% / +26.7%** against standard) | 17.0 / 15.6 / 11.9 |
| tasks passed of 160 | 145 | **140: 5 fewer than standard, 8 fewer than llama.cpp** | 148 |
| answer text identical to standard mode | reference | 85 of 160 | not compared |

- Against its own standard mode the loss of 5 tasks cannot be told apart from chance on this set (1 task passed only with Pareto, 6 only
  without; exact sign test p = 0.125). That does not show that there is no loss. Against llama.cpp (p = 0.008) and ik_llama.cpp (p = 0.02)
  it is statistically significant.
- By category, standard to Pareto: JSON / tool calls 36 to 32, Python code 36 to 34, math 39 to 39, long prompts 34 to 35.
- **Another model, a related combination.** On Qwen3.6-35B-A3B, `--mtp --moe-k 6` (native speculative decoding plus expert skipping; this
  is **not** the `--pareto-max` preset) scored **136/160 against 146/160** for standard mode: a statistically significant loss (13 tasks
  lost, 3 won, p = 0.02), mostly JSON. The two flags were not measured separately, and its speed was not measured under the benchmark
  protocol.

### Other hardware and models
Change in decode speed of `--pareto-max` against standard mode **on the same machine and model**. These rows use different methods and are
not comparable with each other.

| model and machine | decode change | how much evidence |
|---|---|---|
| Qwen3-30B-A3B (MoE), Ryzen 9 3900 server, CPU | +31.4% / +32.8% / +26.7% (63 / 524 / 2088 tokens) | 2 rounds of 3 repetitions; the rounds gave +24.8% to +33.8% |
| Qwen3-1.7B (dense), Ryzen 7 7435HS laptop, CPU | +24.7% / +18.0% (context 0 / 2000) | external tester, 1 run |
| the same laptop, RTX 4050 offload (experimental) | **0.0% / -0.5%** (context 0 / 2000) | external tester, 1 run |
| Qwen3-1.7B (dense), Core i7-1185G7 laptop, CPU | +135.6% / +6.3% / **-21.1%** (67 / 532 / 2092 tokens, means of 2 rounds) | **too noisy for a gain estimate**: single rounds gave -47.9% to +141.9% |

- A dense model has no experts to skip, so on Qwen3-1.7B only other parts of the preset can have had an effect; they were not measured one
  by one. Qwen3-1.7B with `--pareto-max` was not scored on the 160 tasks. On the i7 laptop both settings gave the same answer text in all
  6 pairs, which is not a quality test.
- On the i7 laptop the two rounds of the same setting differed by up to 2.2x. Load and power state were not controlled, and it ran a
  Windows development build, not a release package. Data:
  [benchmarks/results/pareto_beta_laptop.json](benchmarks/results/pareto_beta_laptop.json).
- **Not measured:** an MoE model with `--pareto-max` on any other machine than the test server, any ARM machine, and an idle machine.
- Measure standard mode against `--pareto-max` on your own hardware and model, and check the answers, before you rely on it.

## What the engine does
Only techniques that are in this source tree. Where a speed or quality effect was measured separately it is given; the others show up only
in the combined results above.

**Weights and kernels**
- **llama.cpp K-quant experts, taken over losslessly.** The expert tensors of a `UD-Q2_K_XL` GGUF (Q2_K / Q3_K / Q4_K) are rearranged into
  streams of 4 rows that are read directly from the memory-mapped file, with Veltra's own kernel; no llama.cpp code runs. The weight values
  are unchanged (the exporter's `--verify` option compares a random sample of tensors exactly with the `gguf-py` dequantiser). Activations are
  quantised differently, so this does not mean the output equals llama.cpp's. [docs/qk_format.md](docs/qk_format.md)
- **3-bit attention (`.i3`).** 3-bit weights with a scale and minimum per 128, quantised with GPTQ: 3.25 bits per weight in all, against 4.25
  for the 4-bit layout it replaces. It is lossy, and it is one reason why the model files differ. [docs/i3_format.md](docs/i3_format.md)
- **Int8 output head and embeddings**, per row scales.
- **Batch-independent MoE decoding.** A token's expert results do not depend on which other tokens are in the same pass; the self-tests and
  `tests/ci_checks.sh` compare batched and token-by-token results bit for bit on small synthetic models.

**Speculative decoding (on by default)**
- Drafts are looked up from earlier text (n-gram prompt lookup) and checked in one batched pass; with greedy decoding, only what the model
  itself would have produced is accepted. `--lookup-n N` allows longer lookups. It can only help text that repeats earlier text: with
  `--lookup-n 4` all 160 answers were identical to the default, and the whole run took 1780 s against 1787 s, so there was no measurable gain
  on this task set. A pass of 4 tokens costs 2.42 passes of 1 token on this model, so drafts have to be right often to pay off.

**Doing less work per token** (research options; the screened head, expert skipping and larger prompt batches are off by default. The
[beta preset `--pareto-max`](#pareto-mode-beta-research-preview) is `--moe-k 6 --screen-head 2 --prefill-chunk 512 --lookup-n 8`)
- **`--screen-head 2`:** a 2-bit copy of the output head scores the whole vocabulary first; the rows that can still win are then scored
  exactly from the int8 head. The margin is probabilistic: there is no proof that it picks the same token as the full head for every input.
  Greedy requests only. In a separate probe the head went from 9.62 ms per token (full) to 5.24 ms (4-bit screen) and 3.38 ms (2-bit screen).
  Inside the `--pareto-max` preset, the 2-bit and 4-bit screens gave identical answers on all 160 tasks (this compares the two screens with
  each other, not with the full head), and the 2-bit version decoded 4.8% / 5.1% / 5.6% faster at the three prompt lengths, with no clear
  gain in prompt processing.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/output_head_dark.png">
    <img alt="Time in the output head and decode speed with and without screening" src="docs/assets/output_head.png">
  </picture>

- **`--prefill-chunk N`:** the prompt is processed in larger batches (default 64 tokens). Floating-point results can differ with the batch
  size, so tokens can differ after a while. Its effect was not benchmarked on its own in the published data.
- **`--moe-k N`:** run only the N most probable of the 8 routed experts. **It changes the output**; see the table below.

#### `--moe-k N` measured
900 held-out positions, compared with all 8 experts.

| experts | KL divergence | same most likely token | 160-task score |
|---|---|---|---|
| 8 (default) | 0 (reference) | reference | 145 |
| `--moe-k 7` | 0.0132 | 95.67% | not run |
| `--moe-k 6` | 0.0350 | 92.89% | 139 |
| `--moe-k 5` | 0.0849 | 88.89% | 146 |

## What did not work
Tried on this model and dropped, most of them against a rule written down before the run. Numbers and conditions:
[docs/LBT50_LOG.md](docs/LBT50_LOG.md), [docs/LBT50_MATH.md](docs/LBT50_MATH.md).

| idea | outcome |
|---|---|
| Shared basis for the expert matrices | activation-weighted error 0.138 while reading 1.25x the bytes, against 0.062 for plain 2-bit (layer 12) |
| Low-rank attention | worse than 3-bit in the middle layers, marginal in the last ones |
| Certified skipping of weight blocks | only 0.2-4.5% of the blocks skippable at 10% error |
| A different expert count per layer | further from the full model than the same count everywhere, at equal work |
| Reusing the previous token (delta computation) | consecutive hidden states differ by about as much as their own size |
| "Shadow" experts (tail experts keep part of their neurons) | at 5.48 expert reads KL 0.0383, against 0.0350 for `--moe-k 6` (6.00 reads): the gate was not passed |
| Learned codebooks with fewer bits than the current weights | clearly higher output error (layer 12, one weight matrix: 0.067 at 2.25 bits against 0.040 at 2.625) |
| One-bit estimator for the output head | not built: the narrow error band missed 1 of 500, the safe band has a heavy tail |
| EAGLE-3 draft head | not built: even ignoring the cost of drafting, the estimated best case was 1.13x on code, 1.24x on JSON and 0.52x on Dutch text |
| Thread pinning, software prefetch | no gain above the noise |
| Zeroing small activations (`--teal-sparsity`) | no speed: 33% zeros left only 0.017% of the 32-column weight blocks entirely zero |
| A table-lookup kernel for 2-bit weights | fewer cycles in cache (1.49 against 3.05 per 32 weights), no gain with 8 threads limited by memory |

## Experimental: GPU offload (not part of this release)
**Not part of this release and not comparable with the numbers above.** Measured by an external tester on a Linux laptop (AMD Ryzen 7 7435HS
and NVIDIA RTX 4050 Laptop 6 GB) with Qwen3-1.7B, a dense model: a plain cuBLAS offload of the output head and attention projections,
**one repetition**, power profile unknown, and not repeated by us. **CPU `--pareto-max` (beta) was the fastest setting.** Decode tok/s:

| setting | context 0 | context 2000 |
|---|---|---|
| CPU, default | 39.2 | 36.1 |
| **CPU, `--pareto-max`** | **48.9** | **42.6** |
| GPU, output head only | 45.9 | 37.7 |
| GPU, default | 43.6 | 37.6 |
| GPU, `--pareto-max` | 43.6 | 37.4 |

The GPU gave the same most likely token as the CPU at 111 of 112 positions; greedy text differed from token 14 on. Data:
[benchmarks/results/gpu_offload_experimental.json](benchmarks/results/gpu_offload_experimental.json).

## Build
```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target veltra-server veltra-gen veltra-selftest
build/veltra-selftest        # every kernel path against the scalar reference
```
Windows desktop app: [docs/WINDOWS_BUILD.md](docs/WINDOWS_BUILD.md) (MinGW + CMake, target `veltra`), or cross-compile on Linux with
`bash tests/build_win_mingw.sh .`

## Run
```sh
build/veltra-server --model model.vlt --port 8099 --threads 8
curl http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"Hello"}]}'
```
Chat page: `http://127.0.0.1:8099/chat`. The server listens on the loopback address unless you tell it otherwise.

APEX (Qwen3-30B-A3B, needs the converted EAGLE-3 drafter next to the model, see [docs/APEX.md](docs/APEX.md)):
```sh
python scripts/eagle_convert.py eagle3-qwen3-30b-a3b models/qwen3-30b-a3b.egl      # once; downloads are in docs/APEX.md
build/veltra-server --model models/qwen3-30b-a3b.vlt --port 8099 --apex-exact      # same tokens as --pareto-max, faster
build/veltra-server --model models/qwen3-30b-a3b.vlt --port 8099 --apex            # fastest, changes answers
build/veltra-gen --apex-info                                                       # threads, CPU features, free RAM APEX would use
```

### Speed options
| flag | effect | output |
|---|---|---|
| (default) | n-gram speculation | greedy output of the model file |
| `--screen-head 2` | screened output head, then exact re-ranking | no proof of equality for every input |
| `--lookup-n N` | longer n-gram lookup; for repetitive text | with `--lookup-n 4` all 160 eval answers were identical to the default |
| `--moe-k N` | use only the N most probable experts | **changes the output** |
| `--prefill-chunk N` | larger prompt batches | tokens can differ |
| `--pareto-max` | **BETA**, off by default: preset of the four flags above | **changes the output**, see [Pareto mode](#pareto-mode-beta-research-preview) |
| `--apex-exact` | `--pareto-max` plus EAGLE-3 drafts and the APEX engine features ([APEX](#apex-release-candidate-020)) | the same greedy tokens as `--pareto-max` |
| `--apex` | as `--apex-exact` with top-5 experts and copy drafts; the fastest setting | **changes the output** |
| `--teal-sparsity`, `--shadow-full` | experiments that did not give speed | quality changes, no speed gain |

## Model files
`.vlt`: 64-byte header, JSON metadata, tensor table, 64-byte-aligned tensors ([docs/INTERFACES.md](docs/INTERFACES.md),
[docs/qk_format.md](docs/qk_format.md), [docs/i3_format.md](docs/i3_format.md)). Writers are in `python/`. Dense models can be downloaded from
their original publishers inside the app.

## Reproduce the numbers
```sh
VELTRA_BIN=build/veltra-server VELTRA_MODEL=model.vlt \
GGUF=Qwen3-30B-A3B-Instruct-2507-UD-Q2_K_XL.gguf LLAMA_BIN=/path/to/llama-server IK_BIN=/path/to/ik/llama-server \
bash benchmarks/reproduce.sh all
# put your own machine and versions into a copy of the manifest, then:
python benchmarks/assemble.py --raw benchmarks/results/mine --manifest benchmarks/results/manifest.json --out benchmarks/results/mine
python benchmarks/make_charts.py --results benchmarks/results/mine --out benchmarks/results/mine    # needs matplotlib
```
For ik_llama.cpp `-rtr`, run `speed` again with `IK_FLAGS=-rtr` into a second folder, then copy its `speed_ikllama.json` and
`rss_speed_ikllama.txt` into the first one as `speed_ikllama_rtr.json` and `rss_speed_ikllama_rtr.txt`. The code tasks run
model-written Python in a sandbox (`systemd-run` or `bwrap`); without a working sandbox the evaluator refuses to run them.

To rebuild the published summaries and charts from the committed raw files:
```sh
# per-round speed files -> merged medians (the order matters: the second folder wins, so Veltra comes from the first session)
python benchmarks/merge_speed.py --out build/merged benchmarks/results/raw/ik2/speed benchmarks/results/raw/speed
python benchmarks/assemble.py --raw benchmarks/results/raw --manifest benchmarks/results/manifest.json --out benchmarks/results
python benchmarks/make_charts.py --results benchmarks/results --out docs/assets
```
The first command gives the same medians and peak RAM as the committed `benchmarks/results/raw/speed_*.json` and `rss_speed_*.txt`.
The Pareto beta chart also reads two recorded measurements that `reproduce.sh` does not produce (`pareto_beta_laptop.json` and
`gpu_offload_experimental.json`); without them `make_charts.py` skips that chart.

## Roadmap
Directions we are working on, without dates. **None of this is part of the current release**, and none of the numbers above include it.

- **Vulkan GPU acceleration.** The goal is real GPU compute and VRAM tiering on Windows and Linux, so that AMD cards (such as the RX 7900 XT)
  and NVIDIA cards can accelerate `.vlt` inference without heavy vendor SDKs. Where it stands: an early Windows offload in development has been
  tested only on an Intel integrated GPU, where it was slower than the CPU. It has not been run on AMD or NVIDIA hardware, and VRAM tiering is
  not built.
- **Memory tiering and MoE models of about 120B.** The idea (working name `Strata`) is to combine hot experts in VRAM, system RAM and NVMe
  streaming, to run larger sparse MoE models locally within a tight memory budget. This is at the research stage: no model of that size has
  been run with Veltra.
- **Multi-token execution and agentic workflows.** Wider multi-token verification and MTP paths, and reliable tool calling for local coding and
  agent harnesses. Quality has to be shown along with speed: in our test, `--mtp` combined with `--moe-k 6` on Qwen3.6
  [lost quality](#speed-gain-and-quality-cost-together).

## Research notes
50 tok/s with this 30B model was an internal target for a desktop DDR4 machine. It was not reached: memory bandwidth caps decoding, and
standard mode reads about 1.4 GB of weights per token (about 1.24 GB with the screened output head, the starting figure in the research log).

What was tried to make it faster, including everything that failed: [docs/LBT50_LOG.md](docs/LBT50_LOG.md),
[docs/LBT50_MATH.md](docs/LBT50_MATH.md), [docs/VELTRA_APEX_V2_SPEC.md](docs/VELTRA_APEX_V2_SPEC.md).

## Environment variables
Every tuning or debug variable is read as `VELTRA_<NAME>` first and `LB_<NAME>` second. Binaries were once called `lb_server`, `lb_gen` and
`lb_selftest`; Linux builds create those names as links. Older `.lbt` model files load unchanged.
