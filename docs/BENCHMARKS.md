# Benchmarks

Qwen3-30B-A3B on one AMD Ryzen 9 3900 server, CPU only. The numbers in the README come from this page; the measurement files are in `benchmarks/results/`.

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
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode_speed_dark.png">
  <img alt="Decode speed at three prompt lengths for five engine settings" src="assets/decode_speed.png">
</picture>

### Improvement in percent
`(Veltra / other engine - 1) x 100`, computed from the raw measurements by `benchmarks/make_charts.py`; all values, including those against
ik_llama.cpp without `-rtr`, are in [benchmarks/results/improvements.json](../benchmarks/results/improvements.json). Each cell: 63 / 524 / 2088
prompt tokens.

| comparison | decode | prompt processing |
|---|---|---|
| default vs llama.cpp | +15.0% / +19.2% / +45.2% | +63.8% / +46.9% / +54.2% |
| default vs ik_llama.cpp `-rtr` (table values, two sessions) | +2.1% / +2.4% / +12.7% | -0.2% / +0.1% / +6.7% |
| default vs ik_llama.cpp `-rtr` (same session) | +1.6% / +2.8% / +11.6% | -2.2% / +1.3% / +6.2% |
| `--pareto-max` (beta) vs llama.cpp (changes answers) | +51.1% / +58.3% / +83.9% | +85.5% / +91.8% / +95.1% |
| `--pareto-max` (beta) vs ik_llama.cpp `-rtr` (changes answers, two sessions) | +34.2% / +36.0% / +42.8% | +13.0% / +30.7% / +35.0% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/improvement_percent_dark.png">
  <img alt="Speed difference in percent against llama.cpp and ik_llama.cpp -rtr" src="assets/improvement_percent.png">
</picture>

**In words.**
- Against ik_llama.cpp `-rtr`, the default mode is **roughly equal at short prompts** (a few percent, which is within run-to-run noise) and
  ahead at 2,088 tokens (decode about +12 to +13%, prompt processing about +6 to +7%). ik_llama.cpp without `-rtr` was marginally faster than
  `-rtr` at that length: against it the default is +12.4% decode and +5.6% prompt processing.
- The default mode was faster than llama.cpp at all three prompt lengths, in both decode and prompt processing, and used less memory.
- `--pareto-max` (beta) decoded 27-33% faster than the default **on this server**, at a
  [quality cost; other machines gave different results](EXPERIMENTS.md#pareto-mode-beta-research-preview).

### Prompt processing
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/prompt_processing_dark.png">
  <img alt="Prompt processing speed at three prompt lengths" src="assets/prompt_processing.png">
</picture>

### Quality next to speed
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/quality_vs_speed_dark.png">
  <img alt="Decode speed next to the score on 160 tasks" src="assets/quality_vs_speed.png">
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
  <source media="(prefers-color-scheme: dark)" srcset="assets/memory_and_footprint_dark.png">
  <img alt="Peak memory, binary size and model file size" src="assets/memory_and_footprint.png">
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
  charts can be rebuilt from the committed raw files (see the [model card](../MODEL_CARD.md)).
- GPU (CUDA) code exists but was not part of these measurements.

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
python benchmarks/make_apex_preview.py --results benchmarks/results --out docs/assets
```
The first command gives the same medians and peak RAM as the committed `benchmarks/results/raw/speed_*.json` and `rss_speed_*.txt`.
`make_apex_preview.py` reads the APEX figure from `benchmarks/results/apex_rc_preview.json`. The dense Pareto overview
(`make_charts.py --pareto-beta`) also needs `pareto_beta_laptop.json` and `gpu_offload_experimental.json`, which `reproduce.sh` does not produce.
