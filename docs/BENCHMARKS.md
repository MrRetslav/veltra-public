# Benchmarks

All numbers come from one machine, an AMD Ryzen 9 3900 (Zen 2, 12 cores / 24 threads, 64 MiB L3, AVX2), 128 GB DDR4-2666, CPU only. The measurement files are in
`benchmarks/results/`. Percentages and ratios are relative to a baseline on the same machine; absolute tokens per second depend on the CPU and the memory bandwidth.

## How to read the numbers

| label | meaning |
|---|---|
| **Stable** | the flags used exist in this source tree (`veltra`, `veltra-server`); the file is a `.vlt` built by `veltra convert` or by the scripts in `python/` |
| **R&D** | measured on a development build whose code is not in this repository. Listed in [TODO_PORT_TO_PUBLIC.md](../TODO_PORT_TO_PUBLIC.md), never mixed into the tables below |
| **lossless** | always *relative to something*: "same tokens as the same configuration without MTP/drafting" is what the parity checks test. It does **not** mean "same answers as the original model" and it does not hold between different expert counts (`--apex` top-5 and `--moe-k 6` change answers compared with native top-8) |
| **real tasks** | prompts with an automatic pass/fail check (below), as opposed to throughput prompts |

## Qwen3.6-35B-A3B (stable)

Throughput, from the README table (3 repetitions, median; `llama.cpp` `c212d25`, UD-Q2_K_XL GGUF 11.44 GiB; Veltra `.vlt` 11.90 GiB). llama.cpp ran **without** speculative drafting.

| engine / config | `pp512` tok/s | decode tok/s (mean / peak) | speed-up | `wiki.test.raw` PPL (16x512) | peak RSS | parity of the Veltra row |
|---|---:|---:|---:|---:|---:|---|
| llama.cpp, top-8 | 98.24 | 12.44 (`tg128`) | 1.00x | 8.0049 | 12.09 GB | baseline |
| Veltra native top-8 (`--apex-exact --moe-k 8 --mtp 1 --mtp-k 6`) | 155.69 | 44.74 / 49.68 | 3.60x | 8.7787 | 8.66 GB | 6/6 identical to the same config with `--mtp 0` |
| Veltra `--apex --moe-k 6` + MTP | 176.57 | 48.08 / 54.32 | 3.86x | 9.5338 | 7.96 GB | 6/6 identical to `--moe-k 6 --mtp 0`; **changes answers vs top-8** |
| Veltra `--apex` (top-5) + MTP | 188.07 | 52.16 / 58.38 | 4.19x | 9.5453 | 7.47 GB | 6/6 identical to `--apex --mtp 0`; **changes answers vs top-8** |

These rows were measured for the 0.3.0 release and have not been re-measured on the current tree (the engine and kernels are unchanged since that release; the `veltra` command, one missing converter module and the documentation changed).
The perplexity gap of the native top-8 row to llama.cpp (+0.77) comes from converting the non-expert tensors (attention, DeltaNet, shared expert) to 4-bit; the routed experts are copied from the GGUF
unchanged ([CONVERSION.md](CONVERSION.md)).

### 162 real tasks (8 December 2026)

Why this exists: the throughput table compares a `tg128` run of llama.cpp with Veltra on different prompts, which flatters the ratio. The real-task test sends the **same 162 prompts** to each server
(temperature 0, thinking off, same chat template, same prompt token counts) and checks every answer automatically: 30 code (run against asserts in a sandbox), 40 math, 30 knowledge, 20 Dutch, 15
format, 12 SQL (result compared with a reference query) and 15 long-context tasks. Harness and the saved summary: [benchmarks/tasktest/](../benchmarks/tasktest/).

| config | tasks passed | output tok/s (all tasks) | speed-up | median tok/s per task |
|---|---:|---:|---:|---:|
| llama.cpp top-8, no drafting | 153 / 162 | 10.77 | 1.00x | 11.42 |
| Veltra top-8 + MTP (`--apex-exact --moe-k 8`) | 154 / 162 | 32.21 | **2.99x** | 35.33 |
| Veltra top-5 + MTP (`--apex`) | 153 / 162 | 36.36 | **3.38x** | 39.02 |

"Output tok/s" is generated tokens divided by wall time of the request, so it includes prefill; it is lower than the decode-only numbers above. Passed tasks per category (llama.cpp / top-8 / top-5):

| category | tasks | llama.cpp | Veltra top-8 | Veltra top-5 |
|---|---:|---:|---:|---:|
| code | 30 | 29 | 30 | 28 |
| math | 40 | 37 | 36 | 37 |
| knowledge | 30 | 29 | 30 | 30 |
| Dutch | 20 | 18 | 18 | 17 |
| format | 15 | 13 | 13 | 15 |
| SQL | 12 | 12 | 12 | 11 |
| long context | 15 | 15 | 15 | 15 |

What this does and does not show:

- Quality is equal within what 162 tasks can resolve. The paired differences (llama.cpp only / Veltra only: 1 / 2, 4 / 4, 4 / 3 tasks) give an exact sign-test p of 1.0 in every comparison. The pass rate
  is about 94%, which is close to the ceiling of this task set, so small quality differences would not be visible; harder tasks would be needed to see them. 5 tasks fail in all three
  configurations; they were not investigated (task or checker problems are possible).
- The fair real-task speed-up is about **3.0x** for the native top-8 setting and about 3.4x for top-5, not the 4.2x of the throughput table.
- One run per configuration, one machine, a synthetic task set written for this test. Only 23 of the 162 answers are identical between llama.cpp and Veltra top-8 (different numerics make
  different greedy paths), so "same pass rate" is a statement about task success, not about identical text.
- Setup: one server at a time, cores 0-11, context 16384. Veltra: `VELTRA_PIN=0-11 VELTRA_DN_F16=1 VELTRA_DN_NT=0 veltra-server --threads 12 --thinking 0 --mtp 1 --mtp-k 6` plus `--apex-exact --moe-k 8`
  or `--apex`. llama.cpp: `llama-server -t 12 -ngl 0 --jinja --parallel 1 --reasoning-budget 0` on the GGUF, no speculative decoding. All of these flags exist in this tree, but the Veltra
  binary of this run came from the development checkout (`exp_night_open`), **not from a build of this repository**; it has not been re-run on one.
- The run is reproducible: `python3 benchmarks/tasktest/run.py --selftest` checks the task set against reference solutions; `run.py NAME PORT` runs it against a server on `PORT`;
  `report.py` prints the table above. Linux and root are needed for the code sandbox (`unshare`, `setpriv`).

## Re-measured on this tree: Qwen4, `--adaptive-draft` (9 December 2026)

Binary built from this repository (`feat/qwen4-adaptive-draft`), `taskset -c 0-11`, `VELTRA_PIN=0-11 VELTRA_DN_F16=1 VELTRA_DN_NT=0`, 4 chat prompts x 192 tokens, greedy, one run per row, the box otherwise idle but
not benchmark-quiet (other servers resident). Small sample: differences under a few percent are noise. The reference of every MD5 check is the same configuration without drafting (`--mtp 0`).

| model / config | mean tok/s | greedy MD5 vs `--mtp 0` |
|---|---:|---|
| Qwen4 `--apex --mtp 0` (`VELTRA_OUTL=5`, 9 threads) | 19.98 | reference |
| Qwen4 `--mtp 1 --mtp-k 1` | 27.19 | 4/4 identical |
| Qwen4 `--mtp 1 --mtp-k 1 --adaptive-draft` | 27.37 | 4/4 identical |
| Qwen4 same + `VELTRA_ADAPT_NGRAM=1` | 27.71 | 4/4 identical |
| Qwen3.6 `--apex-exact --moe-k 8 --mtp 0` (12 threads) | 22.52 | reference |
| Qwen3.6 `--mtp 1 --mtp-k 6` | 39.27 / 38.56 / 38.38 (3 runs) | 4/4 identical |
| Qwen3.6 `--mtp-k 6 --adaptive-draft` (`ADAPT_NGRAM=0`) | 36.23 / 36.47 / 36.99 (3 runs) | 4/4 identical |
| Qwen3.6 `--mtp-k 6 --adaptive-draft` + `ADAPT_NGRAM=1` | 33.44 | 4/4 identical |

What this says: all drafting variants reproduce the non-drafting output exactly. On Qwen3.6 in exact (top-8) mode `--adaptive-draft` was about 5% **slower** than fixed `--mtp-k 6` on these prompts, and the
n-gram extension is slower still, which matches the R&D finding that `ADAPT_NGRAM=1` is a Qwen4 setting. On Qwen4 adaptive drafting is not distinguishable from plain MTP here. The absolute numbers are lower than the
tables above (short prompts, shared box); compare rows within this table only. In `--apex` (top-5) mode on Qwen3.6, four alternating runs (same prompts, `--mtp-k 6`) gave fixed 37.93 (first run, cold page cache) / 42.67 and `--adaptive-draft` 42.08 / 42.34 tok/s, all with identical greedy output:
no measurable difference, which is why `veltra run` adds `--adaptive-draft` there. In exact top-8 mode, where it was about 5% slower, `veltra run` does not add it (you can still pass `--adaptive-draft`).

## Qwen4 prefill: `VELTRA_HC_FUSE_TILE` (27 December 2026)

Opt-in. The hyper-connection block (norm, down, SiLU, up, mix) runs as one parallel region over 16 tokens at a time (`VELTRA_HC_TILE_SUB`) instead of separate passes over the whole chunk, so the data stays in cache.

![prefill chart](charts/prefill_hc_fuse.svg)

| prompt | default (tok/s) | flag on (tok/s) | gain |
|---|---:|---:|---:|
| 512 tokens | 130.0 | 139.8 | +8.4% |
| 2048 tokens | 132.1 | 143.3 | +8.5% |

Ryzen 9 3900, DDR4-2666, 12 threads, Release build, `--apex --moe-k 5 --mtp 0`. Speeds are medians of 7 rounds with the two modes interleaved; the gain is the median of the per-round ratios (range +4.4% to +13.0%). The host was shared (load 9 to 13).

Output is bit-identical: prefill logits at 512, 2048 and 2361 tokens match, decode MD5 is 14/14 in both modes, and the in-engine check (`VELTRA_HCW_VERIFY=1`) reported 0 mismatches over 324 calls.

Not measured here: prefill with MTP on (an earlier R&D build gained less, about 4%), AVX-512 (the option does nothing there), Windows, and other CPUs. Qwen3.6 has no hyper-connections, so it is unaffected.

## R&D results (not re-measured on this tree)

Qwen4 throughput (single-stream and batched), `--moe-k 4`, 3-bit weights and other experiments are tracked in [TODO_PORT_TO_PUBLIC.md](../TODO_PORT_TO_PUBLIC.md) with their numbers, labelled as R&D.
They are not part of any table above this section.

## Qwen3-30B-A3B (APEX v0.2)

Qwen3-30B-A3B on one AMD Ryzen 9 3900 server, CPU only. The numbers in the README come from this page.

### Measured results
Qwen3-30B-A3B on an AMD Ryzen 9 3900 (Zen 2), CPU only, 8 threads, Ubuntu 24.04, 27 November 2026. llama.cpp is commit `c212d25`,
ik_llama.cpp `ff9b96b0`, both built natively with GCC 13.3 and run on Unsloth's `UD-Q2_K_XL` GGUF; Veltra runs its own `.vlt` file. Speeds
are medians; every prompt length was measured in two rounds of three repetitions per engine. Speeds are in tokens per second at prompts of
63 / 524 / 2088 tokens, 128 new tokens, greedy.

| engine | decode | prompt processing | 160-task score | peak RAM |
|---|---|---|---|---|
| Veltra, default | 19.5 / 18.6 / 17.3 | 93 / 97 / 88 | 145 (90.6%) | 9.7 GiB |
| Veltra, `--pareto-max` (beta) | 25.6 / 24.7 / 22.0 | 105 / 127 / 111 | 140 (87.5%) | 9.4 GiB |
| Veltra, `--apex` (release candidate, changes answers) | 34.5 / 31.0 / 26.6 | 130 / 150 / 127 | 148 (internal run) | 9.4 GiB |
| llama.cpp | 17.0 / 15.6 / 11.9 | 57 / 66 / 57 | **148 (92.5%)** | 13.6 GiB |
| ik_llama.cpp | 18.8 / 17.7 / 15.4 | 87 / 96 / 83 | **148 (92.5%)** | 12.2 GiB |

Veltra runs its own `.vlt` file and scored 145 of 160 tasks against 148 for llama.cpp and ik_llama.cpp
([Limitations & Methodology](#limitations--methodology)).

The `--apex` row was measured on 2 December 2026 with the same harness (`benchmarks/harness`, 3 repetitions, 8 threads, greedy), after the other rows, at a
machine load of 4-9 (the other rows: 8-14), with the public model file `q30b_qk.lbt` (12.04 GB) and the EAGLE-3 drafter; the other Veltra rows ran a different
file. Veltra default on that same file, run before and after `--apex` in the same session, gave 20.2 / 19.7 / 18.0 tok/s decode and 100 / 105 / 92 tok/s prompt
processing, so `--apex` is +71% / +58% / +48% in decode and +30% / +44% / +38% in prompt processing against it. The raw files, including those control runs, are in
[benchmarks/results/raw/apex_rc/](../benchmarks/results/raw/apex_rc/). The score of 148 is an internal run; its per-task file is not part of this repository.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode_speed_dark.png">
  <img alt="Decode speed at three prompt lengths for five engine settings" src="assets/decode_speed.png">
</picture>

### APEX in more detail
Two charts from committed raw files (`benchmarks/results/raw/apex_rc/`), drawn by `benchmarks/make_apex_charts.py`.

**By kind of task** (Qwen3-30B-A3B, `yard.json`): nine prompts (code, math, JSON, English, Dutch; short, 500 and 2000-token prompts), 1-2 repetitions each,
all settings run back to back on the same machine in one session on one model file. `--apex` is **+18% to +87%** faster than Veltra default (median of the
nine prompts +53%), `--apex-exact` +14% to +65%. The gain is largest where the text is predictable (code, math, JSON), smallest on short Dutch text. The
highest speed seen was 41 tok/s (code, short prompt). With 1-2 repetitions per prompt the single bars are indicative; the ordering between kinds of task is
consistent, the exact percentages are not precise.

**Qwen3.6-35B-A3B** (`qwen36_35b_flags.json`): plain decoding 15.7 tok/s (median of four prompts); `--mtp 1` (exact) +34% to +58%; `--apex --mtp 1`
+94% to +127%, about 2x. One repetition per prompt; the plain and APEX rounds ran four minutes apart on the shared test server.

Percentages are relative to a baseline on the same machine; absolute tokens per second depend on the CPU and the memory bandwidth, so expect different
numbers on other hardware (a faster memory system helps the bandwidth-bound baseline as well).

### Improvement in percent
`(Veltra / other engine - 1) x 100`, computed from the raw measurements by `benchmarks/make_charts.py`; all values are in
[benchmarks/results/improvements.json](../benchmarks/results/improvements.json). Each cell: 63 / 524 / 2088 prompt tokens.

| comparison | decode | prompt processing |
|---|---|---|
| default vs llama.cpp | +15.0% / +19.2% / +45.2% | +63.8% / +46.9% / +54.2% |
| default vs ik_llama.cpp (table values, two sessions) | +3.7% / +5.0% / +12.4% | +6.4% / +0.6% / +5.6% |
| default vs ik_llama.cpp (same session) | +3.2% / +5.4% / +11.3% | +4.3% / +1.9% / +5.1% |
| `--pareto-max` (beta) vs llama.cpp (changes answers) | +51.1% / +58.3% / +83.9% | +85.5% / +91.8% / +95.1% |
| `--pareto-max` (beta) vs ik_llama.cpp (changes answers, two sessions) | +36.3% / +39.4% / +42.4% | +20.6% / +31.4% / +33.7% |
| `--apex` vs llama.cpp (changes answers, different sessions and file) | +103.7% / +98.3% / +122.7% | +129.9% / +127.6% / +122.1% |
| `--apex` vs ik_llama.cpp (changes answers, different sessions and file) | +83.7% / +74.7% / +72.4% | +49.4% / +55.9% / +52.2% |
| `--apex` vs Veltra default (changes answers, same session and file) | +70.8% / +57.7% / +47.7% | +29.5% / +43.9% / +37.8% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/improvement_percent_dark.png">
  <img alt="Speed difference in percent against llama.cpp and ik_llama.cpp" src="assets/improvement_percent.png">
</picture>

**In words.**
- Against ik_llama.cpp, the default mode is **roughly equal at short prompts** (a few percent, which is within run-to-run noise) and
  ahead at 2,088 tokens (decode about +11 to +12%, prompt processing about +5%).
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
The code tasks run
model-written Python in a sandbox (`systemd-run` or `bwrap`); without a working sandbox the evaluator refuses to run them.

To rebuild the published summaries and charts from the committed raw files:
```sh
# per-round speed files -> merged medians (the order matters: the second folder wins, so Veltra comes from the first session)
python benchmarks/merge_speed.py --out build/merged benchmarks/results/raw/ik2/speed benchmarks/results/raw/speed
python benchmarks/assemble.py --raw benchmarks/results/raw --manifest benchmarks/results/manifest.json --out benchmarks/results
python benchmarks/make_charts.py --results benchmarks/results --out docs/assets
python benchmarks/make_apex_preview.py --results benchmarks/results --out docs/assets
python benchmarks/make_apex_charts.py --results benchmarks/results --out docs/assets
```
The first command gives the same medians and peak RAM as the committed `benchmarks/results/raw/speed_*.json` and `rss_speed_*.txt`.
The `--apex` entry is part of the manifest (`raw/speed_apex.json`, `raw/rss_speed_apex.txt`). The dense Pareto overview
(`make_charts.py --pareto-beta`) also needs `pareto_beta_laptop.json` and `gpu_offload_experimental.json`, which `reproduce.sh` does not produce.
