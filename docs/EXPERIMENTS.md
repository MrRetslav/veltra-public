# Experiments

Optional modes and ideas that are not part of the default engine: Pareto mode (beta), GPU offload (experimental) and what did not work.

## Pareto mode: BETA research preview
> **BETA — research preview; gains depend on hardware and model.** `--pareto-max` is optional, **off by default** and still being
> researched. It **changes answers**. Standard mode does not depend on it.

It is a preset of four flags that do less work per token or per pass: `--moe-k 6 --screen-head 2 --prefill-chunk 512 --lookup-n 8` (flags
you give yourself win). What each one does is described under [What the engine does](ENGINE.md#what-the-engine-does).

### Speed gain and quality cost together
Qwen3-30B-A3B on the test server described under [Measured results](BENCHMARKS.md#measured-results). Decode tok/s at 63 / 524 / 2088 prompt tokens.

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
  [benchmarks/results/pareto_beta_laptop.json](../benchmarks/results/pareto_beta_laptop.json).
- **Not measured:** an MoE model with `--pareto-max` on any other machine than the test server, any ARM machine, and an idle machine.
- Measure standard mode against `--pareto-max` on your own hardware and model, and check the answers, before you rely on it.

## What did not work
Tried on this model and dropped, most of them against a rule written down before the run. Numbers and conditions:
[docs/LBT50_LOG.md](LBT50_LOG.md), [docs/LBT50_MATH.md](LBT50_MATH.md).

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
[benchmarks/results/gpu_offload_experimental.json](../benchmarks/results/gpu_offload_experimental.json).
