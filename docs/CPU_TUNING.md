# CPU tuning

Decoding a large Mixture-of-Experts model on a CPU is limited mostly by memory bandwidth, not by arithmetic. Using more threads than the
memory system can feed does not make it faster and can make it slower. `veltra tune` measures this machine once, stores the result in
[config.json](CONFIG.md) and `veltra run` / `veltra serve` apply it. Nothing here needs to be done by hand; this page explains what the tuner does
and how to override it.

```sh
veltra tune             # scan, measure, write config.json
veltra tune --no-save   # same, print only
veltra tune --json      # the profile as JSON on stdout (the report goes to stderr)
```

`veltra setup` runs the same step as its first stage.

## What is detected

| item | how | used for |
|---|---|---|
| CPU name, ISA | CPUID; x86-64 needs AVX2 + FMA, ARM needs NEON | kernel choice; an unsupported CPU stops with exit code 3 |
| Physical vs. logical cores | Linux: `/sys/devices/system/cpu/cpuN/topology`; Windows: `GetLogicalProcessorInformationEx` | one compute thread per physical core; SMT siblings are left out |
| P-cores vs. E-cores (hybrid Intel/ARM) | Linux: `/sys/devices/cpu_core`, `cpu_capacity`, max frequency; Windows: `EfficiencyClass` | compute threads are pinned to the fast cores only |
| L3 size and number of L3 instances | sysfs cache info / Windows cache relations | benchmark buffer size; pin order |
| NUMA nodes | sysfs `node` / Windows NUMA relations | reported; see "Limits" below |
| RAM total and available | `/proc/meminfo` (`MemAvailable`) / Windows | prompt-cache size, model-fit warning |
| Transparent huge pages | `/sys/kernel/mm/transparent_hugepage/enabled` (Linux) | reported only; see below |

The pin order spreads compute threads round-robin over the L3 instances. On chiplet CPUs (for example Ryzen with several CCX/CCD), a few
threads then reach more memory bandwidth than the same number of threads inside one chiplet. This ordering comes from the code
(`engine/cpu_topology.h`); it is not a separately measured claim.

## The bandwidth sweep

`veltra tune` reads a buffer of at least 256 MiB (at least four times the L3, at most 1 GiB and at most 1/8 of the available RAM) with
P/2, P, physical and logical threads (P = performance cores), three passes each, and keeps the best pass. The sweep has a budget of 8 seconds and
stops early when it is used up; on the reference machine it takes a few seconds.

The tuner then picks the **smallest thread count whose bandwidth is at least 95% of the best** measured count (`membw::pick_threads`), capped at the number of
performance cores. Example from the reference machine (Ryzen 9 3900, 12 cores, DDR4-2666):

```
Bandwidth 6 threads 31.5 GB/s  |  12 threads 28.9 GB/s  |  24 threads 24.6 GB/s
Tuned     6 compute threads (+ workers up to 12 for prefill), pinning to the performance cores, prompt cache 2048 MiB
```

If fewer compute threads are chosen than there are performance cores, the remaining cores still join prefill (`VELTRA_PREFILL_THREADS`), because prefill is
compute-bound and benefits from all cores.

Run the tuner on an idle machine. The sweep is a short measurement and background load shifts it: two runs on a busy server gave a 6-thread
and a 12-thread choice for the same CPU, because the curves were within the noise of each other. If the result looks odd, run `veltra tune` again.
Prefer the tuned value over guessing, but `--threads N` always wins (below).

## What is stored and applied

| setting | value from the tuner | applied as |
|---|---|---|
| compute threads | bandwidth-based pick | `--threads N` |
| prefill workers | all performance cores when fewer compute threads were picked | `VELTRA_PREFILL_THREADS` |
| pinning | performance cores, SMT siblings left out; `"off"` when the topology is unknown | `VELTRA_PIN=<cpu list>` |
| prompt cache | 10% of free RAM, clamped to 256..2048 MiB, further capped at launch by the free RAM left after the model | `--prefix-cache-mb` |
| `moe_k`, `mtp` | never set by the tuner; stay at the engine/mode default unless edited by hand | `--moe-k`, `--mtp` |

Everything you pass on the command line wins over config.json (`--threads`, `--moe-k`, `--mtp`, `--prefix-cache-mb`, and the environment variables
`VELTRA_THREADS`, `VELTRA_PIN`, `VELTRA_PREFILL_THREADS`). `--no-pin` leaves the compute threads unpinned. `veltra run --verbose` prints the final command line
and says which values came from config.json.

When the CPU, core count or RAM size differs from the fingerprint stored in config.json (a different machine, or a copied file), the stored tuning is
**ignored** and `veltra` prints a notice; run `veltra tune` (or `veltra run --reconfigure`, which tunes first) to measure again.

## Model-aware defaults

`veltra run` / `veltra serve` read the model file header (not the weights) and add defaults the model supports:

| model facts | default added | note |
|---|---|---|
| hybrid DeltaNet + MoE with a native MTP block, Qwen3.6-35B-A3B (arch `qwen3`) | `--mtp 1 --mtp-k 6 --adaptive-draft`, `VELTRA_ADAPT_NGRAM=0` | MTP drafts do not change the generated tokens; `--mtp 0` turns them off and nothing is added; `--adaptive-draft 0` gives fixed draft lengths |
| the same, in exact mode (`--apex-exact`) | `--moe-k 8`, **no** `--adaptive-draft` (it was 5% slower in this mode) | `--apex-exact` alone keeps the top-6 experts of `--pareto-max`; native top-8 routing is the measured lossless setting. `--moe-k 6` gives the faster top-6 setting |
| the same with arch `qwen4` (Qwen4-35B-A3B) | `--mtp 1 --mtp-k 1 --adaptive-draft`, `VELTRA_OUTL=5`, `VELTRA_ADAPT_NGRAM=1`, `VELTRA_MTP_MCOST_Q4=1` | `VELTRA_OUTL=5` is the sparse outlier residual (it keeps quality; 6 does not, `VELTRA_OUTL=0` turns it off even with `--mtp 0`); no `--moe-k` default is added |
| any other model | none | |

An explicit `--mtp`, `--mtp-k`, `--adaptive-draft`, `--apex-turbo` or `--moe-k` is never overridden, and neither is an environment variable that is already set (`VELTRA_*` or the old `LB_*` name).

### RAM fit check

Before the server starts, the file size is compared with the available RAM:

- model + 1 GiB larger than the available RAM: **warning, will page.** The model is memory-mapped, so it still starts, but whatever does not fit is read from disk while
  generating, which is far slower.
- model + 3 GiB larger than the available RAM: **tight.** It fits, but little is left for the KV cache and the prompt cache.

This is a conservative check based on the file size. The resident set measured during the benchmarks was lower than the file size
(7.47 to 8.66 GB for the 11.9 GiB Qwen3.6 file on a 128 GB machine), but that was measured with plenty of free RAM and says nothing about a
16 GB machine.

## Huge pages

`veltra tune` prints the transparent-huge-page mode (`always`, `madvise` or `never`). The engine does **not** need huge pages and the tuner does not change
any system setting. There is one opt-in experiment: `LB_ANON_HUGE=1` copies the model file into anonymous memory that can use transparent huge pages. It uses RAM equal to the
file size on top of the page cache, so it is only sensible when the whole file fits twice, and it was not part of the benchmark runs in this
repository. Leave it unset unless you are measuring it yourself.

## Overriding by hand

| goal | how |
|---|---|
| fixed thread count | `veltra run --threads 8` or `VELTRA_THREADS=8` |
| no pinning | `veltra run --no-pin` or set `"pin": "off"` in config.json |
| custom pin list | `VELTRA_PIN=0,2,4,6,8,10` (the tuner's pin list is then not used) |
| smaller prompt cache | `--prefix-cache-mb 512` |
| tune again | `veltra tune`, or `veltra run --reconfigure` |
| forget the tuning | delete config.json (see [CONFIG.md](CONFIG.md)); the engine defaults apply |

## Limits

- Measured on one machine (Ryzen 9 3900, 12 cores, DDR4-2666, 128 GB). The tuner's choices on other CPUs follow the rules above and the unit tests
  (`veltra-selftest`), but have not been compared against a brute-force thread scan on other hardware.
- Multi-socket and multi-NUMA machines are detected and reported, but the code has no per-NUMA-node placement; threads are only spread over the L3 instances.
- ARM (NEON) kernels are compile-checked only.
- The tuner optimizes decode bandwidth. It does not choose a model, a quantization or an expert count for you.

## Faster Qwen4 prefill (opt-in)

Set `VELTRA_HC_FUSE_TILE=1` to read long prompts about 8.5% faster on Qwen4-35B-A3B with identical output. AVX2 only, at most 1024 tokens per forward, and it falls back to the normal path when there are too many threads for the matrix shape (more than 32 on this model). `VELTRA_HC_TILE_SUB` (4 to 32, default 16) sets the tile size. See [BENCHMARKS.md](BENCHMARKS.md#qwen4-prefill-veltra_hc_fuse_tile-27-december-2026).
