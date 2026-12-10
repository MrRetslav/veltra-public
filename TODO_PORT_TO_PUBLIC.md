# Not in this repository yet

Results and features from the development (R&D) build that are **not** (or not yet re-measured) in this source tree. The documentation only describes what runs here.
A feature moves off this list when its source is merged here and its numbers are re-measured on this tree.

Reference machine of all R&D numbers: AMD Ryzen 9 3900, DDR4-2666, 37.23 GB/s measured read bandwidth, CPU only.

## Ported (issue [#5](https://github.com/MrRetslav/veltra-public/issues/5))

| item | where |
|---|---|
| `qwen4` architecture (loader, forward pass, 4-stream gated residual, PLE n-gram table, sparse attention, MTP block) and its converter | `engine/`, `python/export_qwen4_stream.py`, `veltra convert` (`model_type qwen4_moe`), [docs/qwen4_35b_contract.md](docs/qwen4_35b_contract.md); engine verified against PyTorch goldens on a tiny model (`veltra-qwen4-parity`) |
| `VELTRA_OUTL=c` sparse outlier residual (`5` is what Qwen4 uses) | `engine/nibble_body.h`, `lbt_model.cpp`; also `QPAD` (default on), opt-in compile-time `IQ3_IDX` |
| `--adaptive-draft` v2, `VELTRA_ADAPT_NGRAM`, `VELTRA_ADAPT_*` knobs, `VELTRA_MTP_MCOST_Q4`, `--profile-drafter` | `engine/speculative.cpp`, `server.cpp` |
| model-aware defaults for Qwen3.6 and Qwen4 | [docs/CPU_TUNING.md](docs/CPU_TUNING.md) |
| continuous batching for hybrid models (`--batch-sched N`, default off), bit-exact decode speed-ups, batched f16 DeltaNet state | `engine/`; needed by the Qwen4 numbers below |

The R&D numbers below were produced by the code that is now ported, but they were **not** re-measured on this tree unless [docs/BENCHMARKS.md](docs/BENCHMARKS.md) says so. They stay labelled R&D.

## R&D numbers still to re-measure on this tree

| what | R&D result | note |
|---|---|---|
| Qwen4 `--adaptive-draft` v2 + `VELTRA_ADAPT_NGRAM=1` | 32.32 tok/s average / 45.03 peak, 28.77 tok/s chat; 4/4 MD5 parity | parity is against the same configuration without drafting, not against native top-8 routing |
| Qwen4 `--moe-k 4` | 29.45 tok/s chat; perplexity +0.3735 over 10.0535 | this setting changes answers |
| Qwen4 single-stream and batched decode (README) | 32.88 tok/s T=1; 67.7 live / 74.9 offline at 16 streams | `OUTL=5`, f16 DeltaNet, batch-aware non-temporal stores |
| Qwen3.6 `--adaptive-draft` v2 | 52.50 / 60.21 tok/s (AGY prompts) vs 52.13 without it; real-task chat 38.13 vs 38.77 | roughly neutral in speed; the measured effect is 3.0% fewer expert loads. `VELTRA_ADAPT_NGRAM=1` was slower on Qwen3.6, a +7.8% win on Qwen4 |

R&D command line of the Qwen4 32.32 tok/s result:

```sh
VELTRA_OUTL=5 VELTRA_DN_F16=1 VELTRA_DN_NT=0 VELTRA_MTP_MCOST_Q4=1 VELTRA_ADAPT_NGRAM=1 DG_WARM=1 \
  veltra-server --threads 9 --apex --mtp 1 --mtp-k 1 --thinking 0 --adaptive-draft ...
```

## Experimental items, deliberately not ported

| item | state in the R&D build | state here |
|---|---|---|
| 42.44 MB L3-resident EAGLE-3 drafter (0.90 ms/token) | experimental | not present; the Qwen3.6 and Qwen4 paths use the native MTP block |
| 3-bit B3D weights | perplexity +0.52, experimental | not present |
| `lm_head` pruning | experimental | only the existing `--head-vocab` / `--head-vocab-file` (vocabulary restriction) |
| SwiGLU sparse slicing | experimental | not present (`--teal-sparsity` is a different, existing option) |
| `NIB_MULTI=16` fused nibble MoE | named in the 0.3.0 notes | exists only in a development branch of the Qwen3.6 kernels, not ported |
| diagnostic probes (activation dump, `NIB_BITS`, `NIB3_SCOPE`, `NIBHC`, `HEADPROF`) | R&D tooling | not ported |

## Tooling gaps

| item | detail |
|---|---|
| ready-made `.vlt` downloads | the catalog has no published URL for Qwen3-30B-A3B, Qwen3.6-35B-A3B or Qwen4-35B-A3B; users convert (about 67 GiB download for Qwen3.6, about 75 GiB for Qwen4) |
| full Qwen4 conversion | the converter was ported; a 1-layer run is byte-identical to the development build's file, but the full 35B conversion (layers 1-39, MTP block, PLE table, time, peak memory) was not run for this release |
| `veltra convert` on native Windows for Qwen3.6 / Qwen4 | the POSIX-only `resource` import is optional (logging only); the Qwen4 converter also builds a C++ helper and loads libc; neither has been run on Windows |
| terminal chat | `veltra run` opens the browser chat; there is no terminal REPL |
| full-conversion timings | only a 1-layer Qwen3.6 conversion was run for the documentation (33 s, 1.2 GiB peak RSS) |
| auto-tuner | picks threads, pinning and prompt cache only; no per-NUMA placement, `moe_k` and `mtp` stay manual |
| real-task benchmark on this tree | the 162-task comparison in docs/BENCHMARKS.md used a development-checkout binary; it has not been re-run on a build of this repository |
