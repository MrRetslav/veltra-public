# Not in this repository yet

Results and features from the development (R&D) build that are **not** in this source tree. Nothing on this page can be reproduced with this repository today; the
documentation only describes what runs here. A feature moves off this list when its source is merged here and its numbers are re-measured on this tree.

Reference machine of all R&D numbers: AMD Ryzen 9 3900, DDR4-2666, 37.23 GB/s measured read bandwidth, CPU only.

## Qwen4-35B-A3B

Issue [#5](https://github.com/MrRetslav/veltra-public/issues/5) asks how to run it. Today: you cannot with this repository. `veltra convert` rejects `model_type: qwen4` (exit code 5) and the engine
does not load the R&D file (architecture `qwen4`).

| what | R&D result | missing here |
|---|---|---|
| `adaptive-draft` v2 + `VELTRA_ADAPT_NGRAM=1` | 32.32 tok/s average / 45.03 peak, 28.77 tok/s chat; 4/4 MD5 parity | the `qwen4` architecture, the adaptive draft controller, `VELTRA_ADAPT_NGRAM` |
| `--moe-k 4` | 29.45 tok/s chat; perplexity +0.3735 over 10.0535 (this setting changes answers) | the `qwen4` architecture |
| older numbers in the README (32.88 tok/s single-stream, 67.7 / 74.9 tok/s 16-stream) | measured on the R&D build | `VELTRA_OUTL` (sparse outlier residuals), batched f16 DeltaNet for this model, the architecture |

R&D command line of the 32.32 tok/s result (for reference only; `VELTRA_OUTL`, `VELTRA_MTP_MCOST_Q4`, `VELTRA_ADAPT_NGRAM` and `--adaptive-draft` do not exist in this tree, the rest does):

```sh
VELTRA_OUTL=5 VELTRA_DN_F16=1 VELTRA_DN_NT=0 VELTRA_MTP_MCOST_Q4=1 VELTRA_ADAPT_NGRAM=1 DG_WARM=1 \
  veltra-server --threads 9 --apex --mtp 1 --mtp-k 1 --thinking 0 --adaptive-draft ...
```

"MD5 parity" in the R&D reports compares the output of the same configuration with and without drafting. It is not parity with native top-8 routing.

## Qwen3.6-35B-A3B: `--adaptive-draft` v2

| config | decode, average / peak | real-task chat | notes |
|---|---:|---:|---|
| R&D `--adaptive-draft` v2 | 52.50 / 60.21 tok/s (AGY prompts) | 38.13 average, 32.93 chat | 3.0% fewer expert loads; 10/10 MD5 parity against the same configuration without drafting |
| native top-8 (R&D run, same session) | 44.11 / 48.92 tok/s | 36.41 | not the top-8 row of the README (44.74 / 49.68): different run |

Not in this tree: the `--adaptive-draft` flag. Needed before this can be claimed publicly: port it, measure again on this tree, and state the reference for the parity claim.

## Smaller items

| item | state in the R&D build | state here |
|---|---|---|
| `VELTRA_OUTL=5` sparse outlier residuals | +11% at T=16 (R&D), used for Qwen4 | no source match in `engine/` |
| `VELTRA_MTP_MCOST_Q4=1` | used in the Qwen4 runs | not present (only `MTP_MCOST_HYB` exists) |
| `NIB_MULTI=16` fused nibble MoE, `IQ3_IDX=2`, `QPAD` | listed under "Key engine upgrades" in the 0.3.0 notes | **no source match for these names in `engine/`**; see the correction in the CHANGELOG |
| 42.44 MB L3-resident EAGLE-3 drafter (0.90 ms/token) | experimental | not present; the Qwen3.6 path uses the native MTP block |
| 3-bit B3D weights | perplexity +0.52, experimental | not present |
| `lm_head` pruning | experimental | only the existing `--head-vocab` / `--head-vocab-file` (vocabulary restriction) |
| SwiGLU sparse slicing | experimental | not present (`--teal-sparsity` is a different, existing option) |

## Tooling gaps found while writing the docs

| item | detail |
|---|---|
| ready-made `.vlt` downloads | the catalog has no published URL for Qwen3-30B-A3B or Qwen3.6-35B-A3B; users convert (about 67 GiB download for Qwen3.6) |
| `veltra convert` on native Windows for Qwen3.6 | the POSIX-only `resource` import is now optional (logging only); the converter itself has not been run on Windows |
| `docs/qwen36_lbt_contract.md`, `docs/qwen3_moe_export.md` | referenced from the converter docstrings, not in this repository |
| terminal chat | `veltra run` opens the browser chat; there is no terminal REPL |
| full-conversion timings | only a 1-layer Qwen3.6 conversion was run for the documentation (33 s, 1.2 GiB peak RSS); the full run and the 30B conversion were not re-timed |
| auto-tuner | picks threads, pinning and prompt cache only; no per-NUMA placement, `moe_k` and `mtp` stay manual |
