# Changelog

## 0.2.0: APEX (release candidate)

**New: APEX presets for Qwen3-30B-A3B** ([docs/APEX.md](docs/APEX.md)).
- `--apex`: the fastest measured setting.  **Changes answers**, like
  `--pareto-max`: top 5 instead of 8 routed experts per token (kept experts use the router weights of the top 6), EAGLE-3 drafts with a
  screened draft output layer, diff-tracking copy drafts. Internal quality run: 148 of 160 tasks (`--pareto-max`: 147).
- `--apex-exact`: lossless speed-up of `--pareto-max`: the same greedy tokens, faster through EAGLE-3 drafts.
- `--apex-eagle FILE`, `--apex-tune`, `--apex-dtc 0|1`, `veltra-gen --apex-info`.
- EAGLE-3 drafter: `scripts/eagle_convert.py` converts the published MIT-licensed head (pinned revision). No drafter weights are shipped.

**Engine**
- Expert pipeline without a barrier between gate/up and down projections (FLOW), padded thread-pool control words, batched router passes in
  verify passes, a pre-scaled Q2_K kernel (bit-identical; new self-test), adaptive prompt-lookup chains with one shared screened head scan
  per verify pass.
- Per-machine verify-cost timing table: measured on the first greedy answer (about 1.5 s), cached in the data folder, updated while
  running; built-in fallback. It is a timing table, not a model calibration.
- Hybrid DeltaNet models: a rejected speculative draft now rolls the recurrent state back in one pass (read the committed buffer, write the new one)
  instead of copying the whole state first. Identical output (checked on greedy `--mtp 1` answers and in the self-test); about 5% faster on Qwen3.6-35B-A3B with `--apex --mtp 1`.
- Prompt processing of hybrid DeltaNet + MoE models (Qwen3.6-35B-A3B) about 60% faster (68 -> 109 tok/s on a 3,054-token prompt, 8 threads, Ryzen 9 3900): head-level
  column split of the delta rule, weight-stationary IQ kernels, larger expert-grouping chunks, shared activation quantisation. Logits are bit-identical
  (checked on six texts and a 3,054-token prompt); `VELTRA_DN_COLS`, `VELTRA_IQ_WST`, `VELTRA_MOE_CHUNK`, `VELTRA_IQ_SHAREQ` switch the parts off.
- Prompt cache for hybrid DeltaNet models: a request that extends the previous prompt of its conversation reads only the new tokens (about 10x less
  prefill per agent step on Qwen3.6-35B-A3B, identical answers; `VELTRA_PREFIX_CACHE=0` turns it off, see docs/ENGINE.md).
- APEX thread default: physical cores, performance cores only on Intel hybrid CPUs, no pinning; `--threads` wins.
- Free-RAM check before an APEX model is loaded (`VELTRA_APEX_MEMCHECK=0` skips it).
- Runtime ISA dispatch also in the drafter: CPUs without AVX2 fall back to plain code instead of stopping.
- Windows: `scripts/zig*.cmd` wrappers for the zig toolchain file; the core library links `ws2_32`, `shell32` and `psapi`.

**Not included** (research code that stayed out of the release): profilers and per-pass traces, the KL probe, bench modes, bulk
verification of long copy drafts, verify-pass expert caps, union-aware routing, hot draft-head blocks, a sparse drafter MLP, splice and
target gates, an expected-value stop rule.

**Known limits**
- Measured on one desktop only (Ryzen 9 3900, DDR4, 8 threads); laptop and ARM numbers are not measured.
- The CPU fallback without AVX2 is compiled and reviewed, but was not run on such a CPU.
- The 160-task quality figure comes from the research build; the release build was checked for identical tokens, not re-scored.

## 0.1.0
First public release: CPU engine, OpenAI-compatible server, Windows desktop app, `--pareto-max` (beta).
