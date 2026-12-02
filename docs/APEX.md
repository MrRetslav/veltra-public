# APEX (release candidate)

APEX is the speed release of the Veltra CPU engine (0.2.0) for Qwen3-30B-A3B. It adds two presets on top of `--pareto-max`:

| preset | what it runs | output |
|---|---|---|
| `--apex-exact` | top-6 experts, EAGLE-3 drafts with a screened draft output layer, adaptive lookup chains, faster expert pipeline | **the same greedy tokens as `--pareto-max`** (drafts are only proposals; every token comes from the verify pass) |
| `--apex` | as `--apex-exact`, plus top-5 experts with the router weights of the top 6 and diff-tracking copy drafts | **changes answers**, like `--pareto-max`; 148 of 160 internal tasks |

`--pareto-max` itself changes answers against the default mode (top-6 instead of 8 experts and a screened output head), so
`--apex-exact` is lossless *relative to `--pareto-max`*, not relative to the default mode.

## Quick start
```sh
# 1. the drafter: convert the published EAGLE-3 head (MIT) once; no drafter weights ship with Veltra
pip install numpy torch safetensors huggingface_hub
huggingface-cli download lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex \
    --revision d1ac703a537d2b8a5b748d4f5f8ca7e97efe9214 --local-dir eagle3-qwen3-30b-a3b
python scripts/eagle_convert.py eagle3-qwen3-30b-a3b models/qwen3-30b-a3b.egl   # same name as the model file, .egl
# 2. run
build/veltra-server --model models/qwen3-30b-a3b.vlt --apex          # fastest, changes answers
build/veltra-server --model models/qwen3-30b-a3b.vlt --apex-exact    # same tokens as --pareto-max
build/veltra-gen --apex-info                                         # what APEX would use on this machine
```
The drafter is found as `<model name>.egl` next to the model file, or given with `--apex-eagle FILE`. Without a drafter APEX still runs,
with less speed-up. The converter output for the pinned revision has SHA-256
`2f9431345252807b4ef5fbd0f5efc1fbf1efaed42f9f32dc02fe905b8eda65ca` (97,369,280 bytes).

The drafter (Nex-AGI / lmsys "SpecBundle" EAGLE-3 head for Qwen3-30B-A3B-Instruct-2507, trained with SpecForge) is published under the MIT
licence on its model card. The model file used for the measurements is Qwen3-30B-A3B-Instruct-2507 (Apache-2.0) with the expert tensors
transcoded bit-exactly from Unsloth's `UD-Q2_K_XL` GGUF (`python/export_qwen3_moe_qk.py`) and every other tensor rounded to INT4 from the
official bf16 weights without calibration data.

## Flags
| flag | effect |
|---|---|
| `--apex` | fastest preset (changes answers) |
| `--apex-exact` | lossless preset (same tokens as `--pareto-max`) |
| `--apex-eagle FILE` | EAGLE-3 drafter file; default `<model name>.egl` next to the model |
| `--apex-tune` | measure the verify-cost timings of this machine again and replace the cached line |
| `--apex-dtc 0\|1` | diff-tracking copy drafts off / on (on in `--apex`) |
| `--apex-info` (veltra-gen) | print CPU features, the thread count APEX would use, free RAM and the timing cache path |
| `--threads N` | overrides the automatic thread count |
| `VELTRA_APEX_MEMCHECK=0` | start even when the free-RAM check fails |
| `VELTRA_APEX_CALIB=0` | use the built-in timing table, no measurement |

Explicit flags (`--moe-k`, `--screen-head`, `--lookup-n`, `--prefill-chunk`) and `VELTRA_*` variables win over the presets.
APEX speeds up greedy requests (temperature 0). Sampled requests run normally; the drafter only follows the text.

## Running APEX on your own machine
- **Requirements:** an x86-64 CPU (AVX2 recommended; AVX-512 is used where present), 64-bit Windows 10/11 or Linux, about 14 GB of free RAM
  (model file 11.2 GiB, memory-mapped; measured peak RSS 9.4 GiB in the benchmark harness and 10.4 GiB in an earlier standalone run with a 2,000-token prompt; the start-up check asks for 12.3 GiB free) and about 12 GB of disk for the model plus 93 MB for the drafter. ARM (NEON) builds compile, but APEX has not been
  run on ARM.
- **CPU features are chosen at run time.** One binary runs on every x86-64 CPU: the kernels dispatch per function (AVX-512, AVX2 or scalar),
  release builds use no `-march=native`. Without AVX2 the screened draft output layer and the drafter's attention fall back to plain code with
  a message; this fallback is compiled and reviewed but was not run on a CPU without AVX2.
- **Threads.** Without `--threads`, APEX uses the number of physical cores, and on Intel hybrid CPUs only the performance cores (Linux
  `/sys/devices/cpu_core`, Windows `EfficiencyClass`). SMT siblings are never counted and no thread is pinned to a core. The choice is printed
  at start (`[apex] threads: ...`).
- **Timing table, not a model calibration.** APEX picks the draft length per step from the cost of a verify pass of 1..15 tokens on this
  machine. The first greedy answer measures it once (about 1.5 s of real verify passes) and caches it as one line in the Veltra data folder
  (`%APPDATA%\Veltra\apex_calib.txt`, `~/.local/share/veltra/apex_calib.txt`); later starts reuse it and keep it up to date while running.
  If the folder cannot be written, the measurement is used for that process only; if it looks implausible, a built-in table is used.
  No weights are changed and no text is stored. `--apex-tune` measures again.
- **Memory check.** Before the model is loaded, APEX compares the free RAM with the model file, the drafter and about 1.5 GiB of working
  memory, and stops with a clear message instead of letting the system page the model from disk.
- **Speed depends on memory bandwidth.** Decoding a 30B MoE model streams about 1 GB of weights per verify pass, so DDR4/DDR5 bandwidth and
  the number of memory channels set the ceiling. All numbers below come from one desktop (Ryzen 9 3900, two-channel DDR4, 8 threads).
  **Laptop numbers are not measured yet.**

## Notes
- `--apex` changes answers, like Pareto mode: an internal 160-task run passed 148 tasks (`--pareto-max` 147 in the same run, on the research
  build; the release build was checked for identical tokens, not scored again).
- `--apex-exact` is lossless only relative to `--pareto-max`, which itself runs the top 6 of 8 experts and a screened output head.
- The drafter is a published EAGLE-3 head (MIT) that you convert once with `scripts/eagle_convert.py`; no weights ship with Veltra. Its draft
  vocabulary covers English and code better than Dutch, so the speed-up on Dutch text is smaller.
- The APEX figure in the README comes from its own model file and its own run (INT4 attention without calibration, [model card](../MODEL_CARD.md));
  compared with the standard-mode table, which used another export, it is indicative.

## Measured (release build, 1 December 2026)
Pending: the release-build yardstick (9 prompts, 3 repetitions, all settings in one round) is still running.

## Tests of this release candidate
Pending, see the pull request.
