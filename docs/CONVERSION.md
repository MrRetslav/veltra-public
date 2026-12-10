# Converting models

Veltra runs its own weight file, `.vlt` (the older name `.lbt` is the same layout; the engine reads both). `veltra convert` turns a Hugging Face checkpoint into one:

```sh
veltra convert <hf_dir> -o models/<name>.vlt [--gguf FILE] [--gguf-py DIR] [--threads N] [--name NAME] [--force] [-- extra converter flags]
```

`<hf_dir>` is a folder with `config.json`, the tokenizer files and `*.safetensors` (for example from `hf download`); for Qwen4 only the small `*.json` / `*.jinja` files are needed (below). The converter is chosen from `model_type` in `config.json`:

| `model_type` | models | converter | needs | platform | verified in this repo |
|---|---|---|---|---|---|
| `qwen3` | Qwen3-0.6B, 1.7B, 4B, 8B (dense) | built into `veltra`, no Python | nothing else | Linux, Windows | yes: used by `veltra setup` for the catalog models |
| `qwen3_moe` | Qwen3-30B-A3B-Instruct-2507 | `python/export_qwen3_moe_stream.py` (nibble INT4 experts, `n4`) | Python with `numpy`, `torch` | Linux, macOS (Windows untested) | routing and the shared code path are tested; **a full 30B conversion was not run for this document** |
| `qwen3_5_moe` | Qwen3.6-35B-A3B | `python/export_qwen36_stream.py` | Python with `numpy`, `torch`, `gguf`; the unsloth `UD-Q2_K_XL` GGUF | Linux (tested); macOS and Windows untested | plumbing run end-to-end on 1 layer (below); a full conversion was not re-run for this document |
| `qwen4_moe` | Qwen4-35B-A3B | `python/export_qwen4_stream.py` | Python with `numpy`, `torch`, `gguf`; a C++ compiler (`c++`); an unsloth Qwen4 GGUF (both parts; `UD-Q2_K_XL` or `UD-Q4_K_XL`); network access to Hugging Face | Linux only | **partly**: 1-layer run of the real converter byte-identical to the development build's file, plus routing, the Q4_K helper build and the parity gates on a tiny model; a full Q4_K_XL conversion completed successfully with this tree (details below) |

Anything else ends with exit code 5 and the list of supported types. Exit codes: 0 ok, 1 error, 2 usage, 5 model problem (unsupported type, missing files, not enough disk).

Before it starts, `veltra convert` prints the checkpoint (type, shard count, size), the exact converter command and the free disk it estimates (30% of the input size plus 1 GiB; for Qwen3.6 110% of the GGUF size plus 1 GiB, about 13.6 GiB; `--force`
skips the check). When the converter is done it opens the output again, reads the header and the model config, and prints the architecture, layer count and tensor count.

## Dense Qwen3 (no Python)

```sh
hf download Qwen/Qwen3-4B --local-dir hf/qwen3-4b
veltra convert hf/qwen3-4b -o models/qwen3-4b.vlt
```

`veltra setup --model qwen3-4b` does both steps for you (download, check, convert). The result is a Q4_K file with INT8 embeddings; the catalog sizes are
0.40 GiB (0.6B), 1.07 GiB (1.7B), 2.35 GiB (4B) and 4.92 GiB (8B).

## Qwen3.6-35B-A3B

Two downloads and one command. Both repositories are public (no login):

| what | where | size |
|---|---|---|
| bf16 checkpoint (26 safetensors shards) | `Qwen/Qwen3.6-35B-A3B` | about 67 GiB |
| routed experts | `unsloth/Qwen3.6-35B-A3B-GGUF`, file `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf` | 11.44 GiB |
| output | `q36-35b-a3b.vlt` | 11.90 GiB |

```sh
pip install numpy torch gguf huggingface_hub
hf download Qwen/Qwen3.6-35B-A3B --local-dir hf/qwen3.6-35b-a3b
hf download unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf --local-dir gguf
veltra convert hf/qwen3.6-35b-a3b --gguf gguf/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf -o models/qwen3.6-35b-a3b.vlt --threads 8
veltra run models/qwen3.6-35b-a3b.vlt
```

(`hf` is the command of current `huggingface_hub`; older versions call it `huggingface-cli`.) Free disk for the whole procedure: about 67 + 11.4 GiB of downloads plus 12 GiB of output.

What happens to each tensor:

- **Routed experts** (256 per layer, gate/up/down, 40 layers): copied from the GGUF without re-quantizing; the per-tensor type of the GGUF is kept (K-quants as `.q2k/.q3k/.q4k`,
  i-quants IQ2_XS / IQ3_XXS / IQ4_XS as `.iq2xs/.iq3xxs/.iq4xs`). The fused Hugging Face `gate_up_proj` layout is checked against the GGUF at the start.
- **Everything else** (attention, DeltaNet projections, shared expert, MTP block): bf16 from the Hugging Face checkpoint, quantized to 4-bit (`n4`, group size 128) with a per-group clip
  search. This part is lossy; it is the reason for the perplexity difference to llama.cpp quoted in the README (8.78 vs 8.00 at native top-8 routing).
- **Small tensors** (router, norms, DeltaNet `a`/`b`, conv): F16 or F32. **Embeddings and output head**: INT8 per row (`--head f16` keeps an F16 head). The vision tower is dropped.
- **MTP block**: included (+436 MB); `-- --no-mtp` leaves it out, which also removes the MTP speed-up.

Extra converter flags go after `--`: `--max-layers N` (debug: only the first N layers), `--head i8|f16`, `--no-mtp`, `--colnorm`, `--verify N`, `--no-check`. Run
`python python/export_qwen36_stream.py --help` for the full list.

`--gguf-py DIR` points the converter at the `gguf-py` folder of a llama.cpp checkout instead of an installed `gguf` package.

**Verified plumbing (Linux, 9 December 2026):** `veltra convert hf/qwen3.6-35b-a3b --gguf ...UD-Q2_K_XL.gguf --gguf-py llama.cpp/gguf-py -o out.vlt --threads 2 -- --max-layers 1`
converted one DeltaNet layer plus embeddings and head in 33 s wall time with 1.2 GiB peak RSS (1.22 GiB output, 797 tensors, experts as `iq2xs`/`iq3xxs`) and `veltra` re-opened it as
`arch qwen3, 1 layers, hybrid DeltaNet + attention`. A full 40-layer conversion was not repeated for this document, so no full-run time or peak memory is claimed here; the
converter logs its peak RSS at the end of every run. The converter reads the checkpoint with `pread`, never maps it, and keeps about two layers of output in memory.

## Qwen3-30B-A3B-Instruct-2507

```sh
hf download Qwen/Qwen3-30B-A3B-Instruct-2507 --local-dir hf/qwen3-30b-a3b
veltra convert hf/qwen3-30b-a3b -o models/q30b_n4.vlt --threads 8
```

This writes the all-`n4` file (4-bit experts). It is **not** the file used in the benchmark tables: those use `q30b_qk.vlt`, where the experts are the Q2_K/Q3_K/Q4_K tensors of the
unsloth GGUF (`Qwen3-30B-A3B-Instruct-2507-UD-Q2_K_XL.gguf`), about 11 GiB. To build that file, refine the n4 file with the GGUF (format: [qk_format.md](qk_format.md)):

```sh
python python/export_qwen3_moe_qk.py --gguf Qwen3-30B-A3B-Instruct-2507-UD-Q2_K_XL.gguf --base models/q30b_n4.vlt --out models/q30b_qk.vlt [--gguf-py llama.cpp/gguf-py] [--verify 200]
```

`--apex` on this model also needs an EAGLE-3 drafter next to the model (`scripts/eagle_convert.py`, see [APEX.md](APEX.md)).

## Qwen4-35B-A3B

Architecture `qwen4`: four residual streams with gated mixing (hyper-connections), a 20B-parameter per-layer-embedding n-gram table, sparse attention, Gated DeltaNet, 256 experts and a native MTP block.
The tensor layout is [qwen4_35b_contract.md](qwen4_35b_contract.md).

```sh
pip install numpy torch gguf huggingface_hub
hf download Qwen/Qwen4-35B-A3B --include "*.json" "*.jinja" --local-dir hf/qwen4-35b-a3b
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q2_K_XL/*" --local-dir gguf   # both parts, 15.05 + 10.73 GB
veltra convert hf/qwen4-35b-a3b --gguf gguf/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf -o models/qwen4-35b-a3b.vlt --threads 8
veltra run models/qwen4-35b-a3b.vlt --verbose
```

For higher-quality expert blocks, use `UD-Q4_K_XL` instead: **24.72 GB + 11.52 GB
(23.02 + 10.73 GiB)**. Its experts are mixed: Q4_K blocks are copied bit-exact, while
Q5_K/Q6_K and the Q5_K MTP experts are requantized to Q4_K. The resulting file is larger
(~39 GiB) and slower per token, but keeps more expert precision.

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir gguf
veltra convert hf/qwen4-35b-a3b \
  --gguf gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -o models/qwen4-35b-a3b-q4k.vlt --threads 8
```

What the converter does (`python/export_qwen4_stream.py`):

- **Routed experts** come from the GGUF: Q2_K / Q3_K / Q4_K / IQ2_XS / IQ3_XXS / IQ4_XS tensors are copied bit-exact. Any other type (IQ3_S `down` tensors in UD-Q2_K_XL, Q5_K/Q6_K and the Q5_K MTP block in UD-Q4_K_XL, Q8_0, BF16, ...) is dequantized and re-quantized to Q4_K with a small C++ helper that it compiles
  with `c++` (or `-- --q4k-so FILE`), so every expert of all 40 layers is a Q4_K-family tensor the APEX kernels can use.
- **Dense weights** (attention, DeltaNet, embeddings, head, hyper-connection mixers) come from the Hugging Face BF16 shards, converted to 4-bit `.n4`. Shards 31-33 are downloaded whole into
  `<output folder>/qwen4_tmp`; the others are read with HTTP range requests. `VELTRA_QWEN4_BASE_URL` points the downloads at a mirror. A shard that is already in `<hf_dir>` or `qwen4_tmp` is used as it is.
- **PLE table** (the 20B n-gram embedding): downloaded one Hugging Face shard at a time, quantised per row to INT8 with an F16 scale (about 20.8 GiB), and the shard it downloaded is deleted again.
- **MTP block**: included.

The UD-Q2_K_XL output is about 35 GiB (the file used for all Qwen4 numbers is 37.54 GB = 34.96 GiB); UD-Q4_K_XL produces about 39 GiB. `veltra convert` checks 40 GiB free in the output folder; the scratch folder comes on top. Extra converter flags go after `--`
(`--expert-window N`, `--clips-n4 LIST`, `--tmp-dl DIR`, `--q4k-so FILE`; `python python/export_qwen4_stream.py --help`).

**What was and was not verified for this release.** The converter was ported from the development build that produced the 37.54 GB file and was generalised (no fixed server paths; folders and the GGUF are
arguments). Checked: `veltra convert` accepts `qwen4_moe`, rejects a folder without `model.safetensors.index.json` / `tokenizer.json` and a missing `--gguf`, builds the converter command and the Q4_K helper
(run on Linux, 9 December 2026), and the engine passes its 9 parity gates against PyTorch goldens on a tiny `qwen4_moe` model (`veltra-qwen4-parity`, `scripts/verify_qwen4_parity.py`, see
[qwen4_35b_contract.md](qwen4_35b_contract.md)).

**1-layer smoke test of the real converter** (`veltra convert ... -- --max-layers 1`, Linux, 9 December 2026, real Hugging Face shards 31-33 and the real GGUF part 1): 41 s wall time, 1.2 GiB peak RSS, a 1.32 GiB file
that `veltra` re-opened as `arch qwen4, 1 layers, 811 tensors`. **All 811 tensors** (embeddings, head, hyper-connection mixer, layer 0 with its 256 experts) are byte-identical to the same tensors of the
37.54 GB file of the development build. `--max-layers N` is a debug switch: it skips the MTP block and the PLE table, so its output opens but does not run.

**Full UD-Q4_K_XL run (Linux, 10 December 2026):** the full 40-layer conversion was run on this
tree with the real UD-Q4_K_XL GGUF and real Hugging Face shards. It produced **39.05 GiB,
40 layers, 32,857 tensors, 31,488 Q4_K expert tensors** in **43.5 min** with **3.97 GiB peak
RSS**. The converter reopened the result as `arch qwen4, 40 layers, hybrid DeltaNet +
attention`; a 256-token code prompt produced a coherent answer. The Q5_K → Q4_K verifier
reported correlation `0.997551`; the verifier now also enforces relative RMSE below 0.1.

**Not run:** the full UD-Q2_K_XL conversion (about 75 GiB of downloads). Its layers 1-39,
MTP block and 20B PLE table were therefore not compared with the development build's file;
only its 1-layer smoke test is counted above. The full UD-Q4_K_XL run is the completed run
described in the previous paragraph.

## Troubleshooting

| message | cause and fix |
|---|---|
| `the converter needs python3 with these packages: numpy, torch` | `pip install numpy torch gguf`; point `VELTRA_PYTHON` at the interpreter that has them |
| `Qwen3.6 needs --gguf ...` / `Qwen4 needs --gguf ...` | pass the `UD-Q2_K_XL` GGUF (for Qwen4 its first part); it supplies the routed experts |
| `'...' needs model.safetensors.index.json and tokenizer.json` | the Qwen4 folder only needs the small files: `hf download Qwen/Qwen4-35B-A3B --include "*.json" "*.jinja"` |
| `no *.safetensors files in ...` | the download is incomplete or `<hf_dir>` is the wrong folder |
| `only X GiB free in ..., up to Y GiB needed` | free space or use another output folder; `--force` skips the check if you know better |
| `the Python converters were not found` | run from a source checkout, or set `VELTRA_PYTHON_DIR` to the `python/` folder |
| errors on Windows | the converter only used the POSIX `resource` module for logging peak memory (now optional, shown as `nan`); the rest has not been run on Windows. If it fails there, use WSL; the `.vlt` runs on Windows either way |
| `model_type '...' is not supported by this release` | see the table at the top |

After converting, `veltra run models/<name>.vlt --verbose` prints the model family the engine detected and the full server command, so you can check that the defaults for the model
(for example MTP on Qwen3.6) were picked.
