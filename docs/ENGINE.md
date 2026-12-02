# Engine

What is in the source tree, which flags exist and what each one changes.

## What the engine does
Only techniques that are in this source tree. Where a speed or quality effect was measured separately it is given; the others show up only
in the combined results above.

**Weights and kernels**
- **llama.cpp K-quant experts, taken over losslessly.** The expert tensors of a `UD-Q2_K_XL` GGUF (Q2_K / Q3_K / Q4_K) are rearranged into
  streams of 4 rows that are read directly from the memory-mapped file, with Veltra's own kernel; no llama.cpp code runs. The weight values
  are unchanged (the exporter's `--verify` option compares a random sample of tensors exactly with the `gguf-py` dequantiser). Activations are
  quantised differently, so this does not mean the output equals llama.cpp's. [docs/qk_format.md](qk_format.md)
- **3-bit attention (`.i3`).** 3-bit weights with a scale and minimum per 128, quantised with GPTQ: 3.25 bits per weight in all, against 4.25
  for the 4-bit layout it replaces. It is lossy, and it is one reason why the model files differ. [docs/i3_format.md](i3_format.md)
- **Int8 output head and embeddings**, per row scales.
- **Batch-independent MoE decoding.** A token's expert results do not depend on which other tokens are in the same pass; the self-tests and
  `tests/ci_checks.sh` compare batched and token-by-token results bit for bit on small synthetic models.

**Speculative decoding (on by default)**
- Drafts are looked up from earlier text (n-gram prompt lookup) and checked in one batched pass; with greedy decoding, only what the model
  itself would have produced is accepted. `--lookup-n N` allows longer lookups. It can only help text that repeats earlier text: with
  `--lookup-n 4` all 160 answers were identical to the default, and the whole run took 1780 s against 1787 s, so there was no measurable gain
  on this task set. A pass of 4 tokens costs 2.42 passes of 1 token on this model, so drafts have to be right often to pay off.

**Doing less work per token** (research options; the screened head, expert skipping and larger prompt batches are off by default. The
[beta preset `--pareto-max`](EXPERIMENTS.md#pareto-mode-beta-research-preview) is `--moe-k 6 --screen-head 2 --prefill-chunk 512 --lookup-n 8`)
- **`--screen-head 2`:** a 2-bit copy of the output head scores the whole vocabulary first; the rows that can still win are then scored
  exactly from the int8 head. The margin is probabilistic: there is no proof that it picks the same token as the full head for every input.
  Greedy requests only. In a separate probe the head went from 9.62 ms per token (full) to 5.24 ms (4-bit screen) and 3.38 ms (2-bit screen).
  Inside the `--pareto-max` preset, the 2-bit and 4-bit screens gave identical answers on all 160 tasks (this compares the two screens with
  each other, not with the full head), and the 2-bit version decoded 4.8% / 5.1% / 5.6% faster at the three prompt lengths, with no clear
  gain in prompt processing.

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/output_head_dark.png">
    <img alt="Time in the output head and decode speed with and without screening" src="assets/output_head.png">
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

## Speed options
| flag | effect | output |
|---|---|---|
| (default) | n-gram speculation | greedy output of the model file |
| `--screen-head 2` | screened output head, then exact re-ranking | no proof of equality for every input |
| `--lookup-n N` | longer n-gram lookup; for repetitive text | with `--lookup-n 4` all 160 eval answers were identical to the default |
| `--moe-k N` | use only the N most probable experts | **changes the output** |
| `--prefill-chunk N` | larger prompt batches | tokens can differ |
| `--pareto-max` | **BETA**, off by default: preset of the four flags above | **changes the output**, see [Pareto mode](EXPERIMENTS.md#pareto-mode-beta-research-preview) |
| `--apex-exact` | `--pareto-max` plus EAGLE-3 drafts and the APEX engine features ([APEX](APEX.md)) | the same greedy tokens as `--pareto-max` |
| `--apex` | as `--apex-exact` with top-5 experts and copy drafts; the fastest setting | **changes the output** |
| `--teal-sparsity`, `--shadow-full` | experiments that did not give speed | quality changes, no speed gain |

## Model files
`.vlt`: 64-byte header, JSON metadata, tensor table, 64-byte-aligned tensors ([docs/INTERFACES.md](INTERFACES.md),
[docs/qk_format.md](qk_format.md), [docs/i3_format.md](i3_format.md)). Writers are in `python/`. Dense models can be downloaded from
their original publishers inside the app.

## Research notes
50 tok/s with this 30B model was an internal target for a desktop DDR4 machine. It was not reached: memory bandwidth caps decoding, and
standard mode reads about 1.4 GB of weights per token (about 1.24 GB with the screened output head, the starting figure in the research log).

What was tried to make it faster, including everything that failed: [docs/LBT50_LOG.md](LBT50_LOG.md),
[docs/LBT50_MATH.md](LBT50_MATH.md), [docs/VELTRA_APEX_V2_SPEC.md](VELTRA_APEX_V2_SPEC.md).

## Environment variables
Every tuning or debug variable is read as `VELTRA_<NAME>` first and `LB_<NAME>` second. Binaries were once called `lb_server`, `lb_gen` and
`lb_selftest`; Linux builds create those names as links. Older `.lbt` model files load unchanged.

### Prompt cache for hybrid models (Qwen3.6)
A request whose prompt starts with the previous prompt of the same conversation reads only the new tokens. The server keeps snapshots of the
DeltaNet state and the KV cache at the end of a prompt (about 63 MB plus 11 KB per cached token each, three conversations by default). The answers are
identical with and without the cache. Measured on Qwen3.6-35B-A3B, 1.7-2.0k-token agent-style prompts: 15.5-19 s of prefill without the cache, 1.5 s with it.

| variable | default | |
|---|---|---|
| `VELTRA_PREFIX_CACHE` | `1` | `0` turns the cache off |
| `VELTRA_PREFIX_CACHE_SLOTS` | `3` | snapshots kept (least recently used is dropped) |
| `VELTRA_PREFIX_MARGIN` | `16` | tokens before the end of the prompt where the snapshot is taken |
| `VELTRA_DEBUG_PC` | off | prints one `[pc-hyb]` line per request |

Limits: one snapshot per conversation chain, taken at the end of the prompt (the previous answer and the new tool output are read again), no hit when more
conversations are live than slots, requests with `search.n > 1` bypass it. A prefill piece shorter than 16 tokens runs other kernels, so the cache only
resumes where the remaining tail is long enough. `veltra-pctest` compares full logits bit by bit.
