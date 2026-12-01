# Model card: reference model files

**This repository contains no model weights.** The numbers in the README were measured with model files built from public checkpoints. Their
licences stay with their authors.

## `qwen3-30b-a3b` reference file (called `hf30` in the logs)
| | |
|---|---|
| Base model | Qwen3-30B-A3B (July 2025 instruct release) by the Qwen team, Apache-2.0 |
| Architecture | 48 layers, hidden size 2048, 32 heads (4 KV heads), 128 experts, 8 per token, expert size 768, vocabulary 151,936 |
| Expert weights | transcoded losslessly from Unsloth's `Qwen3-30B-A3B-Instruct-2507-UD-Q2_K_XL.gguf`: gate/up Q2_K; down Q3_K in 38 layers, Q4_K in 10 |
| Attention | own export from the original weights: `q` (48 layers) and `o` (42 layers) 3-bit with GPTQ; `k`, `v` and `o` of 6 layers 4-bit with GPTQ |
| Embedding and output head | 8-bit |
| File size | 11.96 GB |
| Format | `.vlt` (`docs/INTERFACES.md`, `docs/qk_format.md`, `docs/i3_format.md`) |
| Tools | `python/export_qwen3_moe_stream.py`, `python/quant_i3.py`, `python/export_i3_attn.py`, `python/export_qwen3_moe_qk.py` |

The exact file is **not published**, and a one-command rebuild of it does not exist yet: the attention step needs calibration activations
(`python/calib_text_i3.py`) and several runs of the tools above. Numbers measured on another export can differ.

## `qwen3-30b-a3b` APEX file (called `q30b_qk` in the logs)
The APEX measurements (0.2.0) use a second export of the same base model, made without any calibration data.

| | |
|---|---|
| Base model | Qwen3-30B-A3B-Instruct-2507 by the Qwen team, Apache-2.0 |
| Expert weights | transcoded losslessly from Unsloth's `Qwen3-30B-A3B-Instruct-2507-UD-Q2_K_XL.gguf` (as above) |
| Attention, router and other matrices | INT4 (nibble, one scale per 128 weights) rounded from the official bf16 weights; the clipping is chosen per group from the weights alone, no activations or text |
| Embedding and output head | 8-bit |
| File size | 12,044,150,336 bytes, SHA-256 `a0ef82ec2b02d4296816f770d7c089c7e94e8ec75768f3c10afd82cd43192190` |
| Tools | `python/export_qwen3_moe_stream.py --fmt n4`, then `python/export_qwen3_moe_qk.py --base` with the GGUF |

## EAGLE-3 drafter (APEX)
Not included. `scripts/eagle_convert.py` converts the published head
[lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex](https://huggingface.co/lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex)
(revision `d1ac703a537d2b8a5b748d4f5f8ca7e97efe9214`, MIT licence on its model card, trained by Nex-AGI with SpecForge on regenerated
answers to `mlabonne/open-perfectblend`) to INT4 without calibration. Its 32,000-token draft vocabulary misses many Dutch tokens, so APEX
drafts less on Dutch text.

## Quality
160-task public set (`benchmarks/eval_public/`), greedy, thinking off. The set is small and checks arithmetic with traps, short Python functions
(run in a sandbox), JSON extraction and facts hidden in long prompts. It is **not** a general intelligence benchmark: use it to compare
settings of one model, not to rank models.

Scores per setting and engine: see the README and `benchmarks/results/`.

## Limits
- Quantised models make more mistakes than the original checkpoint. The original was not run on this task set.
- `--moe-k` and `--pareto-max` change the output of the model and cost quality, mostly on code and JSON.
- The model can be confidently wrong. Check anything that matters.
- Training data, languages and biases: see the Qwen3 model card of the original authors.
