# Qwen3.6-35B-A3B `.lbt` contract (exporter <-> engine)

Status: v1, 24 Nov 2026. Written after reading the HF modeling code of transformers 5.24.0 (`models/qwen3_5_moe/modeling_qwen3_5_moe.py`), so the formulas below are verified against it, not inferred.
Everything not listed here is exactly as in the Qwen3-30B-A3B export (`docs/qwen3_moe_export.md`, `docs/qk_format.md`): `.n4`+`.gs` or `.q2k/.q3k/.q4k` linears (`load_linear` picks the suffix), `tok_embeddings`/`output` I8 + `.scale` F16, 64-byte alignment, `tokenizer.json`, `tokenizer_config.json`.

## 0. Verified facts that change the export (read these first)

1. RMSNorm is ZERO-CENTERED: `y = x * rsqrt(mean(x^2)+eps) * (1 + w)`. The exporter stores the EFFECTIVE scale `1 + w` (computed in f32 from the bf16 `w`, stored F32) for `attn_norm, ffn_norm, q_norm, k_norm, output_norm` and for the MTP norms. The engine multiplies by the stored tensor as it does for Qwen3. Exception: the DeltaNet gated norm `dn.norm` uses plain `w` (no +1; `Qwen3_5MoeRMSNormGated`, `self.weight * x`); store it as-is.
2. Router: `softmax(logits)` over all 256, `topk(8)`, then the 8 values are renormalised to sum 1 (always, regardless of config). Meta `norm_topk_prob: true`.
3. Fused expert tensor `gate_up_proj[e]` is `[1024, 2048]` and the code does `chunk(2, dim=-1)` on the output: rows `0..511` = gate, rows `512..1023` = up. Split by the exporter into `e{e}.gate` / `e{e}.up`. `down_proj[e]` is `[2048, 512]` = `e{e}.down`. (From the GGUF: `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`, unchanged.)
4. Shared expert: `out_moe = sum_k w_k * expert_k(x) + sigmoid(x @ shared_expert_gate^T) * shared_expert(x)`; shared expert is a normal SwiGLU (silu(gate) * up) with intermediate 512; `shared_expert_gate.weight` is `[1, 2048]`.
5. Full attention: `q_proj` rows (8192) are laid out PER HEAD as `[q_h (256) | gate_h (256)]` for h = 0..15 (`view(.., heads, head_dim*2).chunk(2, -1)`). The exporter keeps the HF row order (no reorder); the engine splits. `q_norm`/`k_norm` act per head (256), before RoPE. Output: `attn_out * sigmoid(gate)` then `o_proj`. Scaling `head_dim^-0.5`. K/V: 2 kv heads of 256.
6. Partial rotary: RoPE only on the FIRST 64 dims of each head (`partial_rotary_factor 0.25`), NeoX "rotate_half" style (pairs `(i, i+32)`), `inv_freq[i] = theta^(-2i/64)`, theta 1e7. M-RoPE (`mrope_section`, interleaved) is irrelevant for text: all three position streams are equal, so it is plain 1-D RoPE.
7. DeltaNet (Gated DeltaNet), per layer, per token (verified against `torch_recurrent_gated_delta_rule`):
   - `qkv = in_proj_qkv(x)` [8192] = `q(2048) | k(2048) | v(4096)`; `z = in_proj_z(x)` [4096]; `b = in_proj_b(x)` [32]; `a = in_proj_a(x)` [32].
   - depthwise causal conv1d (kernel 4, no bias) over the 8192 qkv channels, then SiLU. State = last 3 inputs per channel.
   - q, k: 16 heads x 128, L2-normalised per head (`x * rsqrt(sum x^2 + 1e-6)`), q additionally scaled by `1/sqrt(128)`. v: 32 heads x 128. Value head `h` uses key head `h // 2` (repeat_interleave).
   - `beta = sigmoid(b)` (`in_proj_b` = beta), `g = -exp(A_log) * softplus(a + dt_bias)` (`in_proj_a` = decay input), all f32.
   - state S[h] is `[128 (k), 128 (v)]` f32: `S *= exp(g); kv = S^T k; delta = (v - kv) * beta; S += k (x) delta; o = S^T q`.
   - `o` is normalised per value head by the gated RMSNorm: `rms(o) * dn.norm * silu(z)` (eps 1e-6, norm over the 128 dims, weight plain), then `out_proj` [2048, 4096].
8. The GGUF converter (llama.cpp) REORDERS the V heads of the DeltaNet tensors (grouped -> tiled) and splits things differently. The `.lbt` ALWAYS uses the HF order. Take every non-expert tensor from the HF safetensors; only expert matrices (gate/up/down, no reordering involved) may come from the GGUF.

## 1. Meta keys (JSON, `meta`)

Existing keys keep their meaning: `arch`, `model_name`, `hidden_size` 2048, `num_layers` 40, `num_heads` 16, `num_kv_heads` 2, `head_dim` 256, `vocab_size` 248320, `num_experts` 256, `num_experts_per_tok` 8, `moe_intermediate_size` 512, `norm_topk_prob` true, `max_position_embeddings` 262144, `rope_theta` 1e7, `rms_norm_eps` 1e-6, `tie_word_embeddings` false, `qk_norm` true, `attn_bias` false, `bos_token_id`, `eos_token_ids`, `chat_template`, `embed_dtype` "i8", `grid`/`qk` blocks as before. `intermediate_size`: 0 or omit (no dense MLP anywhere).
`arch`: `"qwen3"` (selects the ChatML / Qwen3 thinking chat template; the hybrid structure is signalled by `layer_types`, not by arch). `eos_token_ids`: from generation_config (`<|im_end|>`, `<|endoftext|>`).

NEW keys (all absent in the 30B file; absence = old behaviour):
| key | value (Qwen3.6-35B-A3B) | meaning |
|---|---|---|
| `layer_types` | list of 40 strings, `"linear_attention"` / `"full_attention"` (copy of config `layer_types`) | per-layer token mixer. Full at 0-based 3,7,...,39 |
| `rotary_dim` | 64 | RoPE dims per head (`head_dim * partial_rotary_factor`); absent = `head_dim` |
| `attn_output_gate` | true | `q` linear has `2 * num_heads * head_dim` rows, layout of 0.5 |
| `linear_num_key_heads` / `linear_num_value_heads` | 16 / 32 | DeltaNet |
| `linear_key_head_dim` / `linear_value_head_dim` | 128 / 128 | |
| `linear_conv_kernel_dim` | 4 | |
| `shared_expert_intermediate_size` | 512 | 0 / absent = no shared expert |
| `shared_expert_gate` | true | sigmoid gate on the shared expert (`blk.i.sh_gate`) |
| `norm_one_plus_baked` | true | norm tensors already contain `1 + w` (see 0.1); informational, the engine does not add 1 |
| `mtp` | `{"layers": 1}` or absent | MTP tensors present (engine ignores them in v2) |

## 2. Tensors

`H` = 2048. Layer `i` in 0..39. dtypes: F32 / F16 / I8 / U8 as in the 30B export; "linear" = `.n4`+`.gs` (or `.q2k/.q3k/.q4k` for experts) exactly as before.

### 2.1 Every layer
| name | dtype | shape | note |
|---|---|---|---|
| `blk.i.attn_norm` | F32 | [2048] | `1 + input_layernorm.weight` |
| `blk.i.ffn_norm` | F32 | [2048] | `1 + post_attention_layernorm.weight` |
| `blk.i.moe_gate` | F16 | [256, 2048] | `mlp.gate.weight` (router) |
| `blk.i.e{e}.{gate,up,down}` | linear (n4 or qk) | gate/up [512, 2048], down [2048, 512] | e = 0..255, split from the fused tensors (0.3) |
| `blk.i.sh.gate`, `blk.i.sh.up` | linear (n4) | [512, 2048] | `shared_expert.gate_proj/up_proj` |
| `blk.i.sh.down` | linear (n4) | [2048, 512] | `shared_expert.down_proj` |
| `blk.i.sh_gate` | F16 | [1, 2048] | `shared_expert_gate.weight` |

### 2.2 Full-attention layers only (`layer_types[i] == "full_attention"`: 3,7,...,39)
| name | dtype | shape | note |
|---|---|---|---|
| `blk.i.q` | linear (n4) | [8192, 2048] | `q_proj.weight`, HF row order (per head `[q 256 | gate 256]`) |
| `blk.i.k` | linear (n4) | [512, 2048] | |
| `blk.i.v` | linear (n4) | [512, 2048] | |
| `blk.i.o` | linear (n4) | [2048, 4096] | |
| `blk.i.q_norm`, `blk.i.k_norm` | F32 | [256] | `1 + w` |

### 2.3 DeltaNet layers only (`layer_types[i] == "linear_attention"`: all others; NO `blk.i.q/k/v/o`)
| name | dtype | shape | source |
|---|---|---|---|
| `blk.i.dn.qkv` | linear (n4) | [8192, 2048] | `linear_attn.in_proj_qkv.weight`, HF row order `q | k | v` |
| `blk.i.dn.z` | linear (n4) | [4096, 2048] | `in_proj_z.weight` |
| `blk.i.dn.a` | F16 | [32, 2048] | `in_proj_a.weight` (decay input). Plain F16 matrix, NOT n4 (tiny, gate precision matters) |
| `blk.i.dn.b` | F16 | [32, 2048] | `in_proj_b.weight` (beta input). Plain F16 |
| `blk.i.dn.conv` | F32 | [8192, 4] | `conv1d.weight` squeezed from `[8192, 1, 4]`; row = channel, column j multiplies the input `3 - j` steps back (j = 3 is the current token), i.e. the `F.conv1d` kernel as stored |
| `blk.i.dn.A_log` | F32 | [32] | |
| `blk.i.dn.dt_bias` | F32 | [32] | |
| `blk.i.dn.norm` | F32 | [128] | `linear_attn.norm.weight`, PLAIN (no +1) |
| `blk.i.dn.out` | linear (n4) | [2048, 4096] | `out_proj.weight` |

n4 requires `n % 128 == 0` (2048, 4096 ok) and any `m` (the 30B export already has m = 512).

### 2.4 Top level (as in the 30B export)
`tok_embeddings` I8 [248320, 2048] + `tok_embeddings.scale` F16, `output` I8 + `output.scale` F16 (UNTIED: `lm_head.weight`), `output_norm` F32 [2048] = `1 + model.language_model.norm.weight`, `tokenizer.json`, `tokenizer_config.json`. Prefix of the HF names: `model.language_model.layers.{i}.` / `model.language_model.embed_tokens.weight` / `model.language_model.norm.weight` / `lm_head.weight`. Vision tower (`model.visual.*`) is dropped.

### 2.5 MTP (optional group, engine ignores it for now)
Same naming as a full-attention layer with prefix `mtp.blk.0.` (`attn_norm, ffn_norm, q, k, v, o, q_norm, k_norm, moe_gate, e{e}.*, sh.*, sh_gate`), plus `mtp.fc` (linear [2048, 4096]), `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden`, `mtp.norm` (F32 [2048], `1 + w`). Skip it entirely if size matters (0.85 B params); set meta `mtp` only if written.

## 3. Sizes / counts
Tensor count: 40 x (2 norms + router + 768 expert + 4 shared + 1 sh_gate) + 10 x 6 + 30 x 9 + top-level ~ 32 000 table entries x 160 B. `LbtStreamWriter(max_tensors)` must be sized accordingly (about 32 500).
Non-expert weights at n4: 30 x (8192+4096+2048) x 2048 x 0.5 B + 10 attn + 40 shared ~ 1.5 GB; experts at Q2_K/Q3_K ~ 11 GB; i8 embeddings + head 2 x 0.5 GB.

## 4. Reference for testing
The HF implementation in transformers 5.24.0 (`torch_recurrent_gated_delta_rule` for the DeltaNet recurrence) is the executable form of this document. The tiny same-architecture model and exporter-by-contract used during development are not part of this repository.
