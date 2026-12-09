# Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`) `.lbt` & Engine Contract

Verified against `Qwen/Qwen4-35B-A3B` `config.json`, `model.safetensors.index.json`, `huggingface/transformers` `qwen4_moe/modeling_qwen4_moe.py`, and SGLang `qwen4_exp_mtp.py`.

## 1. Architecture Summary & Dimensions

- `architectures`: `["Qwen4MoeForConditionalGeneration"]`
- Vision tower (`model.visual.*`): **stripped** by the Veltra exporter (text/code/agent backbone + 20B PLE N-gram table + 1-layer MTP only).
- `vocab_size`: `248320`, `tie_word_embeddings`: `false` (`embed_tokens` and `lm_head` are separate).
- `hidden_size (H)`: `2048`
- `num_hidden_layers (L)`: `40` (`10 × [3 × linear_attention, 1 × full_attention]`; full attention at 0-based `3, 7, 11, ..., 39`).
- `max_position_embeddings`: `1048576` (`1M`), `rms_norm_eps`: `1e-6`, `bos_token_id`: `248044`, `eos_token_id`: `248044`.
- **4-stream Gated Residual (Hyper-Connections):** `hc_count (C) = 4`, `hc_lowrank (R_hc) = 256` (`4 × 2048 = 8192` hyper-stream width).
- **PLE (Per-Layer N-gram Embedding):** `ple_layer_ids = [2]` (1-indexed -> 0-indexed `layer_idx = 1`), `ngram_size = 3`, `heads_per_ngram = 8` (`ngram_heads = 16`), `ple_embed_dim = 2048` (`head_dim_per_ngram = 128`), `ngram_vocab_size_base = 10000000`, `make_ngram_vocab_size_divisible_by = 512`, `ple_conv_kernel_size = 4`, dilation `3` (`state_len = 9`), total rows = `160,003,584`.
- **Gated DeltaNet (`linear_attention`):** `linear_num_key_heads = 16`, `linear_num_value_heads = 32`, `linear_key_head_dim = 128`, `linear_value_head_dim = 128`, `linear_conv_kernel_dim = 4`, `output_gate_type = "sigmoid"`.
  - **Difference vs Qwen3.6:** DeltaNet output gate is `sigmoid(z)`, NOT `silu(z)`.
- **QSA Attention (`full_attention`):** `num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 256`, `partial_rotary_factor = 0.25` (`rotary_dim = 64`), `rope_theta = 10000000`, `attn_output_gate = true` (`q_proj` outputs `[q (256) | gate (256)]` per head, gated by `sigmoid(gate)`), Q/K RMSNorm.
  - **QSA Indexer:** `indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`, `indexer_compress_ratio = 4`, `indexer_budget = 2048` (`512` compressed 4-token blocks + up to `3` tail tokens).
- **MoE + Shared Expert:** `num_experts = 256`, `num_experts_per_tok = 8`, `moe_intermediate_size = 512`, `norm_topk_prob = true`, `shared_expert_intermediate_size = 512` (gated by `sigmoid(x · sh_gate)`).
- **MTP (`mtp.*`):** `1` QSA full-attention MoE layer with 4-stream Gated Residual (`mtp.layers.0.*`, `mtp.hyper_connection_mixer.*`), `mtp.pre_fc_norm_embedding [2048]`, `mtp.pre_fc_norm_hidden [8192]`, `mtp.fc_embedding [2048, 2048]`, `mtp.fc_hidden [2048, 2048]`.

## 2. RMSNorm Conventions (CRITICAL)

- **`Qwen4MoeTextRMSNorm` (Gemma zero-centered):** weight stored in `.lbt` has **`1.0 + w` baked in FP32**.
  - Plain (`[D]`): `hc_norm`, `q_norm`, `k_norm`, `idx.q_norm`, `idx.k_norm`, `pre_fc_norm_embedding`, `pre_fc_norm_hidden` (NOTE: `mtp.pre_fc_norm_hidden` is a SINGLE `8192`-dim RMSNorm, NOT grouped!).
  - Grouped (`group_size = H = 2048` over `C*H = 8192`): `blk.i.{attn_hc,mlp_hc}.norm`, `hc_mixer.norm`, `mtp.hc_mixer.norm`, `ple.norm_key`, `ple.norm_query`, `ple.norm_conv`. Each stream `s in 0..C-1` is RMS-normalized over `H` elements independently, then multiplied by `(1.0 + w)[s*H + j]`.
- **`Qwen4MoeTextRMSNormGated` (`dn.norm [128]`):** plain `w` (NO `+1.0`), multiplied by `sigmoid(z)` (vs `silu(z)` in Qwen3.6).

## 3. Exact Mathematical Contracts

### 3.1 4-Stream Gated Residual (`Qwen4MoeTextGatedResidual`)
- Entry: `hyper[t, s, j] = embed_tokens[tokens[t], j]` for `s in 0..C-1` (`[T, C*H]`).
- `hyb_hc_pre(hyper)`:
  1. `h_norm = grouped_rmsnorm(hyper, hc_norm, group=H)` (`[T, C*H]`)
  2. `d = silu((h_norm @ down^T) / C)` (`[T, hc_lowrank]`)
  3. `u = sigmoid(d @ up^T)` (`[T, C, H]`)
  4. `mixed[t, j] = (1/C) * sum_{s=0}^{C-1} u[t, s, j] * h_norm[t, s, j]` (`[T, H]`)
  5. When `use_combine == true` (`attn_hc`, `mlp_hc`): `inj[t, s] = 2 * sigmoid((h_norm[t] @ block_inject^T)[s] / C)` (`[T, C]`).
- Injection after sublayer produces `sub_out [T, H]`:
  - `hyper[t, s, j] += inj[t, s] * sub_out[t, j]`.
- Exit (`hc_mixer` with `use_combine = false`, and `mtp.hc_mixer`): produces `[T, H]` directly fed into `lm_head` (no separate `output_norm`).

### 3.2 PLE N-gram Embedding Layer (`layers[1].ple`)
Runs before `layers[1].attn_hc`, updating `hyper += ple(hyper, input_ids)`:
1. Maintain previous `context_len = ngram_size - 1 = 2` committed token IDs (initialized to `eos_token_id = 248044`).
2. Concatenate `[previous_context, input_ids]` and shift right with EOS-segment resets (`_shift_right_ignore_eos`): any shift reaching at or before the most recent `eos_token_id` yields `eos_token_id`.
3. For `n in 2..ngram_size` (`heads (n-2)*heads_per_ngram .. (n-1)*heads_per_ngram - 1`):
   - `mixed = sum_xor_{p=0}^{n-1} (shifted[p] * mult[p])` (`int64`).
   - Floor modulo: `r = mixed % vocab_size[h]; if (r < 0) r += vocab_size[h];`.
   - `row_id = r + head_offsets[h]`; lookup `128`-dim row into `emb [T, ple_embed_dim]` (`DT_I8 * DT_F16 scale` mmap or `DT_F16`).
4. `key_normed = grouped_rmsnorm(key_proj(emb), norm_key, group=H)` (`[T, C, H]`), `value = value_proj(emb)` (`[T, H]`), `query_normed = grouped_rmsnorm(hyper, norm_query, group=H)` (`[T, C, H]`).
5. `g[s] = sum_j(key_normed[s, j] * query_normed[s, j]) / sqrt(H)`; `g[s] = sign(g[s]) * sqrt(max(|g[s]|, 1e-6))`.
6. `gv[s, j] = sigmoid(g[s]) * value[j]` (`[T, C*H]`).
7. `gvn = grouped_rmsnorm(gv, norm_conv, group=H)`.
8. Causal dilated depthwise `Conv1d(kernel=4, dilation=3, bias=false)` + `SiLU` over `gvn` (state = last `state_len = (4-1)*3 = 9` `gvn` inputs per channel, double-buffered + rollback-logged for speculative verify!).
9. `ple_out = gv + conv_silu_out`.

### 3.3 QSA Indexer & Attention
- On every `full_attention` layer (`3, 7, ..., 39`) and `mtp.blk.0`:
  - `q, gate` from `q_proj` (`[NH * 2 * hd, H]`), `k` from `k_proj`, `v` from `v_proj`; per-head RMSNorm on `q, k`, partial RoPE on dims `0..rotary_dim-1`.
  - Indexer `idx.qk`: projects `h_norm` (`[T, H]`) -> `iq [T, inh, ihd]` + `ik_raw [T, ihd]` (`inh=4, ikvh=1, ihd=128`).
  - `iq = partial_rope(rmsnorm(iq, idx.q_norm), pos, rotary_dim)`.
  - Append `ik_raw` at `pos` in `QsaLayerCache::raw_k`. When `(pos + 1) % compress_ratio == 0` (`R = 4`), compute compressed block key `b = pos / R`:
    - `mean_k = mean(raw_k[b*R .. b*R + R - 1])`
    - `comp_k[b] = partial_rope(rmsnorm(mean_k, idx.k_norm), pos = b * R, rotary_dim)`.
  - For query position `pos`: `complete_blocks = (pos + 1) / R`, `tail_start = complete_blocks * R`.
  - If `complete_blocks <= indexer_budget / R` (i.e. `pos + 1 < (group_budget + 1) * R`, e.g. `pos <= 2050` for `budget=2048`): all causal positions `0..pos` are selected -> exact dense GQA.
  - Otherwise:
    - Score every block `b in 0..complete_blocks-1`: `score[b] = sum_{h=0}^{inh-1} max(0, dot(iq[h], comp_k[b])) / sqrt(ihd)`.
    - Select top `group_budget = indexer_budget / R` blocks (`512` blocks = `2048` tokens, largest score first, lower index on tie), plus all tail tokens `tail_start..pos` (outside budget).
    - Compute exact causal GQA softmax attention over ONLY the selected token indices -> multiply by `sigmoid(gate)` -> `o_proj`.

### 3.4 Qwen4 MTP Input Fusion
Inputs: `next_tokens [T]` and 4-stream pre-mixer `hc_hidden [T, C*H]` (from main layer 39, or chained from previous MTP step output).
1. `e_f = fc_embedding(rmsnorm(embed_tokens(next_tokens), pre_fc_norm_embedding))` (`[T, H]`)
2. `h_n = rmsnorm_full(hc_hidden, pre_fc_norm_hidden)` (`[T, C*H]`, single `C*H`-dim RMSNorm)
3. For each stream `s in 0..C-1`: `mtp_in[t, s] = e_f[t] + fc_hidden(h_n[t, s])` (`[T, C*H]`).
4. Run `mtp.blk.0` (QSA full attention + 4-stream HC + MoE + shared) -> `mtp_hc_out [T, C*H]` (returned in `out_hidden` for recursive chaining).
5. Run `mtp.hc_mixer(mtp_hc_out)` -> `[T, H]` -> `lm_head`.

## 4. `.lbt` Meta Keys & Tensor Names

### 4.1 Optional `meta` JSON Fields
- `arch`: `"qwen4"`
- `hc_count`: `4`, `hc_lowrank`: `256`
- `dn_gate_sigmoid`: `true`
- `ple_layer_ids`: `[2]`, `ngram_size`: `3`, `heads_per_ngram`: `8`, `ple_embed_dim`: `2048`, `ple_conv_kernel_size`: `4`, `ple_eos_token_id`: `248044`
- `indexer_n_heads`: `4`, `indexer_kv_heads`: `1`, `indexer_head_dim`: `128`, `indexer_compress_ratio`: `4`, `indexer_budget`: `2048`

### 4.2 `.lbt` Tensor Mapping
- Global: `tok_embeddings` (+ `.scale`), `output` (+ `.scale`), `hc_mixer.norm` (`F32 [C*H]`), `hc_mixer.down` (`[R_hc, C*H]`), `hc_mixer.up` (`[C*H, R_hc]`).
- Per layer `blk.{i}.`:
  - `attn_hc.{norm (F32), down, up, inject (F16 [C, C*H])}`, `mlp_hc.{norm, down, up, inject}`
  - Linear-attn layers: `dn.qkv`, `dn.z`, `dn.out`, `dn.a (F16)`, `dn.b (F16)`, `dn.conv (F32)`, `dn.A_log (F32)`, `dn.dt_bias (F32)`, `dn.norm (F32)`
  - Full-attn layers: `q`, `k`, `v`, `o`, `q_norm (F32)`, `k_norm (F32)`, `idx.qk`, `idx.q_norm (F32)`, `idx.k_norm (F32)`
  - MoE + shared: `moe_gate (F16)`, `e{0..255}.{gate,up,down}` (`.q2k`/`.q3k`/`.iq3xxs`/`.iq4xs`/`.n4`), `sh_gate (F16)`, `sh.{gate,up,down}`
- PLE layer (`blk.{i}.ple.` for `i+1 in ple_layer_ids`):
  - `ple.multipliers` (`DT_U64 [ngram_size]` bit-pattern as `int64_t`)
  - `ple.head_offsets` (`DT_U64 [ngram_heads]`), `ple.head_vocab_sizes` (`DT_U64 [ngram_heads]`)
  - `ple.ngram_emb` (`DT_I8 [total_rows, head_dim]` + `ple.ngram_emb.scale` `DT_F16 [total_rows]`, or `DT_F16`)
  - `ple.key_proj`, `ple.value_proj`, `ple.norm_key (F32)`, `ple.norm_query (F32)`, `ple.norm_conv (F32)`, `ple.conv (F32 [C*H, conv_k])`
- MTP block (`mtp.`):
  - `mtp.pre_fc_norm_embedding (F32 [H])`, `mtp.pre_fc_norm_hidden (F32 [C*H])`, `mtp.fc_emb`, `mtp.fc_hid`
  - `mtp.blk.0.{attn_hc,mlp_hc,q,k,v,o,q_norm,k_norm,idx.*,moe_gate,e*,sh*}`
  - `mtp.hc_mixer.{norm,down,up}`
