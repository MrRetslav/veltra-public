# Qwen3-30B-A3B streaming export (`python/export_qwen3_moe_stream.py`)

HF safetensors -> `.lbt`, layer by layer; peak RAM ~ 2 GB (never the whole model). Writer: `python/lbt_stream.py` (`LbtStreamWriter`: table + meta
region reserved up front, tensors appended, header/table/meta filled in by `close()`; same file format as `lbt_format.LbtWriter`).

```
python python/export_qwen3_moe_stream.py --model <hf_dir> --out q30b_n4.lbt [--fmt n4|mixed|i2a] [--threads 8] [--head i8|f16]
```

## Tensors (engine contract, see engine/transformer.cpp)
Per layer i: `blk.i.{attn_norm,ffn_norm,q_norm,k_norm}` F32; `blk.i.{q,k,v,o}` and `blk.i.e{e}.{gate,up,down}` as `.n4` + `.gs` (below);
`blk.i.moe_gate` F16 [E, H]. Top level: `tok_embeddings` I8 + `.scale` F16 [vocab] (meta `embed_dtype` = "i8"), UNTIED `output` I8 + `output.scale`
(`--head f16`: plain F16 `output`, then the engine uses its f16 head), `output_norm` F32, `tokenizer.json`, `tokenizer_config.json`.
Meta: as `export_lbt` (arch qwen3, rope_theta from config, eos ids from generation_config, chat_template from tokenizer_config, `bos_token_id`)
plus `num_experts, num_experts_per_tok, moe_intermediate_size, norm_topk_prob` and `grid = {version, group 128, mode, nibble, formats{fmt: n_matrices}, bpw_linear_total, rel_mse{fmt/kind: relative squared error}}`.
No `draft_layer_skip` unless `--draft-skip a,b,c` (engine then falls back to its middle-half default).

## `n4` (default, all linears)
`docs/bitplane_spec.md` section 5: `W_hat = gs[r, c//128] * (j - 7.5)`, j in 0..15, bytes via `nibble_lbt.pack_n4`. Scale search per 128-group: candidates
`clip in {1.0, .95, .9, .85, .8, .75}`, `gs = f16(clip * absmax / 7.5)`, RTN levels, keep the clip with the smallest squared error (the f16-rounded scale is the one used for rounding, so
the stored tensors are exactly what was evaluated). Random-gaussian weights: rel. MSE ~0.0100 (plain RTN ~0.0118); 4.125 bpw incl. scales.

## `i2a` (design; engine support pending) and `--fmt mixed`
INT2 asymmetric, group 128: `W_hat = q * scale + min`, q unsigned {0..3}, `scale, min` f16 per (row, 128-column tile), chosen from
`lo = mid - c*half, scale = 2*c*half/3` with `c in {1, .9, .8, .7, .6}` by MSE. Byte layout (the INT2 kernel of the development tree, not part of this repository):

| tensor | dtype | shape | content |
|---|---|---|---|
| `{base}.i2` | U8 | `[m, n]` logical; `nbytes = m*n/4` | `[group of 4 rows][tile of 128 cols][row 0..3][32 B]`, `byte[i] = q[i] \| q[32+i]<<2 \| q[64+i]<<4 \| q[96+i]<<6` (cols within the tile) |
| `{base}.i2s` | F16 | `[m/4, n/128, 4, 2]` | `[group][tile][row][scale, min]` |

Kernel math: `y[r] = sum_t (scale * sum_c q*a + min * A_t)`, `A_t` = sum of the int8 activations of tile t. Needs `m % 4 == 0` (true for all Qwen3-30B-A3B shapes), `n % 128 == 0`.
2.25 bpw incl. scales. `--fmt mixed` routes tensors through `select_fmt(args, layer, kind, mat, num_layers)` (kind = attn | expert | dense; one function to edit for
other policies); default mixed policy: everything n4 except expert matrices `--i2-mats` (default `gate,up`) in layers `--i2-layers A:B` (default `2:-2`) -> i2a.
Reference reader `unpack_i2a`; the engine does not load `.i2` yet - the loader rule would be "linear with `.i2` = INT2-asym linear".

## Cost
~50 ms per 768x2048 matrix per thread (n4 clip search, torch f32); 18 432 expert matrices + attention + head -> ~8 min on 8 threads plus I/O (reads ~61 GB bf16).
