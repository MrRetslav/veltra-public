#!/usr/bin/env python3
"""Convert a published EAGLE-3 draft head (safetensors, bf16) into the EGL1 file that --apex / --apex-exact use (engine/apex_eagle.h).

Every 2D weight becomes nibble-INT4 (.n4 layout, one scale per 128 columns, plain rounding to the levels (j - 7.5): no calibration data,
no training); norms are stored as f32 and the draft-to-target vocabulary map d2t as int32. Veltra does not ship drafter weights.

Drafter used for the APEX measurements (Qwen3-30B-A3B-Instruct-2507; licence: MIT, as stated on its model card):
  https://huggingface.co/lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex   revision d1ac703a537d2b8a5b748d4f5f8ca7e97efe9214
  model.safetensors sha256 2615281348ed0b331ca14406c48cb4a05f372052d9ede286a86906543cd13972
  -> output sha256 2f9431345252807b4ef5fbd0f5efc1fbf1efaed42f9f32dc02fe905b8eda65ca (97,369,280 bytes)

usage:
  pip install numpy torch safetensors huggingface_hub
  huggingface-cli download lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex --revision d1ac703a537d2b8a5b748d4f5f8ca7e97efe9214 \
      --local-dir eagle3-qwen3-30b-a3b
  python scripts/eagle_convert.py eagle3-qwen3-30b-a3b MODEL_NAME.egl     # MODEL_NAME = your model file name without .vlt / .lbt
Put the .egl next to the model file (found automatically) or pass --apex-eagle FILE. Peak RAM about 2 GB, a few minutes on one core.
"""
import os, struct, sys
import numpy as np
import torch
from safetensors import safe_open

NAMES = {"fc": "fc.weight", "q": "midlayer.self_attn.q_proj.weight", "k": "midlayer.self_attn.k_proj.weight", "v": "midlayer.self_attn.v_proj.weight",
         "o": "midlayer.self_attn.o_proj.weight", "gate": "midlayer.mlp.gate_proj.weight", "up": "midlayer.mlp.up_proj.weight", "down": "midlayer.mlp.down_proj.weight",
         "lm_head": "lm_head.weight"}
VECS = {"input_layernorm": "midlayer.input_layernorm.weight", "hidden_norm": "midlayer.hidden_norm.weight",
        "post_attention_layernorm": "midlayer.post_attention_layernorm.weight", "norm": "norm.weight"}


def n4(w):
    rows, cols = w.shape
    assert cols % 128 == 0
    rp = (rows + 63) // 64 * 64
    w = np.concatenate([w, np.zeros((rp - rows, cols), np.float32)]) if rp != rows else w
    nt = cols // 128
    g = w.reshape(rp, nt, 128)
    s = np.abs(g).max(-1) / 7.5
    s[s == 0] = 1.0
    j = np.clip(np.floor(g / s[..., None] + 8.0), 0, 15).astype(np.uint8)   # nearest level of s * (j - 7.5)
    by = j[..., :64] | (j[..., 64:] << 4)                                   # [rows, tile, 64]
    err = float(np.sqrt((((j - 7.5) * s[..., None] - g) ** 2).sum() / (g ** 2).sum()))
    data = by.reshape(rp // 64, 64, nt, 64).transpose(0, 2, 1, 3)           # [rb, tile, row, 64]
    gs = (0.5 * s).astype(np.float32).reshape(rp // 64, 64, nt).transpose(0, 2, 1)
    return rows, cols, np.ascontiguousarray(data).tobytes(), np.ascontiguousarray(gs).tobytes(), err


def main():
    src, out = sys.argv[1], sys.argv[2]
    f = safe_open(os.path.join(src, "model.safetensors"), "pt")
    ents = []
    for k, name in NAMES.items():
        rows, cols, d, gs, err = n4(f.get_tensor(name).float().numpy())
        print(f"{k:8s} {rows}x{cols} {len(d) / 1e6:.1f} MB rel_rmse {err:.3f}")
        ents.append((k + ".n4", 0, rows, cols, d))
        ents.append((k + ".gs", 1, rows, cols, gs))
    for k, name in VECS.items():
        v = f.get_tensor(name).float().numpy()
        ents.append((k, 1, v.size, 1, v.astype(np.float32).tobytes()))
    d2t = f.get_tensor("d2t").numpy().astype(np.int32)
    ents.append(("d2t", 2, d2t.size, 1, d2t.tobytes()))
    off = 8 + len(ents) * (64 + 16 + 16)
    head, blobs = b"EGL1" + struct.pack("<I", len(ents)), []
    for name, ty, rows, cols, d in ents:
        off = (off + 63) // 64 * 64
        head += struct.pack("<64sIIIIQQ", name.encode(), ty, rows, cols, 0, off, len(d))
        blobs.append((off, d))
        off += len(d)
    with open(out, "wb") as g:
        g.write(head)
        for o, d in blobs:
            g.write(b"\0" * (o - g.tell()))
            g.write(d)
    print("wrote", out, os.path.getsize(out) / 1e6, "MB")


if __name__ == "__main__":
    main()
