#!/usr/bin/env python3
"""Vision sidecar exporter: unsloth mmproj GGUF (Qwen4-35B-A3B) -> Veltra `*.visual.vlt`.

The main .vlt (export_qwen4_stream.py) drops the vision tower on purpose ("Vision tower dropped").
This script packages JUST the tower (447M params) as a sidecar container that the engine loads
next to the main model (`<main-stem>.visual.vlt`, or --visual / VELTRA_VISUAL).

Source: the mmproj-BF16.gguf that ships with the Qwen4 GGUFs (llama.cpp naming, verified against
llama.cpp v1.1.1 tools/mtmd/models/qwen3vl.cpp — projector_type qwen3vl_merger):
  v.patch_embd.weight / .weight.1  (16,16,3,1152) F32   conv2d taps of Conv3d(k=(2,16,16)); image = tap0(x)+tap1(x)
  v.patch_embd.bias                (1152,)        F32
  v.position_embd.weight           (1152,2304)    F32   learned 48x48 table, bilinear-interpolated (align corners)
  v.blk.N.ln1/ln2.weight|bias      (1152,)        F32
  v.blk.N.attn_qkv.weight          (1152,3456)    BF16  y = x @ W^T; GGUF dims reversed vs PyTorch:
                        flat memory = PyTorch [out=3456][in=1152], split q|k|v each 16*72
  v.blk.N.attn_qkv.bias            (3456,)        F32
  v.blk.N.attn_out.weight          (1152,1152)    BF16
  v.blk.N.attn_out.bias            (1152,)        F32
  v.blk.N.ffn_up.weight            (1152,4304)    BF16
  v.blk.N.ffn_up.bias              (4304,)        F32
  v.blk.N.ffn_down.weight          (4304,1152)    BF16
  v.blk.N.ffn_down.bias            (1152,)        F32
  v.post_ln.weight|bias            (1152,)        F32   merger input norm (per patch)
  mm.0.weight|bias                 (4608,4608)    BF16  merger fc1 (2x2 group of 4*1152 -> 4608), GELU tanh
  mm.2.weight|bias                 (4608,2048)    BF16  merger fc2 -> text hidden

Stored tensor names (engine/vision.cpp reads these):
  vis.patch_w0, vis.patch_w1 (16,16,3,1152) F32; vis.patch_b (1152) F32
  vis.pos (1152,2304) F32; vis.post_ln_w/b; vis.mm0_w/b; vis.mm2_w/b
  vis.blk.N.{ln1_w,ln1_b,ln2_w,ln2_b,qkv_w,qkv_b,o_w,o_b,up_w,up_b,down_w,down_b}

Meta JSON key "vision" carries everything engine/vision.cpp needs (dims, token ids, preprocessor
limits mirroring llama.cpp mtmd qwen3vl: factor 32, round-half-even, min 8*1024, max 4096*1024 px,
bicubic Pillow-style resize, mean/std 0.5, LN eps 1e-6, rope theta 10000).

Usage (in veltra-tools image or any python with gguf + numpy):
  python3 export_qwen4_visual.py --mmproj /m/mmproj-BF16.gguf --out /out/qwen4-35b-a3b-q4kxl.visual.vlt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lbt_format as lbt  # noqa: E402

# name in mmproj -> (stored name, dtype override or None = keep source dtype)
MAP = {
    "v.patch_embd.weight": "vis.patch_w0",
    "v.patch_embd.weight.1": "vis.patch_w1",
    "v.patch_embd.bias": "vis.patch_b",
    "v.position_embd.weight": "vis.pos",
    "v.post_ln.weight": "vis.post_ln_w",
    "v.post_ln.bias": "vis.post_ln_b",
    "mm.0.weight": "vis.mm0_w",
    "mm.0.bias": "vis.mm0_b",
    "mm.2.weight": "vis.mm2_w",
    "mm.2.bias": "vis.mm2_b",
}
for n in range(27):
    src = f"v.blk.{n}."
    MAP[src + "ln1.weight"] = f"vis.blk.{n}.ln1_w"
    MAP[src + "ln1.bias"] = f"vis.blk.{n}.ln1_b"
    MAP[src + "ln2.weight"] = f"vis.blk.{n}.ln2_w"
    MAP[src + "ln2.bias"] = f"vis.blk.{n}.ln2_b"
    MAP[src + "attn_qkv.weight"] = f"vis.blk.{n}.qkv_w"
    MAP[src + "attn_qkv.bias"] = f"vis.blk.{n}.qkv_b"
    MAP[src + "attn_out.weight"] = f"vis.blk.{n}.o_w"
    MAP[src + "attn_out.bias"] = f"vis.blk.{n}.o_b"
    MAP[src + "ffn_up.weight"] = f"vis.blk.{n}.up_w"
    MAP[src + "ffn_up.bias"] = f"vis.blk.{n}.up_b"
    MAP[src + "ffn_down.weight"] = f"vis.blk.{n}.down_w"
    MAP[src + "ffn_down.bias"] = f"vis.blk.{n}.down_b"

# ggml tensor_type -> lbt dtype (30 = BF16, 0 = F32)
TYPE_MAP = {0: lbt.F32, 30: lbt.BF16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmproj", required=True, help="mmproj-BF16.gguf (unsloth Qwen4-35B-A3B)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-token-id", type=int, default=248056)
    ap.add_argument("--vision-start-id", type=int, default=248053)
    ap.add_argument("--vision-end-id", type=int, default=248054)
    args = ap.parse_args()

    import gguf

    r = gguf.GGUFReader(args.mmproj)
    print(f"read {args.mmproj}: {len(r.tensors)} tensors")

    # provenance
    h = hashlib.sha256()
    with open(args.mmproj, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    src_sha = h.hexdigest()

    w = lbt.LbtWriter()
    seen = set()
    total = 0
    for t in r.tensors:
        name = MAP.get(t.name)
        if name is None:
            print(f"  skip {t.name} {tuple(t.shape)}")
            continue
        shape = tuple(int(x) for x in t.shape)
        dt = TYPE_MAP.get(int(t.tensor_type))
        if dt is None:
            raise SystemExit(f"unsupported tensor type {t.tensor_type} for {t.name}")
        nbytes = int(np.prod(shape)) * (2 if dt == lbt.BF16 else 4)
        buf = np.frombuffer(t.data, dtype=np.uint8)
        assert buf.nbytes == nbytes, (name, shape, buf.nbytes)
        if dt == lbt.BF16:
            w.add_tensor(name, buf, dt, shape)  # bytes as-is
        else:
            # F32: reinterpret the bits — add_tensor() would numerically cast a uint8 array otherwise
            w.add_tensor(name, buf.view("<f4"), dt, shape)
        seen.add(t.name)
        total += buf.nbytes
        print(f"  {t.name} {shape} -> {name} ({buf.nbytes / 2**20:.1f} MiB)")

    missing = set(MAP.values()) - {v for k, v in MAP.items() if k in seen}
    if missing:
        raise SystemExit(f"mmproj is missing tensors for: {sorted(missing)}")

    w.set_meta(
        vision={
            "arch": "qwen4vl",
            "source": os.path.basename(args.mmproj),
            "source_sha256": src_sha,
            "depth": 27,
            "hidden": 1152,
            "intermediate": 4304,
            "heads": 16,
            "head_dim": 72,
            "patch": 16,
            "spatial_merge": 2,
            "out_hidden": 2048,
            "pos_table": 48,
            "ln_eps": 1e-6,
            "rope_theta": 10000.0,
            "image_token_id": args.image_token_id,
            "vision_start_id": args.vision_start_id,
            "vision_end_id": args.vision_end_id,
            "preprocess": {
                "factor": 32,
                "min_pixels": 8 * 1024,
                "max_pixels": 4096 * 1024,
                "round_half_even": True,
                "resize": "bicubic_pillow",
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
            },
        }
    )
    info = w.write(args.out)
    print(f"wrote {args.out}: {info['tensors']} tensors, {info['bytes'] / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()