#!/usr/bin/env python3
"""Gate 2C: Verify C++ veltra-qwen4-parity vs official PyTorch Qwen4 golden references."""
import os
import subprocess
import sys
import numpy as np

# usage: verify_qwen4_parity.py REF_DIR [path/to/veltra-qwen4-parity]
# REF_DIR holds tiny_qwen4_f16.lbt (a tiny Qwen4 + MTP model in the Veltra format) and the golden outputs of the Hugging Face reference
# implementation (golden_short.npz, golden_inc.npz, golden_long.npz). The generator of these files needs the reference modeling code
# and is not part of this repository.
if len(sys.argv) < 2:
    sys.exit(__doc__ and "usage: verify_qwen4_parity.py REF_DIR [veltra-qwen4-parity binary]")
REF_DIR = sys.argv[1]
BIN = sys.argv[2] if len(sys.argv) > 2 else os.path.join("build", "veltra-qwen4-parity")
LBT = os.path.join(REF_DIR, "tiny_qwen4_f16.lbt")

def cos_sim(a, b):
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

def run_bin(tok_bin, mode, kv, out_bin, arg=24):
    subprocess.run([BIN, LBT, tok_bin, mode, kv, out_bin, str(arg)], check=True)

def check_logits(name, got, ref, min_cos=0.9999, max_diff_tol=5e-3):
    cos_min = min(cos_sim(got[i], ref[i]) for i in range(len(ref)))
    md = float(np.max(np.abs(got - ref)))
    t1 = int(np.sum(got.argmax(-1) == ref.argmax(-1)))
    ok = cos_min >= min_cos and md <= max_diff_tol and t1 == len(ref)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: n={len(ref)} min_cos={cos_min:.6f} max_diff={md:.3e} top1={t1}/{len(ref)}")
    return ok

def main():
    gs = np.load(os.path.join(REF_DIR, "golden_short.npz"))
    gi = np.load(os.path.join(REF_DIR, "golden_inc.npz"))
    gl = np.load(os.path.join(REF_DIR, "golden_long.npz"))
    V = gs["logits"].shape[-1]

    tok_short_bin = os.path.join(REF_DIR, "tok_short.i32")
    tok_long_bin = os.path.join(REF_DIR, "tok_long.i32")
    gs["tokens"].astype(np.int32).tofile(tok_short_bin)
    gl["tokens"].astype(np.int32).tofile(tok_long_bin)

    ok_all = True

    # 1. Short T=32 F32 KV
    out_sf = os.path.join(REF_DIR, "cpp_short_f32.bin")
    run_bin(tok_short_bin, "full", "f32", out_sf)
    cpp_sf = np.fromfile(out_sf, np.float32).reshape(len(gs["tokens"]), V)
    ok_all &= check_logits("short_f32 vs PyTorch", cpp_sf, gs["logits"], 0.9999, 5e-3)

    # 2. Short T=32 Int8 KV
    out_si = os.path.join(REF_DIR, "cpp_short_i8.bin")
    run_bin(tok_short_bin, "full", "i8", out_si)
    cpp_si = np.fromfile(out_si, np.float32).reshape(len(gs["tokens"]), V)
    ok_all &= check_logits("short_i8 vs PyTorch", cpp_si, gs["logits"], 0.999, 5e-2)

    # 3. Incremental prefill 24 + 8 single-token steps (F32)
    out_inc = os.path.join(REF_DIR, "cpp_inc_f32.bin")
    run_bin(tok_short_bin, "inc", "f32", out_inc, 24)
    cpp_inc = np.fromfile(out_inc, np.float32).reshape(len(gs["tokens"]), V)
    ok_all &= check_logits("inc_f32 vs PyTorch inc", cpp_inc, gi["logits"], 0.9999, 5e-3)
    ok_all &= check_logits("inc_f32 vs cpp short_f32", cpp_inc, cpp_sf, 0.999999, 1e-4)

    # 4. Speculative partial-accept rollback (corrupt chain after 3 tokens, rollback & verify)
    out_rb = os.path.join(REF_DIR, "cpp_rb_f32.bin")
    run_bin(tok_short_bin, "rollback", "f32", out_rb)
    cpp_rb = np.fromfile(out_rb, np.float32).reshape(len(gs["tokens"]) - 23, V)
    rb_diff = float(np.max(np.abs(cpp_rb - cpp_sf[23:])))
    rb_ok = rb_diff <= 1e-5
    print(f"[{'PASS' if rb_ok else 'FAIL'}] rollback_f32 vs clean short_f32[23:]: max_diff={rb_diff:.3e}")
    ok_all &= rb_ok

    # 5. Long T=2500 (QSA top-512 block indexer active at pos >= 2048!)
    out_lf = os.path.join(REF_DIR, "cpp_long_f32.bin")
    run_bin(tok_long_bin, "full", "f32", out_lf)
    cpp_lf = np.fromfile(out_lf, np.float32).reshape(len(gl["tokens"]), V)
    spos = gl["sample_pos"]
    ok_all &= check_logits("long_f32 (T=2500, QSA sparse active) vs PyTorch", cpp_lf[spos], gl["logits"], 0.9999, 5e-3)

    # Also test Long T=2500 with Int8 KV!
    out_li = os.path.join(REF_DIR, "cpp_long_i8.bin")
    run_bin(tok_long_bin, "full", "i8", out_li)
    cpp_li = np.fromfile(out_li, np.float32).reshape(len(gl["tokens"]), V)
    ok_all &= check_logits("long_i8 (T=2500, QSA sparse active) vs PyTorch", cpp_li[spos], gl["logits"], 0.999, 5e-2)

    # 6. MTP 3-step chained parity
    out_mtp = os.path.join(REF_DIR, "cpp_mtp_f32.bin")
    run_bin(tok_short_bin, "mtp", "f32", out_mtp)
    cpp_mtp = np.fromfile(out_mtp, np.float32).reshape(3, V)
    cpp_mtp_ids = np.fromfile(out_mtp + ".ids.bin", np.int32)
    ref_mtp_ids = gs["mtp_step_ids"]
    ids_ok = np.array_equal(cpp_mtp_ids, ref_mtp_ids)
    print(f"[{'PASS' if ids_ok else 'FAIL'}] mtp_ids: cpp={cpp_mtp_ids.tolist()} ref={ref_mtp_ids.tolist()}")
    ok_all &= ids_ok
    ok_all &= check_logits("mtp_f32 logits vs PyTorch", cpp_mtp, gs["mtp_step_logits"], 0.9999, 5e-3)

    if not ok_all:
        sys.exit(1)
    print("ALL QWEN4 PARITY GATES PASSED!")

if __name__ == "__main__":
    main()
