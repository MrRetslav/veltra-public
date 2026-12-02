#!/usr/bin/env python3
"""Offline self-test: metric maths against hand-computed values, and the whole pipeline (build -> dump -> compare -> gate -> choose) with a fake
engine, so it runs anywhere in seconds:  python test_autoquant.py"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import autoquant as aq  # noqa: E402

V, T = 40, 300


def base_logits():
    return np.random.default_rng(1).normal(0, 3, (T, V)).astype(np.float32)


def test_metrics():
    d = tempfile.mkdtemp()
    ids = list(np.random.default_rng(2).integers(0, V, T))
    r = base_logits(); r.tofile(os.path.join(d, "r.bin"))
    r.tofile(os.path.join(d, "same.bin"))
    m = aq.compare_logits(os.path.join(d, "r.bin"), os.path.join(d, "same.bin"), ids)
    assert abs(m["kl"]) < 1e-9 and m["top1"] == 1.0 and abs(m["ppl_ref"] - m["ppl_var"]) < 1e-9, m
    # a known KL: ref = softmax([0, 0]) uniform, var = softmax([log 3, 0]) = [.75, .25]  -> KL = .5 ln(.5/.75) + .5 ln(.5/.25)
    ref = np.zeros((20, 2), np.float32); var = np.zeros((20, 2), np.float32); var[:, 0] = math.log(3)
    ref.tofile(os.path.join(d, "a.bin")); var.tofile(os.path.join(d, "b.bin"))
    m = aq.compare_logits(os.path.join(d, "a.bin"), os.path.join(d, "b.bin"), [0] * 20, skip=2)
    want = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
    assert abs(m["kl"] - want) < 1e-6, (m["kl"], want)
    bad = np.zeros((20, 3), np.float32); bad.tofile(os.path.join(d, "c.bin"))
    try:
        aq.compare_logits(os.path.join(d, "a.bin"), os.path.join(d, "c.bin"), [0] * 20)
        raise AssertionError("size mismatch must raise")
    except ValueError:
        pass
    print("metrics ok")


FAKE_GEN = '''
import sys, numpy as np
a = sys.argv[1:]; g = lambda k: a[a.index(k) + 1]
noise = float(open(g("--model")).read().split()[0]); ids = g("--ids").split(",")
T, V = len(ids), %d
r = np.random.default_rng(1).normal(0, 3, (T, V)).astype(np.float32)
r[:%d] = r[:%d]
n = np.random.default_rng(7).normal(0, 1, (T, V)).astype(np.float32) * noise
(r + n).astype(np.float32).tofile(g("--dump-logits"))
''' % (V, T, T)
FAKE_BUILD = '''
import sys
noise, pad, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
open(out, "w").write(noise + " " + "x" * pad)
'''


def test_pipeline():
    w = tempfile.mkdtemp()
    open(os.path.join(w, "fake_gen.py"), "w").write(FAKE_GEN)
    open(os.path.join(w, "fake_build.py"), "w").write(FAKE_BUILD)
    os.makedirs(os.path.join(w, "work", "ids"))
    ids = np.random.default_rng(2).integers(0, V, T)
    open(os.path.join(w, "work", "ids", "t1.ids"), "w").write(",".join(map(str, ids)))
    ref = os.path.join(w, "ref.vlt"); open(ref, "w").write("0.0 ")
    py = sys.executable
    mk = lambda n, noise, pad: {"name": n, "cmd": [py, os.path.join(w, "fake_build.py"), str(noise), str(pad), "{out}"]}
    plans = {"plans": [mk("tiny_noisy", 3.0, 100), mk("small_ok", 0.05, 2000), mk("big_perfect", 0.001, 9000), mk("huge", 0.0, 400000)]}
    json.dump(plans, open(os.path.join(w, "plans.json"), "w"))
    cmd = [py, os.path.join(HERE, "autoquant.py"), "--workdir", os.path.join(w, "work"), "--plans", os.path.join(w, "plans.json"),
           "--ref-model", ref, "--veltra-gen", f'"{py}" "{os.path.join(w, "fake_gen.py")}"', "--ram-gb", "0.0004", "--gate-kl", "0.1", "--gate-top1", "0.9"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    rep = json.load(open(os.path.join(w, "work", "report.json")))
    st = {r["name"]: r["status"] for r in rep["results"]}
    assert st == {"tiny_noisy": "rejected", "small_ok": "pass", "big_perfect": "pass", "huge": "rejected"}, st
    assert rep["chosen"] == "small_ok", rep["chosen"]       # smallest plan that passes
    assert "size" in [r for r in rep["results"] if r["name"] == "huge"][0]["reason"]
    # resume: a second run must reuse the results and give the same answer without rebuilding
    p2 = subprocess.run(cmd, capture_output=True, text=True)
    assert "plan done earlier" in p2.stdout and json.load(open(os.path.join(w, "work", "report.json")))["chosen"] == "small_ok"
    print("pipeline ok:", st)


if __name__ == "__main__":
    test_metrics()
    test_pipeline()
    print("ALL OK")
