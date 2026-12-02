#!/usr/bin/env python3
"""autoquant - unattended quantisation search for Veltra models, with hard quality gates.

What it does (every stage is resumable; nothing is guessed, everything is measured):
  1. preflight   tools, free disk, the RAM budget you give it
  2. tokenise    your public evaluation texts -> token ids (needs the model's tokenizer.json and `pip install tokenizers`)
  3. reference   logits of a reference model (a .vlt you give with --ref-model, or logits you dumped yourself with --ref-logits)
  4. candidates  for each plan in the plan file: build the model (a *backend* command), check size <= budget, dump logits,
                 compare with the reference: mean KL, top-1 agreement, perplexity of the variant and of the reference
  5. decision    a plan passes only if size, KL and top-1 gates all hold; the smallest passing plan wins; report.md + report.json

  python autoquant.py --workdir W --model-dir <hf dir> --texts <dir of .txt> --ref-model ref.vlt --plans plans/qwen3_moe_n4.json \
         --veltra-gen build/veltra-gen --ram-gb 48 --gate-kl 0.10 --gate-top1 0.90

Plan file (JSON): {"backend_vars": {...}, "plans": [{"name": "...", "cmd": ["python", "{python_dir}/export...", "--model", "{model_dir}", "--out", "{out}", ...]}]}
Placeholders in cmd: {model_dir} {out} {python_dir} {workdir} {threads}. The command must write the model file to {out}.

HONEST LIMITS: the reference decides what "quality" means. If the reference is itself quantised (say Q4), the KL of a 2-bit plan against it
UNDERSTATES the true loss against bf16: use the best reference you can run (or dump bf16 logits elsewhere and pass --ref-logits).
The tool never downloads or trains anything, and it never touches text you did not give it.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "python"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- metrics
def _lsm(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def compare_logits(ref_file, var_file, ids, skip=8):
    """Mean KL(ref||var), top-1 agreement, NLL of the true next token for both. Vocab size is inferred from the file size."""
    T = len(ids)
    r = np.fromfile(ref_file, dtype=np.float32)
    v = np.fromfile(var_file, dtype=np.float32)
    if r.size % T or v.size % T or r.size != v.size:
        raise ValueError(f"logit files do not match {T} positions / each other ({r.size} vs {v.size} floats)")
    V = r.size // T
    R, Q = r.reshape(T, V), v.reshape(T, V)
    n = 0; kl = 0.0; top = 0; nr = 0.0; nv = 0.0
    for lo in range(0, T - 1, 32):
        hi = min(T - 1, lo + 32)
        lr, lv = _lsm(R[lo:hi]), _lsm(Q[lo:hi])
        for i in range(lo, hi):
            if i < skip:
                continue
            a, b = lr[i - lo], lv[i - lo]
            kl += float((np.exp(a) * (a - b)).sum()); top += int(a.argmax() == b.argmax())
            nr += -float(a[ids[i + 1]]); nv += -float(b[ids[i + 1]]); n += 1
    return {"positions": n, "kl": kl / n, "top1": top / n, "ppl_ref": math.exp(nr / n), "ppl_var": math.exp(nv / n)}


def combine(parts):
    n = sum(p["positions"] for p in parts)
    w = lambda k: sum(p[k] * p["positions"] for p in parts) / n
    return {"positions": n, "kl": w("kl"), "top1": w("top1"),
            "ppl_ref": math.exp(sum(math.log(p["ppl_ref"]) * p["positions"] for p in parts) / n),
            "ppl_var": math.exp(sum(math.log(p["ppl_var"]) * p["positions"] for p in parts) / n)}


# --------------------------------------------------------------------------- stages
def run(cmd, logfile, env=None, dry=False):
    log("run:", " ".join(cmd)[:300])
    if dry:
        return 0
    with open(logfile, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    return p.returncode


def tokenise(model_dir, texts, out_dir, ctx, max_tokens, min_tokens):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    os.makedirs(out_dir, exist_ok=True)
    files = []
    for path in sorted(glob.glob(os.path.join(texts, "*.txt")) if os.path.isdir(texts) else [texts]):
        ids = tok.encode(open(path, encoding="utf-8", errors="ignore").read()).ids[:min(ctx, max_tokens)]
        if len(ids) < min_tokens:
            log("skip (too short):", path, len(ids)); continue
        o = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".ids")
        open(o, "w").write(",".join(map(str, ids)))
        files.append(o)
    if not files:
        raise SystemExit("no usable evaluation text: give --texts a directory of .txt files (public text only)")
    return files


def dump_logits(gen, model, ids_files, out_dir, threads, ctx, extra_env=None, dry=False):
    os.makedirs(out_dir, exist_ok=True)
    for f in ids_files:
        b = os.path.splitext(os.path.basename(f))[0]
        o = os.path.join(out_dir, b + ".bin")
        if os.path.exists(o) and os.path.getsize(o) > 0:
            continue
        rc = run(list(gen) + ["--model", model, "--ids", open(f).read().strip(), "--n", "0", "--threads", str(threads), "--ctx", str(ctx), "--dump-logits", o],
                 os.path.join(out_dir, b + ".log"), extra_env, dry)
        if rc != 0:
            raise RuntimeError(f"veltra-gen failed on {b} (see {out_dir}/{b}.log)")


def evaluate(ref_dir, var_dir, ids_files):
    parts = []
    for f in ids_files:
        b = os.path.splitext(os.path.basename(f))[0]
        ids = [int(t) for t in open(f).read().strip().split(",")]
        parts.append(compare_logits(os.path.join(ref_dir, b + ".bin"), os.path.join(var_dir, b + ".bin"), ids))
    return combine(parts)


def gib(path):
    return os.path.getsize(path) / 2 ** 30


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--model-dir", help="HF checkpoint dir (source weights + tokenizer.json)")
    ap.add_argument("--texts", help="directory of .txt evaluation files (PUBLIC text only), or one file")
    ap.add_argument("--ref-model", help="reference .vlt (logits are dumped from it with veltra-gen)")
    ap.add_argument("--ref-logits", help="directory with reference logits (<name>.bin per ids file), e.g. dumped from bf16 elsewhere")
    ap.add_argument("--plans", required=True)
    ap.add_argument("--veltra-gen", default="veltra-gen")
    ap.add_argument("--ram-gb", type=float, default=0, help="RAM budget: a plan's model file must stay below 80%% of it (0 = no size gate)")
    ap.add_argument("--gate-kl", type=float, default=0.10)
    ap.add_argument("--gate-top1", type=float, default=0.90)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--min-tokens", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--engine-env", action="append", default=[], help="KEY=VALUE for veltra-gen (repeatable)")
    ap.add_argument("--keep-failed", action="store_true", help="keep model files of plans that failed a gate (default: delete to save disk)")
    ap.add_argument("--dry-run", action="store_true", help="print what would run, run nothing")
    a = ap.parse_args()

    W = os.path.abspath(a.workdir); os.makedirs(W, exist_ok=True)
    plans = json.load(open(a.plans, encoding="utf-8"))
    env = dict(kv.split("=", 1) for kv in a.engine_env)
    ids_dir, ref_dir = os.path.join(W, "ids"), os.path.join(W, "ref_logits")

    # 1 preflight
    import shlex
    gen = shlex.split(a.veltra_gen, posix=(os.name != "nt"))     # may be 'python fake_gen.py' in the self-test
    gen = [g.strip('"') for g in gen]
    gen[0] = shutil.which(gen[0]) or gen[0]
    if not a.dry_run and not os.path.exists(gen[0]):
        raise SystemExit(f"veltra-gen not found: {a.veltra_gen}")
    free = shutil.disk_usage(W).free / 2 ** 30
    log(f"free disk in workdir: {free:.0f} GiB; RAM budget: {a.ram_gb or 'none'} GiB")
    size_cap = a.ram_gb * 0.8 if a.ram_gb else float("inf")

    # 2 tokenise
    if a.dry_run:
        ids_files = [os.path.join(ids_dir, "dry.ids")]
    else:
        ids_files = sorted(glob.glob(os.path.join(ids_dir, "*.ids"))) or tokenise(a.model_dir, a.texts, ids_dir, a.ctx, a.max_tokens, a.min_tokens)
    log("evaluation texts:", len(ids_files), "files")

    # 3 reference
    if a.ref_logits:
        ref_dir = a.ref_logits
    elif a.ref_model:
        dump_logits(gen, a.ref_model, ids_files, ref_dir, a.threads, a.ctx, env, a.dry_run)
    else:
        raise SystemExit("give --ref-model or --ref-logits: without a reference there is nothing to measure against")

    # 4 candidates
    results = []
    rpath = os.path.join(W, "results.json")
    done = {r["name"]: r for r in json.load(open(rpath))} if os.path.exists(rpath) else {}
    for plan in plans["plans"]:
        name = plan["name"]
        if name in done:
            log("plan done earlier:", name); results.append(done[name]); continue
        out = os.path.join(W, "models", name + ".vlt"); os.makedirs(os.path.dirname(out), exist_ok=True)
        res = {"name": name, "description": plan.get("description", "")}
        t0 = time.time()
        try:
            if not (os.path.exists(out) and os.path.getsize(out) > 0):
                sub = {"model_dir": a.model_dir or "", "out": out, "python_dir": PY_DIR, "workdir": W, "threads": str(a.threads)}
                cmd = [c.format(**sub) for c in plan["cmd"]]
                if run(cmd, os.path.join(W, "models", name + ".build.log"), None, a.dry_run) != 0:
                    raise RuntimeError("build command failed (see models/%s.build.log)" % name)
            if a.dry_run:
                results.append({**res, "status": "dry-run"}); continue
            raw = gib(out); res["size_gib"] = round(raw, 3)
            if raw > size_cap:                 # gate on the unrounded size
                res.update(status="rejected", reason=f"size {res['size_gib']} GiB > {size_cap:.1f} GiB (80% of the RAM budget)")
            else:
                vdir = os.path.join(W, "var_logits", name)
                dump_logits(gen, out, ids_files, vdir, a.threads, a.ctx, env)
                m = evaluate(ref_dir, vdir, ids_files); res.update(m)
                why = []
                if m["kl"] > a.gate_kl: why.append(f"KL {m['kl']:.3f} > {a.gate_kl}")
                if m["top1"] < a.gate_top1: why.append(f"top-1 {100 * m['top1']:.1f}% < {100 * a.gate_top1:.0f}%")
                res.update(status="rejected" if why else "pass", reason="; ".join(why))
        except Exception as e:  # a failing plan must never stop the search
            res.update(status="error", reason=str(e))
        res["seconds"] = round(time.time() - t0)
        log(f"{name}: {res['status']} {res.get('reason', '')}")
        if res["status"] != "pass" and not a.keep_failed and os.path.exists(out):
            os.remove(out)
        results.append(res)
        json.dump(results, open(rpath, "w"), indent=1)
    if a.dry_run:
        return

    # 5 decision + report
    passing = [r for r in results if r["status"] == "pass"]
    best = min(passing, key=lambda r: r["size_gib"]) if passing else None
    L = ["# autoquant report", "", f"Gates: KL <= {a.gate_kl}, top-1 >= {100 * a.gate_top1:.0f}%, size <= {size_cap:.1f} GiB. Positions scored: "
         f"{results[0].get('positions', '?') if results else '?'}. Reference: {a.ref_model or a.ref_logits}.", "",
         "| plan | status | size GiB | KL | top-1 | ppl ref | ppl var | note |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r['name']} | {r['status']} | {r.get('size_gib', '')} | {r['kl']:.4f} | {100 * r['top1']:.1f}% | {r['ppl_ref']:.2f} | {r['ppl_var']:.2f} | {r.get('reason', '')} |"
                 if "kl" in r else f"| {r['name']} | {r['status']} | {r.get('size_gib', '')} | | | | | {r.get('reason', '')} |")
    L += ["", f"**Chosen: {best['name']}** ({best['size_gib']} GiB)" if best else "**No plan passed the gates.** Loosen a gate on purpose or add plans with more bits; do not ship the closest one.",
          "", "Caveat: KL is measured against the reference above; if that reference is quantised, the real loss against bf16 is larger."]
    open(os.path.join(W, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"chosen": best["name"] if best else None, "results": results}, open(os.path.join(W, "report.json"), "w"), indent=1)
    log("report:", os.path.join(W, "report.md"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
