#!/usr/bin/env python3
"""Draws the APEX detail charts (light and dark) from committed raw files, no number typed in here:

  apex_by_task      % faster than Veltra default per kind of task          <- results/raw/apex_rc/yard.json
  apex_35b          % faster than plain decoding on Qwen3.6-35B-A3B         <- results/raw/apex_rc/qwen36_35b_flags.json

  python3 benchmarks/make_apex_charts.py --results benchmarks/results --out docs/assets
"""
import argparse
import collections
import json
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartlib import round_bars, tag  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
RAW = os.path.join(a.results, "raw", "apex_rc")
PURPLE = "#7a63c9"

# ---------------------------------------------------------------- data
yard = json.load(open(os.path.join(RAW, "yard.json"), encoding="utf-8"))
by = collections.defaultdict(list)
for r in yard:
    by[(r["prompt"], r["label"])].append(r["tok_s"])
NAMES = {"code_0": "Code, short prompt", "code_500": "Code, 500-token prompt", "code_2000": "Code, 2000-token prompt", "math_0": "Math, short prompt",
         "json_0": "JSON, short prompt", "en_0": "English text, short prompt", "en_2000": "English text, 2000-token prompt",
         "nl_0": "Dutch text, short prompt", "nl_500": "Dutch text, 500-token prompt"}
tasks = []
for p, name in NAMES.items():
    if all((p, l) in by for l in ("default", "apex", "apex_exact")):
        m = {l: statistics.median(by[(p, l)]) for l in ("default", "apex", "apex_exact")}
        tasks.append((name, m, 100.0 * (m["apex"] / m["default"] - 1), 100.0 * (m["apex_exact"] / m["default"] - 1)))
tasks.sort(key=lambda t: -t[2])
reps = sorted({len(v) for v in by.values()})

f35 = json.load(open(os.path.join(RAW, "qwen36_35b_flags.json"), encoding="utf-8"))
T35 = f35["tok_s"]
P35 = ["Code: write a class", "Prose: explain a hash map", "Copy: repeat a code block", "JSON: list of 5 users"]
gain35 = {k: [100.0 * (v / p - 1) for v, p in zip(T35[k], T35["plain"])] for k in ("mtp", "apex_mtp")}


def style(dark):
    ink, ink2 = ("#f0f3f6", "#9da7b3") if dark else ("#16181d", "#5b6270")
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5, "text.color": ink, "xtick.color": ink2, "ytick.color": ink,
                         "axes.edgecolor": to_rgba(ink2, 0.45), "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True, "svg.fonttype": "path"})
    return ink, ink2


def hazy(color):
    return {"facecolor": to_rgba(color, 0.42), "edgecolor": color, "linestyle": (0, (3, 2)), "linewidth": 1.1}


def finish(fig, path):
    round_bars(fig)
    fig.savefig(path, dpi=200, metadata={"Software": None})
    plt.close(fig)
    print("wrote", path)


def by_task(dark, path):
    ink, ink2 = style(dark)
    exact_c = "#338ced" if dark else "#257de0"
    fig, ax = plt.subplots(figsize=(10, 5.6))
    n = len(tasks)
    bars = []
    for i, (name, m, g_apex, g_exact) in enumerate(tasks):
        y = n - 1 - i
        bars += ax.barh(y + 0.19, g_apex, height=0.34, **hazy(PURPLE))
        ax.text(g_apex + 1.2, y + 0.19, "+%.0f%%  ·  %.0f tok/s" % (g_apex, m["apex"]), va="center", fontsize=10, fontweight="bold")
        bars += ax.barh(y - 0.19, g_exact, height=0.34, facecolor=exact_c, linewidth=0)
        ax.text(g_exact + 1.2, y - 0.19, "+%.0f%%  ·  %.0f tok/s" % (g_exact, m["apex_exact"]), va="center", fontsize=9.5, color=ink2)
    tag(bars, "right")
    ax.set_yticks(range(n))
    ax.set_yticklabels([t[0] for t in tasks][::-1], fontsize=10.5)
    ax.set_xlim(0, max(t[2] for t in tasks) * 1.5)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    fig.text(0.015, 0.965, "APEX gain by kind of task", fontsize=18, fontweight="bold", va="top")
    fig.text(0.015, 0.905, "Percent faster than Veltra default on the same machine, same session, same model file. Tokens per second next to it.", fontsize=10.5, color=ink2, va="top")
    fig.legend(handles=[Patch(label="--apex (changes answers)", **hazy(PURPLE)), Patch(label="--apex-exact (same tokens as --pareto-max)", facecolor=exact_c, linewidth=0)],
               loc="upper left", bbox_to_anchor=(0.008, 0.865), ncol=2, frameon=False, fontsize=9.5, handlelength=1.0, handleheight=1.0, labelcolor=ink)
    fig.text(0.015, 0.025, "Qwen3-30B-A3B  ·  AMD Ryzen 9 3900, CPU only, 8 threads  ·  %s per prompt, medians; all settings measured back to back"
             % ("%d-%d repetitions" % (min(reps), max(reps)) if min(reps) != max(reps) else "%d repetitions" % reps[0]), fontsize=8.6, color=ink2, va="bottom")
    fig.subplots_adjust(left=0.25, right=0.985, top=0.80, bottom=0.10)
    finish(fig, path)


def qwen35(dark, path):
    ink, ink2 = style(dark)
    exact_c = "#338ced" if dark else "#257de0"
    fig, ax = plt.subplots(figsize=(10, 4.6))
    n = len(P35)
    bars = []
    for i, name in enumerate(P35):
        y = n - 1 - i
        bars += ax.barh(y + 0.19, gain35["apex_mtp"][i], height=0.34, **hazy(PURPLE))
        ax.text(gain35["apex_mtp"][i] + 2, y + 0.19, "+%.0f%%  ·  %.0f tok/s" % (gain35["apex_mtp"][i], T35["apex_mtp"][i]), va="center", fontsize=10, fontweight="bold")
        bars += ax.barh(y - 0.19, gain35["mtp"][i], height=0.34, facecolor=exact_c, linewidth=0)
        ax.text(gain35["mtp"][i] + 2, y - 0.19, "+%.0f%%  ·  %.0f tok/s" % (gain35["mtp"][i], T35["mtp"][i]), va="center", fontsize=9.5, color=ink2)
    tag(bars, "right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(P35[::-1], fontsize=10.5)
    ax.set_xlim(0, max(gain35["apex_mtp"]) * 1.5)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    fig.text(0.015, 0.95, "Qwen3.6-35B-A3B: about 2x with APEX", fontsize=18, fontweight="bold", va="top")
    fig.text(0.015, 0.865, "Percent faster than plain decoding of the same model (plain: %.1f tok/s median). Tokens per second next to it." % statistics.median(T35["plain"]),
             fontsize=10.5, color=ink2, va="top")
    fig.legend(handles=[Patch(label="--apex --mtp 1 (changes answers)", **hazy(PURPLE)), Patch(label="--mtp 1 (exact, same tokens as plain)", facecolor=exact_c, linewidth=0)],
               loc="upper left", bbox_to_anchor=(0.008, 0.80), ncol=2, frameon=False, fontsize=9.5, handlelength=1.0, handleheight=1.0, labelcolor=ink)
    fig.text(0.015, 0.03, "Hybrid DeltaNet + MoE, 35B / 3B active  ·  AMD Ryzen 9 3900, CPU only, 8 threads  ·  one repetition per prompt, 128 new tokens, greedy",
             fontsize=8.6, color=ink2, va="bottom")
    fig.subplots_adjust(left=0.25, right=0.985, top=0.70, bottom=0.12)
    finish(fig, path)


for dark, suffix in ((False, ""), (True, "_dark")):
    by_task(dark, os.path.join(a.out, "apex_by_task%s.png" % suffix))
    qwen35(dark, os.path.join(a.out, "apex_35b%s.png" % suffix))
