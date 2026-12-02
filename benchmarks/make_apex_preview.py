#!/usr/bin/env python3
"""Draws docs/assets/apex_preview.png (light) and apex_preview_dark.png: decode speed of llama.cpp, Veltra, Pareto and the APEX release candidate.

Inputs, no number is typed in here: results/battle_3way.json (median over the three prompt lengths) and results/apex_rc_preview.json.

  python3 benchmarks/make_apex_preview.py --results benchmarks/results --out docs/assets
"""
import argparse
import json
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartlib import round_bars, tag  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

battle = json.load(open(os.path.join(a.results, "battle_3way.json"), encoding="utf-8"))
apex = json.load(open(os.path.join(a.results, "apex_rc_preview.json"), encoding="utf-8"))
E = {e["id"]: e for e in battle["entries"]}
median = lambda i: statistics.median(statistics.median(E[i]["speed"][c]["decode_all"]) for c in ("ctx0", "ctx500", "ctx2000"))
ROWS = [("llama.cpp", median("llamacpp"), "#00b894", False), ("Veltra", median("veltra"), "#257de0", False),
        ("Veltra Pareto (beta)", median("veltra-pm"), "#f47230", True), ("Veltra APEX (preview)", apex["decode_tok_s_geomean"], "#7a63c9", True)]
BASE = ROWS[0][1]
NOTE = "Qwen3-30B-A3B  ·  %s, CPU only, 8 threads  ·  APEX: separate run" % battle["hardware"].split(" (")[0]


def draw(dark, path):
    ink, ink2 = ("#f0f3f6", "#9da7b3") if dark else ("#16181d", "#5b6270")
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5, "text.color": ink, "xtick.color": ink2, "ytick.color": ink,
                         "axes.edgecolor": to_rgba(ink2, 0.45), "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True, "svg.fonttype": "path"})
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ys = list(range(len(ROWS)))[::-1]
    bars = []
    for y, (name, v, color, hazy) in zip(ys, ROWS):
        kw = {"facecolor": to_rgba(color, 0.42), "edgecolor": color, "linestyle": (0, (3, 2)), "linewidth": 1.1} if hazy else {"facecolor": color, "linewidth": 0}
        bars += ax.barh(y, v, height=0.58, **kw)
        label = "%.1f" % v if name == "llama.cpp" else "%.1f  ·  %.1fx" % (v, v / BASE)
        ax.text(v + 0.5, y, label, va="center", fontsize=11, fontweight="bold" if "APEX" in name else "normal")
    tag(bars, "right")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in ROWS], fontsize=11)
    ax.set_xlim(0, 44)
    ax.set_xticks([])                                  # every bar carries its value: no axis numbers to collide with the labels
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    fig.text(0.015, 0.95, "Decode speed", fontsize=18, fontweight="bold", va="top")
    fig.text(0.015, 0.86, "Tokens per second, higher is better. Multiplier: against llama.cpp.", fontsize=10.5, color=ink2, va="top")
    fig.text(0.015, 0.03, NOTE, fontsize=8.6, color=ink2, va="bottom")
    fig.subplots_adjust(left=0.2, right=0.985, top=0.74, bottom=0.17)
    round_bars(fig)
    fig.savefig(path, dpi=200, metadata={"Software": None})
    plt.close(fig)
    print("wrote", path)


draw(False, os.path.join(a.out, "apex_preview.png"))
draw(True, os.path.join(a.out, "apex_preview_dark.png"))
