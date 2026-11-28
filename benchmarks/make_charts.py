#!/usr/bin/env python3
"""Draws the README charts from the committed measurement files only (matplotlib). No number is typed into this script: speeds, scores, memory and
sizes come from battle_3way.json, the output-head figures from apex_feasibility.json, and the same-session cross-check from the per-round raw
files (<results>/raw/ik2/speed/, skipped when a run of your own has none). It also writes improvements.json: every percentage and every
paired p-value shown in the charts. Everything about --pareto-max (BETA) is drawn translucent. The pareto_beta chart also needs
pareto_beta_laptop.json and gpu_offload_experimental.json and is skipped without them.

Every chart is written twice on a transparent background: <name>.png/.svg for light pages and <name>_dark.png/.svg for dark pages.

  python3 benchmarks/make_charts.py --results benchmarks/results --out docs/assets
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.transforms  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--theme", choices=("both", "light", "dark"), default="both")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
if a.theme == "both":   # one process per theme keeps the drawing code free of theme switching
    for theme in ("light", "dark"):
        subprocess.run([sys.executable, os.path.abspath(__file__), "--results", a.results, "--out", a.out, "--theme", theme], check=True)
    sys.exit(0)
DARK = a.theme == "dark"


def load(*parts):
    path = os.path.join(a.results, *parts)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


battle = load("battle_3way.json")
if battle is None:
    raise SystemExit("no battle_3way.json in %s (run benchmarks/assemble.py first)" % a.results)
E = {e["id"]: e for e in battle["entries"]}
HW = battle["hardware"]

# one fixed colour per engine in every chart (checked for colour-vision deficiency on a white surface; every bar also carries its value)
ORDER = ["veltra", "veltra-pm", "llamacpp", "ikllama", "ikllama-rtr"]
NAME = {"veltra": "Veltra default", "veltra-pm": "Veltra --pareto-max (beta)", "llamacpp": "llama.cpp", "ikllama": "ik_llama.cpp",
        "ikllama-rtr": "ik_llama.cpp -rtr"}
# categorical slots of a palette validated for colour-vision deficiency, stepped separately for light and dark pages; every bar carries its value
SLOTS = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b") if DARK else ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
COLOR = dict(zip(ORDER, SLOTS))
INK, INK2 = ("#f0f3f6", "#9da7b3") if DARK else ("#16181d", "#5b6270")
GRID = to_rgba(INK2, 0.18)
AXIS = to_rgba(INK2, 0.45)
SURFACE = "#0d1117" if DARK else "#ffffff"   # only for rings around markers and behind labels; the background itself is transparent
BADGE_INK = "#ffb38a" if DARK else "#8a3405"
CTX = ["ctx0", "ctx500", "ctx2000"]
BETA = "veltra-pm"   # research preview: drawn translucent with a dashed outline in every chart
BETA_LABEL = "BETA \u2014 research preview; gains depend on hardware and model"


def bar_style(i):
    if i == BETA:
        return {"facecolor": to_rgba(COLOR[i], 0.42), "edgecolor": COLOR[i], "linestyle": (0, (3, 2)), "linewidth": 1.1}
    return {"facecolor": COLOR[i], "linewidth": 0}


# transparent background; text is drawn as outlines so that it looks the same everywhere
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none", "savefig.transparent": True,
                     "legend.labelcolor": INK, "hatch.linewidth": 0.8, "svg.fonttype": "path", "svg.hashsalt": "veltra"})
speed_ids = [i for i in ORDER if E.get(i) and E[i].get("speed")]
quality = {i: E[i]["quality"] for i in ORDER if E.get(i) and E[i].get("quality")}


def decode(i, c):
    return statistics.median(E[i]["speed"][c]["decode_all"])


def pp(i, c):
    return E[i]["speed"][c]["pp_tok_s"]


def pct(x, y):
    return round(100.0 * (x / y - 1.0), 1)


def sign_test(x, y):
    """Exact two-sided sign test on the tasks that exactly one of the two runs passed."""
    fx, fy = set(quality[x]["failed"]), set(quality[y]["failed"])
    only_x, only_y = len(fy - fx), len(fx - fy)
    n = only_x + only_y
    p = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(only_x, only_y) + 1)) / 2.0 ** n) if n else 1.0
    return {"only_first_passed": only_x, "only_second_passed": only_y, "p": round(p, 4)}


def fmt_p(p):
    return "%.3f" % p if p < 0.01 else "%.2f" % p


def ctx_labels():
    ref = E[speed_ids[0]]["speed"]
    return ["%d-token prompt" % round(ref[c]["prompt_tokens"]) for c in CTX]


def same_session():
    """Default against ik_llama.cpp from the rounds that were interleaved with each other (their own Veltra default run)."""
    out = {}
    for eng in ("veltra", "ikllama", "ikllama_rtr"):
        rounds = [load("raw", "ik2", "speed", "speed_%s_r%d.json" % (eng, r)) for r in (1, 2)]
        if any(r is None for r in rounds):
            return None
        out[eng] = {c: {"decode_tok_s": round(statistics.median([x for r in rounds for x in r["contexts"][c]["decode_all"]]), 2),
                        "pp_tok_s": round(statistics.median([r["contexts"][c]["pp_tok_s"] for r in rounds]), 2)} for c in CTX}
    return out


SAME = same_session()
loads = [x for i in speed_ids for x in E[i].get("speed_load", [])]
reps = len(E[speed_ids[0]]["speed"]["ctx0"]["decode_all"])
RUN_NOTE = ("%s. %d repetitions per engine and prompt length, 128 new tokens, greedy; bars are medians." % (HW, reps))
FILE_NOTE = ("Model files differ: llama.cpp and ik_llama.cpp ran a GGUF with higher-precision attention; Veltra ran its own file (same "
             "expert weights, mostly 3-bit q/o attention, int8 output head and embeddings). Part of the speed difference comes from the file.")


def score_note():
    if not all(i in quality for i in ("veltra", "veltra-pm", "llamacpp", "ikllama")):
        return ""
    s = {i: quality[i]["passed"] for i in quality}
    return ("The GGUF engines answered more of the %d tasks correctly: %d (llama.cpp) and %d (ik_llama.cpp) against %d (Veltra default) and "
            "%d (--pareto-max). --pareto-max is a beta research preview, off by default; it changes answers." % (quality["veltra"]["total"], s["llamacpp"], s["ikllama"], s["veltra"],
                                                                 s["veltra-pm"]))


def foot_lines():
    """Two short lines under every speed chart: what was measured, and what has to be read next to it. The details are in the README."""
    q = {i: quality[i]["passed"] for i in quality}
    lines = ["Qwen3-30B-A3B  \u00b7  %s, CPU only, 8 threads  \u00b7  the engines run different model files" % HW.split(" (")[0]]
    if all(i in q for i in ("veltra", "veltra-pm", "llamacpp", "ikllama")):
        lines.append("Tasks passed of %d: Veltra %d, llama.cpp %d, ik_llama.cpp %d  \u00b7  --pareto-max (beta) %d, changes answers"
                     % (quality["veltra"]["total"], q["veltra"], q["llamacpp"], q["ikllama"], q["veltra-pm"]))
    return lines


def caption(fig, notes, width=150):
    """Writes the footnote below the plot; returns the height in inches that it needs."""
    lines = []
    for n in notes:
        if n:
            lines += textwrap.wrap(n, width)
    h = fig.get_size_inches()[1]
    fig.text(0.015, 0.1 / h, "\n".join(lines), ha="left", va="bottom", fontsize=8.6, color=INK2, linespacing=1.6)
    return 0.165 * len(lines) + 0.14


def frame(fig, title, subtitle, notes, left=0.07, right=0.985, legend=None, ncol=5, width=150, **adjust):
    w, h = fig.get_size_inches()
    cap = caption(fig, notes, width)
    fig.text(0.015, 1 - 0.10 / h, title, ha="left", va="top", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.015, 1 - 0.52 / h, subtitle, ha="left", va="top", fontsize=10.5, color=INK2)
    top = 1.15
    if legend:
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.008, 1 - 0.80 / h), ncol=ncol, frameon=False, fontsize=9.5,
                   handlelength=1.0, handleheight=1.0, columnspacing=1.6)
        top = 1.55
    fig.subplots_adjust(left=left, right=right, top=1 - top / h, bottom=(cap + 0.5) / h, **adjust)


def tag(artists, direction):
    """Marks bars whose far end gets rounded when the figure is saved: "up" for columns, "right" for horizontal bars."""
    for r in artists:
        r.set_gid(direction)


def round_bars(fig):
    """Replaces the tagged rectangles by shapes with two rounded corners at the data end; the baseline end stays square."""
    fig.canvas.draw()
    radius = 5.0 * fig.dpi / 100.0
    for ax in fig.axes:
        for r in [x for x in ax.patches if isinstance(x, Rectangle) and x.get_gid() in ("up", "right")]:
            x, y, w, h = r.get_x(), r.get_y(), r.get_width(), r.get_height()
            if w == 0 or h == 0:
                continue
            (x0, y0), (x1, y1) = ax.transData.transform([(x, y), (x + w, y + h)])
            lo_x, hi_x, lo_y, hi_y = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
            q = min(radius, (hi_x - lo_x) / 2, (hi_y - lo_y) / 2)
            if r.get_gid() == "up" and h > 0:
                v = [(lo_x, lo_y), (lo_x, hi_y - q), (lo_x, hi_y), (lo_x + q, hi_y), (hi_x - q, hi_y), (hi_x, hi_y), (hi_x, hi_y - q),
                     (hi_x, lo_y), (lo_x, lo_y)]
            elif r.get_gid() == "up":   # a negative column: round the bottom
                v = [(lo_x, hi_y), (lo_x, lo_y + q), (lo_x, lo_y), (lo_x + q, lo_y), (hi_x - q, lo_y), (hi_x, lo_y), (hi_x, lo_y + q),
                     (hi_x, hi_y), (lo_x, hi_y)]
            else:
                v = [(lo_x, hi_y), (hi_x - q, hi_y), (hi_x, hi_y), (hi_x, hi_y - q), (hi_x, lo_y + q), (hi_x, lo_y), (hi_x - q, lo_y),
                     (lo_x, lo_y), (lo_x, hi_y)]
            codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
                     Path.CLOSEPOLY]
            shape = PathPatch(Path(ax.transData.inverted().transform(v), codes), transform=ax.transData, facecolor=r.get_facecolor(),
                              edgecolor=r.get_edgecolor(), linewidth=r.get_linewidth(), linestyle=r.get_linestyle(), hatch=r.get_hatch(),
                              zorder=r.get_zorder())
            r.remove()
            ax.add_patch(shape)


def save(fig, name):
    round_bars(fig)
    if DARK:
        name += "_dark"
    for ext in ("png", "svg"):
        meta = {"Date": None} if ext == "svg" else {"Software": None}
        fig.savefig(os.path.join(a.out, "%s.%s" % (name, ext)), dpi=200, metadata=meta)
    plt.close(fig)
    print("wrote", name)


def engine_legend(ids):
    return [Patch(label=NAME[i] + (": changes answers" if i == BETA else ""), **bar_style(i)) for i in ids]


def grouped_bars(ax, ids, value, spread=None):
    w = 0.84 / len(ids)
    top = 0.0
    for n, i in enumerate(ids):
        for j, c in enumerate(CTX):
            x, v = j - 0.42 + w * (n + 0.5), value(i, c)
            tag(ax.bar(x, v, w - 0.026, **bar_style(i)), "up")
            hi = v
            if spread:
                lo, hi = spread(i, c)
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=to_rgba(INK, 0.5), elinewidth=0.9, capsize=2, capthick=0.9)
            top = max(top, hi)
            ax.annotate("%.1f" % v if v < 40 else "%.0f" % v, (x, hi), textcoords="offset points", xytext=(0, 3), ha="center",
                        va="bottom", fontsize=9.5, color=INK, fontweight="bold" if i.startswith("veltra") else "normal")
    ax.set_xticks(range(len(CTX)))
    ax.set_xticklabels(ctx_labels())
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, top * 1.12)
    ax.grid(axis="y")


# 1) decode speed
cross = "llama.cpp and ik_llama.cpp come from two sessions on the same machine." if SAME else ""
fig, ax = plt.subplots(figsize=(10, 5.4))
grouped_bars(ax, speed_ids, decode, spread=lambda i, c: (min(E[i]["speed"][c]["decode_all"]), max(E[i]["speed"][c]["decode_all"])))
ax.set_yticklabels([])
ax.grid(False)
ax.tick_params(axis="y", length=0)
frame(fig, "Decode speed", "Tokens per second, higher is better. Medians; thin lines show the slowest and fastest repetition.", foot_lines(),
      left=0.02, legend=engine_legend(speed_ids), ncol=3)
save(fig, "decode_speed")

# 2) prompt processing
fig, ax = plt.subplots(figsize=(10, 5.4))
grouped_bars(ax, speed_ids, pp)
ax.set_yticklabels([])
ax.grid(False)
ax.tick_params(axis="y", length=0)
frame(fig, "Prompt processing", "Prompt tokens read per second, higher is better. Medians.", foot_lines(), left=0.02,
      legend=engine_legend(speed_ids), ncol=3)
save(fig, "prompt_processing")

# 3) improvement in percent
improvements = {"source": "computed by benchmarks/make_charts.py from battle_3way.json and raw/ik2/speed/; percent = (Veltra / other - 1) * 100",
                "published_medians": {}, "same_session_default": None, "paired_sign_tests": {}}
bases = [b for b in ("llamacpp", "ikllama", "ikllama-rtr") if b in speed_ids]
modes = [m for m in ("veltra", "veltra-pm") if m in speed_ids]
for m in modes:
    for b in bases:
        improvements["published_medians"]["%s_vs_%s" % (m, b)] = {
            "decode_pct": {c: pct(decode(m, c), decode(b, c)) for c in CTX}, "pp_pct": {c: pct(pp(m, c), pp(b, c)) for c in CTX}}
if SAME:
    improvements["same_session_default"] = {
        "medians": SAME,
        **{"veltra_vs_%s" % key.replace("_", "-"): {
            "decode_pct": {c: pct(SAME["veltra"][c]["decode_tok_s"], SAME[key][c]["decode_tok_s"]) for c in CTX},
            "pp_pct": {c: pct(SAME["veltra"][c]["pp_tok_s"], SAME[key][c]["pp_tok_s"]) for c in CTX}} for key in ("ikllama", "ikllama_rtr")}}
for x, y in (("veltra", "llamacpp"), ("veltra", "ikllama"), ("veltra-pm", "llamacpp"), ("veltra-pm", "ikllama"), ("veltra-pm", "veltra")):
    if x in quality and y in quality:
        improvements["paired_sign_tests"]["%s_vs_%s" % (x, y)] = sign_test(x, y)
with open(os.path.join(a.results, "improvements.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(improvements, f, indent=2)
    f.write("\n")

cols = [b for b in ("llamacpp", "ikllama-rtr") if b in speed_ids]
if cols and modes:
    fig, axes = plt.subplots(2, len(cols), figsize=(10, 7.6), sharey="row", squeeze=False)
    for r, (key, rowname) in enumerate((("decode_pct", "Decode"), ("pp_pct", "Prompt processing"))):
        vals = [improvements["published_medians"]["%s_vs_%s" % (m, b)][key][c] for m in modes for b in cols for c in CTX]
        for k, b in enumerate(cols):
            ax = axes[r][k]
            for n, m in enumerate(modes):
                for j, c in enumerate(CTX):
                    v = improvements["published_medians"]["%s_vs_%s" % (m, b)][key][c]
                    x = j + (-0.2 if n == 0 else 0.2)
                    tag(ax.bar(x, v, 0.37, **bar_style(m)), "up")
                    ax.annotate(("%+.1f%%" % v if m == "veltra" else "%+.0f%%" % v).replace("-", "\u2212"), (x, max(v, 0)),
                                textcoords="offset points", xytext=(0, 4), ha="center", va="bottom", fontsize=12 if m == "veltra" else 10,
                                color=INK if m == "veltra" else INK2, fontweight="bold" if m == "veltra" else "normal")
            ax.axhline(0, color=AXIS, linewidth=1.0)
            ax.set_ylim(min(0.0, min(vals) - 4.0 if min(vals) < 0 else 0.0), max(vals) * 1.2)
            ax.set_xticks(range(len(CTX)))
            ax.set_xticklabels(ctx_labels(), fontsize=9)
            ax.tick_params(axis="both", length=0)
            ax.set_yticklabels([])
            ax.spines["bottom"].set_visible(False)
            ax.set_title("%s  vs %s" % (rowname, NAME[b]), fontsize=11.5, color=INK, loc="left", fontweight="bold", pad=8)
    leg = [Patch(label="Veltra standard", **bar_style("veltra"))]
    if "veltra-pm" in modes:
        leg.append(Patch(label="--pareto-max (beta, changes answers)", **bar_style("veltra-pm")))
    snote = ""
    if SAME:
        s = improvements["same_session_default"]["veltra_vs_ikllama-rtr"]
        snote = ("Standard vs -rtr in one session: decode %s, prompt %s."
                 % tuple(" / ".join("%+.1f%%" % s[key][c] for c in CTX).replace("-", "\u2212") for key in ("decode_pct", "pp_pct")))
    frame(fig, "How much faster is Veltra?", "Median speed compared with the other engine. 0% = equal, higher = Veltra faster.",
          foot_lines() + [snote], left=0.02, legend=leg, ncol=2, hspace=0.42, wspace=0.07)
    save(fig, "improvement_percent")

# 4) quality right next to speed
qids = [i for i in speed_ids]
if quality:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    ys = range(len(qids))
    for y, i in zip(ys, qids):
        v = decode(i, "ctx500")
        tag(a1.barh(y, v, 0.62, **bar_style(i)), "right")
        a1.text(v, y, "  %.1f" % v, va="center", fontsize=9.5)
        q = quality.get(i)
        if q:
            tag(a2.barh(y, q["passed"], 0.62, **bar_style(i)), "right")
            a2.text(q["passed"], y, "  %d (%.1f%%)" % (q["passed"], q["pct"]), va="center", fontsize=9.5)
        else:
            a2.text(2, y, "quality not run", va="center", fontsize=9, color=INK2, style="italic")
    a1.set_yticks(list(ys))
    a1.set_yticklabels([NAME[i] for i in qids], fontsize=10, color=INK)
    a1.invert_yaxis()
    total = next(iter(quality.values()))["total"]
    a1.set_xlim(0, max(decode(i, "ctx500") for i in qids) * 1.17)
    a2.set_xlim(0, total * 1.2)
    a2.set_xticks(range(0, total + 1, 40))
    for ax, title, unit in ((a1, "Speed", "decode tokens per second, %s" % ctx_labels()[1]),
                            (a2, "Quality", "tasks answered correctly, out of %d" % total)):
        ax.set_title(title, fontsize=12, loc="left", fontweight="bold")
        ax.set_xlabel(unit, fontsize=9)
        ax.set_xticklabels([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="both", length=0)
    frame(fig, "Speed and quality together", "--pareto-max (beta, off by default) is faster in this run, and it changes answers.", foot_lines()[:1]
          + ["A small public set of 160 tasks: it compares settings, it is not a general intelligence benchmark."], left=0.22, wspace=0.08)
    save(fig, "quality_vs_speed")

# 5) memory and footprint
mem = [i for i in ORDER if E.get(i) and E[i].get("peak_rss_gb") and E[i].get("file_bytes")]
if mem:
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10, 4.9), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    for y, i in enumerate(mem):
        v, long_run = E[i]["peak_rss_gb"], E[i].get("eval_peak_rss_gb")
        tag(a1.barh(y - 0.19, v, 0.35, **bar_style(i)), "right")
        a1.text(v, y - 0.19, " %.1f" % v, va="center", fontsize=9)
        if long_run:
            tag(a1.barh(y + 0.19, long_run, 0.35, color="none", edgecolor=COLOR[i], hatch="////", linewidth=1.0), "right")
            a1.text(long_run, y + 0.19, " %.1f" % long_run, va="center", fontsize=9)
        else:
            a1.text(0.3, y + 0.19, "160-task run not done", va="center", fontsize=8, color=INK2, style="italic")
        for ax, val, f in ((a2, (E[i].get("binary_bytes") or 0) / 1e6, " %.1f"), (a3, E[i]["file_bytes"] / 1e9, " %.2f")):
            tag(ax.barh(y, val, 0.6, **bar_style(i)), "right")
            ax.text(val, y, f % val, va="center", fontsize=9)
    for ax, title, unit, key in ((a1, "Peak RAM", "GiB (lower is better)",
                                  lambda i: max(E[i]["peak_rss_gb"], E[i].get("eval_peak_rss_gb") or 0)),
                                 (a2, "Server binary + own libraries", "MB (1 MB = 1,000,000 bytes)",
                                  lambda i: (E[i].get("binary_bytes") or 0) / 1e6),
                                 (a3, "Model file used", "GB (1 GB = 10^9 bytes)", lambda i: E[i]["file_bytes"] / 1e9)):
        ax.set_yticks(range(len(mem)))
        ax.set_yticklabels([NAME[i] for i in mem] if ax is a1 else [], fontsize=9.5, color=INK)
        ax.set_ylim(len(mem) - 0.45, -0.55)
        ax.set_xlim(0, max(key(i) for i in mem) * 1.2)
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.set_xlabel(unit, fontsize=8.5)
        ax.set_xticklabels([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="both", length=0)
    leg = [Patch(facecolor=INK2, label="RAM, solid: speed run"), Patch(facecolor="none", edgecolor=INK2, hatch="////",
                                                                      label="RAM, hatched: 160-task run")]
    frame(fig, "Memory and size", "Smaller is better.", foot_lines()[:1]
          + ["In the 160-task run llama-server keeps a prompt cache in memory by default (up to 8 GiB); without it was not measured."],
          left=0.19, legend=leg, ncol=2, wspace=0.1)
    save(fig, "memory_and_footprint")

# 6) one technique, measured on its own: screening the output head
feas = load("apex_feasibility.json")
if feas and feas.get("C_lm_head"):
    cfg = feas["C_lm_head"]["configs"]
    keys = [("unscreened", "full int8 head"), ("screen4", "4-bit screen, then exact"), ("screen2", "2-bit screen, then exact")]
    shade = [to_rgba(INK2, 0.55), to_rgba(SLOTS[0], 0.5), SLOTS[0]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for y, ((k, label), col) in enumerate(zip(keys, shade)):
        tag(a1.barh(y, cfg[k]["head_ms_per_token"], 0.6, color=col), "right")
        a1.text(cfg[k]["head_ms_per_token"], y, "  %.2f ms (%.1f%% of the token)" % (cfg[k]["head_ms_per_token"], cfg[k]["head_share_pct"]),
                va="center", fontsize=9)
        tag(a2.barh(y, cfg[k]["decode_tok_s"], 0.6, color=col), "right")
        a2.text(cfg[k]["decode_tok_s"], y, "  %.2f" % cfg[k]["decode_tok_s"], va="center", fontsize=9)
    a1.set_yticks(range(len(keys)))
    a1.set_yticklabels([label for _, label in keys], color=INK)
    a1.invert_yaxis()
    a1.set_xlim(0, max(cfg[k]["head_ms_per_token"] for k, _ in keys) * 2.0)
    a2.set_xlim(0, max(cfg[k]["decode_tok_s"] for k, _ in keys) * 1.17)
    for ax, title, unit in ((a1, "Time in the output head", "milliseconds per token (lower is better)"),
                            (a2, "Decode speed", "tokens per second (higher is better)")):
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.set_xlabel(unit, fontsize=8.8)
        ax.set_xticklabels([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="both", length=0)
    frame(fig, "Screened output head", "A separate probe with all experts: do not compare with the other charts.",
          ["Qwen3-30B-A3B  \u00b7  Ryzen 9 3900, CPU, 8 threads, shared machine  \u00b7  median of %d runs" % feas["C_lm_head"]["reps"],
           "Screening uses a probabilistic margin: no proof that it always picks the same token as the full head."],
          left=0.2, wspace=0.08)
    save(fig, "output_head")

# 7) Pareto mode (BETA): the speed gain, its quality cost, and what was measured on other hardware and models
lap = load("pareto_beta_laptop.json")
gpu = load("gpu_offload_experimental.json")
sweep = load("pareto_sweep.json")


def hazy_bar(ax, left, bottom, width, height, grow):
    """A beta bar: soft glow, translucent hatched body, crisp dashed outline. The glow only spreads sideways (grow = (dx, dy) per step), so the
    measured end of the bar stays sharp."""
    c = COLOR[BETA]
    for k in (4, 3, 2, 1):
        ax.add_patch(Rectangle((left - grow[0] * k, bottom - grow[1] * k), width + 2 * grow[0] * k, height + 2 * grow[1] * k,
                               facecolor=to_rgba(c, 0.06), linewidth=0, zorder=1.5))
    ax.add_patch(Rectangle((left, bottom), width, height, facecolor=to_rgba(c, 0.28), edgecolor=to_rgba(c, 0.6), hatch="///",
                           linewidth=0, zorder=2))
    ax.add_patch(Rectangle((left, bottom), width, height, fill=False, edgecolor=c, linestyle=(0, (3, 2)), linewidth=1.3, zorder=3))


def round_files(name):
    rounds = [load("raw", "speed", "speed_%s_r%d.json" % (name, r)) for r in (1, 2)]
    return None if any(r is None for r in rounds) else rounds


def signed(v):
    return ("%+.1f%%" % v).replace("-", "−")


def pareto_beta_chart(std_rounds, pm_rounds, raw_std, raw_pm):
    sw = {e["id"]: e for e in sweep["entries"]}
    gain = {c: pct(decode(BETA, c), decode("veltra", c)) for c in CTX}
    changed = sum(x["output"] != y["output"] for x, y in zip(raw_std["results"], raw_pm["results"]))

    # groups of rows: (header, [(row label, [gain of each round, or of the single run], reported gain, standard tok/s, pareto tok/s)])
    groups = []
    rows = []
    for c in CTX:
        per_round = [pct(p["contexts"][c]["decode_tok_s"], s["contexts"][c]["decode_tok_s"]) for s, p in zip(std_rounds, pm_rounds)]
        rows.append(("%d-token prompt" % round(E["veltra"]["speed"][c]["prompt_tokens"]), per_round, gain[c], decode("veltra", c),
                     decode(BETA, c)))
    groups.append(("Qwen3-30B-A3B (MoE), %s, CPU: the test server above, 2 rounds of 3 repetitions" % HW.split(" (")[0], rows))
    laptop_rows = []
    for c in CTX:
        d = lap["contexts"][c]
        s, p = d["standard"]["decode_tok_s_by_round"], d["pareto_max"]["decode_tok_s_by_round"]
        laptop_rows.append(("%d-token prompt" % d["prompt_tokens"], [pct(y, x) for x, y in zip(s, p)],
                            pct(statistics.mean(p), statistics.mean(s)), statistics.mean(s), statistics.mean(p)))
    groups.append(("Qwen3-1.7B (dense), Core i7-1185G7 laptop, CPU: 2 rounds of 1 request, load and power not controlled", laptop_rows))
    gres = {r["setting"]: r["decode_tok_s"] for r in gpu["results"]}
    for header, base, pm in (("Qwen3-1.7B (dense), Ryzen 7 7435HS laptop, CPU: external tester, 1 run", "CPU default", "CPU --pareto-max"),
                             ("Same laptop with RTX 4050 offload (experiment, not in this release): external tester, 1 run",
                              "GPU default", "GPU --pareto-max")):
        rows = []
        for k, n in enumerate(gpu["context_tokens"]):
            g = pct(gres[pm][k], gres[base][k])
            rows.append(("context %d" % n, [g], g, gres[base][k], gres[pm][k]))
        groups.append((header, rows))
    every = [v for _, rs in groups for row in rs for v in row[1]]
    lo, hi = min(every), max(every)

    swing = max(max(v) / min(v) for d in lap["contexts"].values()
                for v in (d["standard"]["decode_tok_s_by_round"], d["pareto_max"]["decode_tok_s_by_round"]))
    same_answers = [d["identical_answers_between_modes"].split(" of ") for d in lap["contexts"].values()]
    same_n, same_of = sum(int(x) for x, _ in same_answers), sum(int(y) for _, y in same_answers)
    lap_singles = [v for row in laptop_rows for v in row[1]]

    W, H = 11.0, 12.75
    fig = plt.figure(figsize=(W, H))

    def axes_in(left, top, width, height):
        return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H])

    def text_in(x, y, s, **kw):
        kw.setdefault("va", "top")
        kw.setdefault("ha", "left")
        return fig.text(x / W, 1 - y / H, s, **kw)

    text_in(0.17, 0.14, "Pareto mode (--pareto-max): speed gain and quality cost", fontsize=15, fontweight="bold", color=INK)
    text_in(0.27, 0.60, BETA_LABEL, fontsize=11.5, fontweight="bold", color=BADGE_INK,
            bbox={"boxstyle": "round,pad=0.5", "facecolor": to_rgba(COLOR[BETA], 0.16), "edgecolor": COLOR[BETA], "linestyle": (0, (3, 2)),
                  "linewidth": 1.3})
    text_in(0.17, 1.00, "Optional and off by default. Standard mode (solid) is the working default; Pareto (hazy) is still research.",
            fontsize=10, color=INK2)
    leg = [Patch(color=COLOR["veltra"], label="Veltra standard mode"),
           Patch(facecolor=to_rgba(COLOR[BETA], 0.28), edgecolor=COLOR[BETA], hatch="///", linestyle=(0, (3, 2)),
                 label="Veltra --pareto-max (beta, changes answers)"),
           Patch(color=COLOR["llamacpp"], label="llama.cpp"),
           Line2D([], [], marker="o", linestyle="", markerfacecolor=SURFACE, markeredgecolor=INK, markersize=4.5,
                  label="one repetition")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.012, 1 - 1.24 / H), ncol=4, frameon=False, fontsize=9, handlelength=1.4,
               columnspacing=1.6)

    # speed on the test server
    text_in(0.17, 1.68, "Speed on the test server", fontsize=11.5, fontweight="bold", color=INK)
    text_in(0.17, 1.93, "Qwen3-30B-A3B, decode tokens per second (higher is better); bars are medians", fontsize=9, color=INK2)
    ax = axes_in(0.52, 2.25, 5.95, 2.75)
    ids = [i for i in ("veltra", BETA, "llamacpp") if i in speed_ids]
    bw = 0.84 / len(ids)
    top_value = 0.0
    for n, i in enumerate(ids):
        for j, c in enumerate(CTX):
            left, v, wid = j - 0.42 + bw * n + 0.014, decode(i, c), bw - 0.028
            if i == BETA:
                hazy_bar(ax, left, 0, wid, v, (0.012, 0))
            else:
                ax.add_patch(Rectangle((left, 0), wid, v, facecolor=COLOR[i], linewidth=0, zorder=2, gid="up"))
            reps_i = E[i]["speed"][c]["decode_all"]
            ax.plot([left + wid * (0.2 + 0.6 * k / max(1, len(reps_i) - 1)) for k in range(len(reps_i))], reps_i, linestyle="",
                    marker="o", markersize=3.2, markerfacecolor=SURFACE, markeredgecolor=INK, markeredgewidth=0.7, zorder=4)
            top = max(reps_i + [v])
            top_value = max(top_value, top)
            ax.annotate("%.1f" % v, (left + wid / 2, top), textcoords="offset points", xytext=(0, 4), ha="center", va="bottom",
                        fontsize=9.5, color=INK, fontweight="bold" if i == BETA else "normal")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, top_value * 1.13)
    ax.set_xticks(range(len(CTX)))
    ax.set_xticklabels(["%s\npareto: %s" % (lab, signed(gain[c])) for lab, c in zip(ctx_labels(), CTX)], fontsize=9, linespacing=1.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y")

    # the quality cost, right next to it
    t_std, t_llama = sign_test(BETA, "veltra"), sign_test(BETA, "llamacpp")
    q36a, q36b = sw["q36-base"]["quality"], sw["q36-mtp-k6"]["quality"]
    fa, fb = set(q36a["failed"]), set(q36b["failed"])
    only_a, only_b = len(fb - fa), len(fa - fb)
    q36_p = min(1.0, 2.0 * sum(math.comb(only_a + only_b, k) for k in range(min(only_a, only_b) + 1)) / 2.0 ** (only_a + only_b))
    total = quality[BETA]["total"]
    text_in(6.98, 1.68, "Quality cost: tasks passed of %d" % total, fontsize=11.5, fontweight="bold", color=INK)
    text_in(6.98, 1.93, "same 160 tasks, greedy; bars start at 0", fontsize=9, color=INK2)
    q = axes_in(7.0, 2.2, 3.8, 3.72)
    q.set_xlim(0, total * 1.22)
    q.set_ylim(11.75, 0)
    q.axis("off")

    def qbar(y, label, passed, style, extra=""):
        q.text(0, y - 0.2, label, fontsize=9, color=INK, va="bottom")
        if style == BETA:
            hazy_bar(q, 0, y, passed, 0.62, (0, 0.045))
        else:
            q.add_patch(Rectangle((0, y), passed, 0.62, facecolor=COLOR[style], linewidth=0, gid="right"))
        q.text(passed + 3, y + 0.31, "%d%s" % (passed, extra), fontsize=9.5, va="center", color=INK,
               fontweight="bold" if style == BETA else "normal")

    q.text(0, 0.15, "Qwen3-30B-A3B", fontsize=9.5, fontweight="bold", va="center")
    qbar(1.15, "standard mode", quality["veltra"]["passed"], "veltra")
    qbar(2.6, "--pareto-max (beta)", quality[BETA]["passed"], BETA,
         "  (−%d)" % (quality["veltra"]["passed"] - quality[BETA]["passed"]))
    qbar(4.05, "llama.cpp", quality["llamacpp"]["passed"], "llamacpp")
    q.text(0, 4.95, "Pareto vs standard: p = %s (not significant alone)\nPareto vs llama.cpp: p = %s (significant)\n"
           "%d of %d answer texts differ from standard mode" % ("%.3f" % t_std["p"], fmt_p(t_llama["p"]), changed, total),
           fontsize=8.5, color=INK2, va="top", linespacing=1.5)
    q.plot([0, total * 1.18], [6.85, 6.85], color=GRID, linewidth=1)
    q.text(0, 7.35, "Qwen3.6-35B-A3B (not the preset)", fontsize=9.5, fontweight="bold", va="center")
    qbar(8.35, "standard mode", q36a["passed"], "veltra")
    qbar(9.8, "--mtp --moe-k 6 (speculation + expert skipping)", q36b["passed"], BETA,
         "  (−%d)" % (q36a["passed"] - q36b["passed"]))
    q.text(0, 10.7, "p = %s: a significant loss. The two flags were not\nmeasured separately, and speed was not benchmarked." % fmt_p(q36_p),
           fontsize=8.5, color=INK2, va="top", linespacing=1.5)

    # other hardware and models: only measured points; every shaded area spans measured values
    text_in(0.17, 6.00, "Other hardware and models: the gain does not carry over reliably", fontsize=11.5, fontweight="bold",
            color=INK)
    text_in(0.17, 6.25, "Decode speed of --pareto-max against standard mode on the same machine and model, in percent. Quality on the 160 "
            "tasks was not measured for Qwen3-1.7B.", fontsize=9, color=INK2)
    key = [Patch(facecolor=to_rgba(COLOR[BETA], 0.07), edgecolor=to_rgba(COLOR[BETA], 0.45), hatch="\\\\\\",
                 label="hatched column: range of all single results, %s to %s" % (signed(lo), signed(hi))),
           Patch(facecolor=to_rgba(COLOR[BETA], 0.38), linewidth=0, label="glow: between the 2 rounds"),
           Line2D([], [], marker="o", linestyle="", markerfacecolor=SURFACE, markeredgecolor=INK, markersize=6.4, label="one round"),
           Line2D([], [], marker="D", linestyle="", color=INK, markersize=5.6, label="reported value")]
    fig.legend(handles=key, loc="upper left", bbox_to_anchor=(0.012, 1 - 6.47 / H), ncol=4, frameon=False, fontsize=8.8,
               handlelength=1.5, columnspacing=1.4)

    pos, y = [], 0.0
    for header, rs in groups:
        pos.append((y, header, [(y + 1 + k, row) for k, row in enumerate(rs)]))
        y += 1 + len(rs) + 0.25
    y_end = y - 0.25
    ax_l, ax_t, ax_w, ax_h = 1.45, 7.2, 6.3, 4.3
    r = axes_in(ax_l, ax_t, ax_w, ax_h)
    xmin, xmax = 20.0 * math.floor((lo - 5) / 20.0), 20.0 * math.ceil((hi + 5) / 20.0)
    r.set_xlim(xmin, xmax)
    r.set_ylim(y_end - 0.4, -0.6)
    for side in ("left", "right", "top"):
        r.spines[side].set_visible(False)
    r.set_yticks([])
    r.set_xticks(range(int(xmin), int(xmax) + 1, 20))
    r.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0%" if v == 0 else ("%+d%%" % v).replace("-", "−")))
    r.tick_params(axis="x", labelsize=9)
    r.grid(axis="x")
    r.set_xlabel("change in decode speed against standard mode (left of 0% = Pareto slower)", fontsize=9)
    r.axvspan(lo, hi, facecolor=to_rgba(COLOR[BETA], 0.05), edgecolor=to_rgba(COLOR[BETA], 0.17), hatch="\\\\\\", linewidth=0, zorder=0.4)
    r.axvline(0, color=INK, linewidth=1.1, zorder=1)
    r.text(0, -0.72, "standard mode", fontsize=8.5, color=INK, ha="center", va="bottom")
    row_tf = matplotlib.transforms.blended_transform_factory(r.transAxes, r.transData)

    def to_x(inches):   # figure inches -> axes fraction of this panel
        return (inches - ax_l) / ax_w

    col_gain, col_tok = 7.98, 8.92
    r.text(to_x(col_gain), -0.72, "reported", transform=row_tf, fontsize=8.5, color=INK2, ha="left", va="bottom", fontweight="bold")
    r.text(to_x(col_tok), -0.72, "tok/s, standard → pareto", transform=row_tf, fontsize=8.5, color=INK2, ha="left", va="bottom",
           fontweight="bold")
    for head_y, header, rs in pos:
        r.text(to_x(0.17), head_y, header, transform=row_tf, fontsize=9.3, fontweight="bold", color=INK, ha="left", va="center",
               zorder=6, bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5, "alpha": 0.9})
        for row_y, (label, singles, reported, s_tok, p_tok) in rs:
            r.text(to_x(1.34), row_y, label, transform=row_tf, fontsize=9, color=INK2, ha="right", va="center")
            if len(singles) > 1:
                first, last = min(singles), max(singles)
                for k in (4, 3, 2, 1, 0):   # layers fade outwards; the innermost one is exactly the measured spread
                    half = 0.19 + 0.06 * k
                    r.add_patch(FancyBboxPatch((first - 0.45 * k, row_y - half), last - first + 0.9 * k, 2 * half,
                                               boxstyle="round,pad=0,rounding_size=0.12", facecolor=to_rgba(COLOR[BETA], 0.10),
                                               linewidth=0, mutation_aspect=0.1, zorder=2))
                r.plot(singles, [row_y] * len(singles), linestyle="", marker="o", markersize=6.6, markerfacecolor=SURFACE,
                       markeredgecolor=INK, markeredgewidth=0.9, zorder=4)
            r.plot([reported], [row_y], linestyle="", marker="D", markersize=5.4, color=INK, markeredgecolor=SURFACE,
                   markeredgewidth=0.7, zorder=5)
            r.text(to_x(col_gain), row_y, signed(reported), transform=row_tf, fontsize=9.3, color=INK, ha="left", va="center")
            r.text(to_x(col_tok), row_y, "%.1f → %.1f" % (s_tok, p_tok), transform=row_tf, fontsize=9.3, color=INK2, ha="left",
                   va="center")

    notes = [
        "The i7 laptop is too noisy for a gain estimate: its two rounds differed by up to %.1fx. Compare each row only with its own "
        "baseline." % swing,
        "Qwen3-1.7B is dense (no experts to skip) and was not scored on the tasks. Test server: %s; the engines run different model files."
        % HW.split(" (")[0],
    ]
    caption(fig, notes, 172)
    save(fig, "pareto_beta")


inputs = (round_files("veltra"), round_files("paretomax2"), load("raw", "eval_hf30_base.json"), load("raw", "eval_hf30_pmax6s2.json"))
if all(x is not None for x in (lap, gpu, sweep) + inputs) and all(i in quality for i in ("veltra", BETA, "llamacpp")):
    pareto_beta_chart(*inputs)
