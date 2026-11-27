#!/usr/bin/env python3
"""Draws the README charts from the committed measurement files only (matplotlib). No number is typed into this script: speeds, scores, memory and
sizes come from battle_3way.json, the output-head figures from apex_feasibility.json, and the same-session cross-check from the per-round raw
files (<results>/raw/ik2/speed/, skipped when a run of your own has none). It also writes improvements.json: every percentage and every
paired p-value shown in the charts. Everything about --pareto-max (BETA) is drawn translucent. The pareto_beta chart also needs
pareto_beta_laptop.json and gpu_offload_experimental.json and is skipped without them.

  python3 benchmarks/make_charts.py --results benchmarks/results --out docs/assets
"""
import argparse
import json
import math
import os
import statistics
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.transforms  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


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
COLOR = {"veltra": "#257de0", "veltra-pm": "#f47230", "llamacpp": "#00b894", "ikllama": "#f2a600", "ikllama-rtr": "#ee7fac"}
INK, INK2, GRID, AXIS = "#191919", "#555555", "#e7e7e7", "#9a9a9a"
CTX = ["ctx0", "ctx500", "ctx2000"]
BETA = "veltra-pm"   # research preview: drawn translucent with a dashed outline in every chart
BETA_LABEL = "BETA \u2014 research preview; gains depend on hardware and model"


def bar_style(i):
    if i == BETA:
        return {"facecolor": to_rgba(COLOR[i], 0.42), "edgecolor": COLOR[i], "linestyle": (0, (3, 2)), "linewidth": 1.1}
    return {"facecolor": COLOR[i], "linewidth": 0}


# an opaque white surface keeps every chart readable on GitHub's light and dark themes
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "svg.fonttype": "none", "svg.hashsalt": "veltra"})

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


def caption(fig, notes, width=150):
    """Wraps the notes below the plot; returns the height in inches that they need."""
    lines = []
    for n in notes:
        if n:
            lines += textwrap.wrap(n, width)
    fig.text(0.015, 0.012, "\n".join(lines), ha="left", va="bottom", fontsize=8.5, color=INK2, linespacing=1.45)
    return 0.155 * len(lines) + 0.18


def frame(fig, title, subtitle, notes, left=0.07, right=0.985, legend=None, ncol=5, width=150, **adjust):
    w, h = fig.get_size_inches()
    cap = caption(fig, notes, width)
    fig.text(0.015, 1 - 0.12 / h, title, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.015, 1 - 0.45 / h, subtitle, ha="left", va="top", fontsize=10, color=INK2)
    top = 1.05
    if legend:
        fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.008, 1 - 0.68 / h), ncol=ncol, frameon=False, fontsize=9,
                   handlelength=1.2, columnspacing=1.4)
        top = 1.35
    fig.subplots_adjust(left=left, right=right, top=1 - top / h, bottom=(cap + 0.45) / h, **adjust)


def save(fig, name):
    for ext in ("png", "svg"):
        meta = {"Date": None} if ext == "svg" else {"Software": None}
        fig.savefig(os.path.join(a.out, "%s.%s" % (name, ext)), dpi=170, metadata=meta)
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
            ax.bar(x, v, w - 0.018, **bar_style(i))
            hi = v
            if spread:
                lo, hi = spread(i, c)
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, capthick=0.9)
            top = max(top, hi)
            ax.annotate("%.1f" % v if v < 40 else "%.0f" % v, (x, hi), textcoords="offset points", xytext=(0, 2), ha="center",
                        va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(CTX)))
    ax.set_xticklabels(ctx_labels())
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, top * 1.12)
    ax.grid(axis="y")


# 1) decode speed
fig, ax = plt.subplots(figsize=(10, 6.0))
grouped_bars(ax, speed_ids, decode, spread=lambda i, c: (min(E[i]["speed"][c]["decode_all"]), max(E[i]["speed"][c]["decode_all"])))
ax.set_ylabel("tokens per second")
cross = ("The Veltra and llama.cpp bars come from one benchmark session, the two ik_llama.cpp bars from a second one on the same machine; "
         "see the percentage chart for the same-session comparison." if SAME else "")
frame(fig, "Decode speed: Qwen3-30B-A3B on CPU", "Tokens per second at three prompt lengths; higher is better. Whiskers: slowest and fastest repetition.",
      [RUN_NOTE, cross, FILE_NOTE, score_note()], legend=engine_legend(speed_ids))
save(fig, "decode_speed")

# 2) prompt processing
fig, ax = plt.subplots(figsize=(10, 5.9))
grouped_bars(ax, speed_ids, pp)
ax.set_ylabel("tokens per second")
frame(fig, "Prompt processing speed", "Tokens of prompt read per second; higher is better. Median of the per-round medians (two rounds).",
      [RUN_NOTE, cross, FILE_NOTE, score_note()],
      legend=engine_legend(speed_ids))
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
    fig, axes = plt.subplots(2, len(cols), figsize=(11, 8.9), sharey="row", squeeze=False)
    for r, (key, rowname) in enumerate((("decode_pct", "decode"), ("pp_pct", "prompt processing"))):
        vals = [improvements["published_medians"]["%s_vs_%s" % (m, b)][key][c] for m in modes for b in cols for c in CTX]
        if SAME:
            vals += list(improvements["same_session_default"]["veltra_vs_ikllama-rtr"][key].values())
        for k, b in enumerate(cols):
            ax = axes[r][k]
            for n, m in enumerate(modes):
                for j, c in enumerate(CTX):
                    v = improvements["published_medians"]["%s_vs_%s" % (m, b)][key][c]
                    x = j + (-0.2 if n == 0 else 0.2)
                    ax.bar(x, v, 0.37, **bar_style(m))
                    y_text = max(v, 0)
                    if SAME and m == "veltra" and b == "ikllama-rtr":
                        s = improvements["same_session_default"]["veltra_vs_ikllama-rtr"][key][c]
                        ax.plot([x], [s], marker="D", markersize=6.5, color=INK, markeredgecolor="white", markeredgewidth=1.2, zorder=5)
                        y_text = max(y_text, s)
                        ax.annotate("(%+.1f)" % s, (x, y_text), textcoords="offset points", xytext=(0, 15), ha="center", va="bottom",
                                    fontsize=8.5, color=INK2)
                    ax.annotate("%+.1f%%" % v, (x, y_text), textcoords="offset points", xytext=(0, 4), ha="center", va="bottom",
                                fontsize=9, color=INK)
            ax.axhline(0, color=INK, linewidth=0.9)
            ax.set_ylim(min(0.0, min(vals) - 4.0 if min(vals) < 0 else 0.0), max(vals) * 1.22)
            ax.set_xticks(range(len(CTX)))
            ax.set_xticklabels(ctx_labels(), fontsize=9)
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="y")
            ax.set_title("%s: Veltra vs %s" % (rowname.capitalize(), NAME[b]), fontsize=10.5, color=INK, loc="left")
            if k == 0:
                ax.set_ylabel("difference in percent")
    leg = engine_legend(modes)
    if SAME:
        leg.append(Line2D([], [], marker="D", linestyle="", color=INK, markersize=6.5, label="default, same-session pair (value in brackets)"))
    pnote = ""
    if all(k in improvements["paired_sign_tests"] for k in ("veltra-pm_vs_llamacpp", "veltra-pm_vs_ikllama")):
        t = improvements["paired_sign_tests"]
        pnote = ("--pareto-max passes fewer tasks than the GGUF engines and the difference is statistically significant (exact sign test, "
                 "p = %s against llama.cpp, p = %s against ik_llama.cpp without -rtr; -rtr was not scored)."
                 % (fmt_p(t["veltra-pm_vs_llamacpp"]["p"]), fmt_p(t["veltra-pm_vs_ikllama"]["p"])))
    xnote = ("Against -rtr the bars compare medians from two different sessions on the same shared machine. For the default mode the diamonds "
             "use the Veltra run that was interleaved with -rtr; --pareto-max has no same-session -rtr run. Differences of a few percent are "
             "within run-to-run noise." if SAME else "Differences of a few percent can be run-to-run noise.")
    frame(fig, "Speed difference in percent", "(Veltra / other engine - 1) x 100, from the median speeds. 0% = equal; below 0 = Veltra slower.",
          [RUN_NOTE, xnote, FILE_NOTE, score_note(), pnote], left=0.075, legend=leg, ncol=3, width=165, hspace=0.34, wspace=0.06)
    save(fig, "improvement_percent")

# 4) quality right next to speed
qids = [i for i in speed_ids]
if quality:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    ys = range(len(qids))
    for y, i in zip(ys, qids):
        v = decode(i, "ctx500")
        a1.barh(y, v, 0.64, **bar_style(i))
        a1.text(v, y, "  %.1f" % v, va="center", fontsize=9.5)
        q = quality.get(i)
        if q:
            a2.barh(y, q["passed"], 0.64, **bar_style(i))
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
        ax.set_title(title, fontsize=11.5, loc="left", fontweight="bold")
        ax.set_xlabel(unit)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    t = improvements["paired_sign_tests"]
    stats = ""
    if len([k for k in t if k.endswith(("llamacpp", "ikllama"))]) == 4:
        stats = ("Exact sign test on the same tasks: default against llama.cpp p = %s, against ik_llama.cpp p = %s (not distinguishable from "
                 "chance). --pareto-max against llama.cpp p = %s, against ik_llama.cpp p = %s (significant). Single comparisons, not corrected."
                 % (fmt_p(t["veltra_vs_llamacpp"]["p"]), fmt_p(t["veltra_vs_ikllama"]["p"]), fmt_p(t["veltra-pm_vs_llamacpp"]["p"]),
                    fmt_p(t["veltra-pm_vs_ikllama"]["p"])))
    frame(fig, "Read speed and quality together", "--pareto-max (beta, off by default) does less work per token: faster in this run, and it changes answers.",
          [RUN_NOTE, "Quality: the public 160-task set in benchmarks/eval_public/, greedy, thinking off. A small set that compares settings, not a "
           "general intelligence benchmark.", stats, FILE_NOTE], left=0.185, width=165, wspace=0.08)
    save(fig, "quality_vs_speed")

# 5) memory and footprint
mem = [i for i in ORDER if E.get(i) and E[i].get("peak_rss_gb") and E[i].get("file_bytes")]
if mem:
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(11.5, 5.7), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    for y, i in enumerate(mem):
        v, long_run = E[i]["peak_rss_gb"], E[i].get("eval_peak_rss_gb")
        a1.barh(y - 0.19, v, 0.36, **bar_style(i))
        a1.text(v, y - 0.19, " %.1f" % v, va="center", fontsize=9)
        if long_run:
            a1.barh(y + 0.19, long_run, 0.36, color="white", edgecolor=COLOR[i], hatch="////", linewidth=1.0)
            a1.text(long_run, y + 0.19, " %.1f" % long_run, va="center", fontsize=9)
        else:
            a1.text(0.3, y + 0.19, "160-task run not done", va="center", fontsize=8, color=INK2, style="italic")
        for ax, val, f in ((a2, (E[i].get("binary_bytes") or 0) / 1e6, " %.1f"), (a3, E[i]["file_bytes"] / 1e9, " %.2f")):
            ax.barh(y, val, 0.62, **bar_style(i))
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
        ax.set_title(title, fontsize=10.5, loc="left", fontweight="bold")
        ax.set_xlabel(unit, fontsize=9)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    leg = [Patch(facecolor="#777777", label="RAM: solid = peak during the speed run (same short requests for every engine)"),
           Patch(facecolor="white", edgecolor="#777777", hatch="////", label="RAM: hatched = peak during the 160-task run")]
    frame(fig, "Memory and size", "Peak resident memory of the server process (includes the mapped model pages), program size and model file.",
          [RUN_NOTE.split(". %d repetitions" % reps)[0] + ".",
           "In the 160-task run llama.cpp and ik_llama.cpp grew because llama-server keeps a prompt cache in memory by default (limit 8 GiB); "
           "--cache-ram 0 turns it off and was not measured. The -rtr rows use the same binary and file as ik_llama.cpp.", FILE_NOTE],
          left=0.175, legend=leg, ncol=2, width=175, wspace=0.1)
    save(fig, "memory_and_footprint")

# 6) one technique, measured on its own: screening the output head
feas = load("apex_feasibility.json")
if feas and feas.get("C_lm_head"):
    cfg = feas["C_lm_head"]["configs"]
    keys = [("unscreened", "full int8 head"), ("screen4", "4-bit screen, then exact"), ("screen2", "2-bit screen, then exact")]
    shade = ["#9a9a9a", "#84b9f3", "#257de0"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for y, ((k, label), col) in enumerate(zip(keys, shade)):
        a1.barh(y, cfg[k]["head_ms_per_token"], 0.62, color=col)
        a1.text(cfg[k]["head_ms_per_token"], y, "  %.2f ms (%.1f%% of the token)" % (cfg[k]["head_ms_per_token"], cfg[k]["head_share_pct"]),
                va="center", fontsize=9)
        a2.barh(y, cfg[k]["decode_tok_s"], 0.62, color=col)
        a2.text(cfg[k]["decode_tok_s"], y, "  %.2f" % cfg[k]["decode_tok_s"], va="center", fontsize=9)
    a1.set_yticks(range(len(keys)))
    a1.set_yticklabels([label for _, label in keys], color=INK)
    a1.invert_yaxis()
    a1.set_xlim(0, max(cfg[k]["head_ms_per_token"] for k, _ in keys) * 2.0)
    a2.set_xlim(0, max(cfg[k]["decode_tok_s"] for k, _ in keys) * 1.17)
    for ax, title, unit in ((a1, "Time in the output head", "milliseconds per token (lower is better)"),
                            (a2, "Decode speed", "tokens per second (higher is better)")):
        ax.set_title(title, fontsize=10.5, loc="left", fontweight="bold")
        ax.set_xlabel(unit, fontsize=9)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    frame(fig, "Screened output head", "All experts, only the output-head setting changes. A separate probe: do not compare with the other charts.",
          ["Qwen3-30B-A3B, AMD Ryzen 9 3900, CPU only, 8 threads, shared machine (load %.1f), median of %d repetitions of %d tokens. Source: "
           "benchmarks/results/apex_feasibility.json." % (feas["C_lm_head"]["load"], feas["C_lm_head"]["reps"],
                                                          cfg["unscreened"]["generated_tokens"]),
           "Screening uses a probabilistic error margin: there is no proof that it picks the same token as the full head for every input."],
          left=0.2, wspace=0.08, width=150)
    save(fig, "output_head")

# 7) Pareto mode (BETA): the speed gain, its quality cost, and what was measured on other hardware and models
lap = load("pareto_beta_laptop.json")
gpu = load("gpu_offload_experimental.json")
sweep = load("pareto_sweep.json")


def mix(c, t):
    """Colour c blended towards white (t = 0 keeps c)."""
    r, g, b = to_rgba(c)[:3]
    return (r + (1 - r) * t, g + (1 - g) * t, b + (1 - b) * t)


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

    W, H = 11.0, 13.85
    fig = plt.figure(figsize=(W, H))

    def axes_in(left, top, width, height):
        return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H])

    def text_in(x, y, s, **kw):
        kw.setdefault("va", "top")
        kw.setdefault("ha", "left")
        return fig.text(x / W, 1 - y / H, s, **kw)

    text_in(0.17, 0.14, "Pareto mode (--pareto-max): speed gain and quality cost", fontsize=15, fontweight="bold", color=INK)
    text_in(0.27, 0.60, BETA_LABEL, fontsize=11.5, fontweight="bold", color="#8a3405",
            bbox={"boxstyle": "round,pad=0.5", "facecolor": mix(COLOR[BETA], 0.86), "edgecolor": COLOR[BETA], "linestyle": (0, (3, 2)),
                  "linewidth": 1.3})
    text_in(0.17, 1.00, "Optional and off by default. Standard mode (solid) is the working default; Pareto (hazy) is still research.",
            fontsize=10, color=INK2)
    leg = [Patch(color=COLOR["veltra"], label="Veltra standard mode"),
           Patch(facecolor=to_rgba(COLOR[BETA], 0.28), edgecolor=COLOR[BETA], hatch="///", linestyle=(0, (3, 2)),
                 label="Veltra --pareto-max (beta, changes answers)"),
           Patch(color=COLOR["llamacpp"], label="llama.cpp"),
           Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK, markersize=4.5,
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
                ax.add_patch(Rectangle((left, 0), wid, v, facecolor=COLOR[i], linewidth=0, zorder=2))
            reps_i = E[i]["speed"][c]["decode_all"]
            ax.plot([left + wid * (0.2 + 0.6 * k / max(1, len(reps_i) - 1)) for k in range(len(reps_i))], reps_i, linestyle="",
                    marker="o", markersize=3.2, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.7, zorder=4)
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
            q.add_patch(Rectangle((0, y), passed, 0.62, facecolor=COLOR[style], linewidth=0))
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
           Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK, markersize=6.4, label="one round"),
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
               zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        for row_y, (label, singles, reported, s_tok, p_tok) in rs:
            r.text(to_x(1.34), row_y, label, transform=row_tf, fontsize=9, color=INK2, ha="right", va="center")
            if len(singles) > 1:
                first, last = min(singles), max(singles)
                for k in (4, 3, 2, 1, 0):   # layers fade outwards; the innermost one is exactly the measured spread
                    half = 0.19 + 0.06 * k
                    r.add_patch(FancyBboxPatch((first - 0.45 * k, row_y - half), last - first + 0.9 * k, 2 * half,
                                               boxstyle="round,pad=0,rounding_size=0.12", facecolor=to_rgba(COLOR[BETA], 0.10),
                                               linewidth=0, mutation_aspect=0.1, zorder=2))
                r.plot(singles, [row_y] * len(singles), linestyle="", marker="o", markersize=6.6, markerfacecolor="white",
                       markeredgecolor=INK, markeredgewidth=0.9, zorder=4)
            r.plot([reported], [row_y], linestyle="", marker="D", markersize=5.4, color=INK, markeredgecolor="white",
                   markeredgewidth=0.7, zorder=5)
            r.text(to_x(col_gain), row_y, signed(reported), transform=row_tf, fontsize=9.3, color=INK, ha="left", va="center")
            r.text(to_x(col_tok), row_y, "%.1f → %.1f" % (s_tok, p_tok), transform=row_tf, fontsize=9.3, color=INK2, ha="left",
                   va="center")

    notes = [
        "Reported value: test server = ratio of the medians over 6 repetitions; i7 laptop = ratio of the means of 2 rounds; external "
        "tester = its single run (spread unknown).",
        "The i7 laptop is too noisy for a gain estimate: with the same setting and prompt length its two rounds differed by up to %.1fx, "
        "and single rounds ranged from %s to %s. Pareto gave the same answer text as standard in %d of %d pairs there. It ran a Windows "
        "development build, not a release package." % (swing, signed(min(lap_singles)), signed(max(lap_singles)), same_n, same_of),
        "Qwen3-1.7B is a dense model: it has no experts to skip, so only other parts of the preset can have had an effect (not measured one "
        "by one). Models, machines and methods differ between groups: compare each row only with its own baseline.",
        "Test server: %s. %s" % (HW, FILE_NOTE),
        "Sources in benchmarks/results/: battle_3way.json, pareto_sweep.json, pareto_beta_laptop.json, gpu_offload_experimental.json, raw/. "
        "p values: exact sign test on the same tasks, single comparisons, not corrected.",
    ]
    caption(fig, notes, 172)
    save(fig, "pareto_beta")


inputs = (round_files("veltra"), round_files("paretomax2"), load("raw", "eval_hf30_base.json"), load("raw", "eval_hf30_pmax6s2.json"))
if all(x is not None for x in (lap, gpu, sweep) + inputs) and all(i in quality for i in ("veltra", BETA, "llamacpp")):
    pareto_beta_chart(*inputs)
