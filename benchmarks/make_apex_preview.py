"""Chart of the APEX release candidate (0.2.0) next to Veltra's default mode and Pareto mode, from one measuring round.

Reads benchmarks/results/apex_release.json (written from the release-build yardstick run) and writes docs/assets/apex_preview.png
(light pages) and docs/assets/apex_preview_dark.png (dark pages), transparent. Every bar is the geometric mean over the 9 yardstick prompts
of the per-prompt median over 3 repetitions, same machine, same model file, same round.
"""
import json
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results", "apex_release.json"), encoding="utf-8"))
ARMS = [("default", "Veltra", "default mode, greedy"), ("pareto", "Pareto", "--pareto-max (beta), changes answers"),
        ("apex_exact", "APEX exact", "--apex-exact, tokens of --pareto-max"), ("apex", "APEX", "--apex, changes answers")]
ROWS = [(name, R["arms"][k]["geomean_tok_s"], note) for k, name, note in ARMS]
COLORS = ["#4f8fd8", "#7a63c9", "#d98b45", "#eb6834"]
NOTES = ("%s. %s, CPU only, %d threads, %d new tokens, greedy; geometric mean over %d prompts (about 0 / 500 / 2,000 tokens of context) of the "
         "median of %d repetitions, all settings in the same round (%s). Model file: %s. --pareto-max and --apex change answers; --apex-exact "
         "gives the same tokens as --pareto-max. Internal quality run: --apex 148 of 160 tasks, --pareto-max 147."
         % (R["model"], R["machine"], R["threads"], R["new_tokens"], len(R["prompts"]), R["reps"], R["date"], R["model_file"]))


def draw(dark, path):
    ink, muted, grid = ("#e8e8e3", "#a3a39e", "#3a3a37") if dark else ("#222222", "#6b6b66", "#d9d9d4")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    y = list(range(len(ROWS)))[::-1]
    for yi, (name, v, note), c in zip(y, ROWS, COLORS):
        ax.barh(yi, v, color=c, height=0.6)
        ax.text(v + 0.4, yi, "%.1f tok/s  (%.2fx default)" % (v, v / ROWS[0][1]), va="center", color=ink, fontsize=10.5,
                fontweight="bold" if name.startswith("APEX") else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(["%s\n%s" % (n, note) for n, _, note in ROWS], color=ink, fontsize=10)
    ax.set_xlim(0, max(v for _, v, _ in ROWS) * 1.45)
    ax.set_xlabel("decode speed, tokens per second (higher is better)", color=ink)
    ax.set_title("APEX release candidate (Veltra 0.2.0), decode speed", loc="left", color=ink, fontsize=13)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted)
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "\n".join(textwrap.wrap(NOTES, 150)), fontsize=7.8, color=muted, va="bottom")
    plt.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    out = os.path.join(HERE, "..", "docs", "assets")
    draw(False, os.path.join(out, "apex_preview.png"))
    draw(True, os.path.join(out, "apex_preview_dark.png"))
    print("written to", os.path.normpath(out))
