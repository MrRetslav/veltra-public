"""Chart for the upcoming APEX engine next to llama.cpp, Veltra and Pareto mode.

Writes docs/assets/apex_preview.png (light pages) and docs/assets/apex_preview_dark.png (dark pages), transparent.
llama.cpp, Veltra and Pareto: median of the decode speeds at 63 / 524 / 2088 prompt tokens from the README table
(27 November 2026). APEX: median over 9 internal prompts (contexts of about 0, 500 and 2,000 tokens), measured
on 1 December 2026 on the same machine. Different runs, so the comparison is indicative.
"""
import os
import statistics as S

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = [  # name, decode tok/s, note
    ("llama.cpp", S.median([17.0, 15.6, 11.9]), "UD-Q2_K_XL GGUF"),
    ("Veltra", S.median([19.5, 18.6, 17.3]), "default mode"),
    ("Pareto", S.median([25.6, 24.7, 22.0]), "--pareto-max (beta)"),
    ("APEX (upcoming)", 35.09, "not released yet"),
]
COLORS = ["#8a8a85", "#4f8fd8", "#7a63c9", "#eb6834"]
NOTES = ("Qwen3-30B-A3B, AMD Ryzen 9 3900 (Zen 2), DDR4, CPU only, 8 threads, 128 new tokens, greedy. "
         "llama.cpp, Veltra and Pareto: median of 63 / 524 / 2088-token prompts, 27 Nov 2026 (Measured results table). "
         "APEX: median of 9 internal prompts (about 0 / 500 / 2,000 tokens of context), 1 Dec 2026, separate run, "
         "so the comparison is indicative. Like Pareto, APEX changes answers: it runs the top 5 instead of 8 routed experts per token, an EAGLE-3 "
         "draft head with a screened output layer and speculative decoding. Internal quality run: 148 of 160 tasks.")


def draw(dark, path):
    ink, muted, grid = ("#e8e8e3", "#a3a39e", "#3a3a37") if dark else ("#222222", "#6b6b66", "#d9d9d4")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    y = list(range(len(ROWS)))[::-1]
    for yi, (name, v, note), c in zip(y, ROWS, COLORS):
        ax.barh(yi, v, color=c, height=0.6)
        ax.text(v + 0.5, yi, "%.1f tok/s" % v, va="center", color=ink, fontsize=11,
                fontweight="bold" if name.startswith("APEX") else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(["%s\n%s" % (n, note) for n, _, note in ROWS], color=ink, fontsize=10.5)
    base = ROWS[0][1]
    ax.text(ROWS[-1][1] + 0.5, y[-1] - 0.38, "%.1fx llama.cpp" % (ROWS[-1][1] / base), color=muted, fontsize=9.5)
    ax.set_xlim(0, 44)
    ax.set_xlabel("decode speed, tokens per second (higher is better)", color=ink)
    ax.set_title("Upcoming: APEX, Veltra's next engine release", loc="left", color=ink, fontsize=13)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted)
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set_axisbelow(True)
    import textwrap
    fig.text(0.01, 0.01, "\n".join(textwrap.wrap(NOTES, 150)), fontsize=7.8, color=muted, va="bottom")
    plt.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "assets")
    draw(False, os.path.join(out, "apex_preview.png"))
    draw(True, os.path.join(out, "apex_preview_dark.png"))
    print("written to", os.path.normpath(out))
