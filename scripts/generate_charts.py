#!/usr/bin/env python3
"""Generate clean 300-DPI release charts from benchmarks/de1_results.json."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "benchmarks" / "de1_results.json"
OUT_DIR = ROOT / "docs" / "charts"

BG = "#F8F9FC"
CARD_BG = "#FFFFFF"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"
LLAMA_COLOR = "#94A3B8"
LLAMA_MTP_COLOR = "#64748B"
IK_COLOR = "#CBD5E1"
VELTRA_L1_COLOR = "#818CF8"
VELTRA_PRIMARY = "#4351E4"
VELTRA_ACCENT = "#312E81"
BADGE_BG = "#EEF2FF"
BADGE_EDGE = "#C7D2FE"


def setup_rc():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "text.color": TEXT_DARK,
        "axes.labelcolor": TEXT_DARK,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "savefig.facecolor": BG,
        "savefig.dpi": 300,
    })


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.75, color=GRID_COLOR, alpha=0.95, zorder=0)
    ax.set_axisbelow(True)


def chart_qwen4_vs_llamacpp(data: dict):
    q4 = data["qwen4_35b_a3b"]
    lc = q4["llamacpp"]["configs"]
    vl = q4["veltra"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 6.2),
        gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.24}
    )
    fig.patch.set_facecolor(BG)

    # --- Left Panel: Mean Single-Stream Comparison ---
    labels = [
        "llama.cpp\nPlain (no spec)",
        "llama.cpp\nMTP n=2",
        "llama.cpp\nMTP n=3",
        "Veltra\nL=1 Plain",
        "Veltra v5_lossless\n(EAGLE-3 + Q4_TREE)",
    ]
    vals = [
        lc["no_spec"]["mean_tok_s"],
        lc["mtp_n2"]["mean_tok_s"],
        lc["mtp_n3"]["mean_tok_s"],
        vl["l1_plain"]["tok_s"],
        vl["v5_lossless"]["mean_tok_s"],
    ]
    colors = [LLAMA_COLOR, "#7E8FA6", LLAMA_MTP_COLOR, VELTRA_L1_COLOR, VELTRA_PRIMARY]

    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=colors, edgecolor="none", zorder=3)
    style_ax(ax1, "y")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2, fontweight="medium")
    ax1.set_ylabel("Decode Speed (tok/s)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 49)
    ax1.set_title("Mean Single-Stream Decode (4 prompts)", fontsize=11.5, fontweight="bold", pad=12, color=TEXT_DARK)

    plain_base = vals[0]
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax1.text(
            b.get_x() + b.get_width() / 2, v + 0.9,
            f"{v:.2f}" if i != 3 else f"{v:.1f}",
            ha="center", va="bottom", fontsize=10.2,
            fontweight="bold" if i == 4 else "semibold",
            color=VELTRA_PRIMARY if i == 4 else TEXT_DARK
        )
        if i >= 3:
            mult = v / plain_base
            ax1.text(
                b.get_x() + b.get_width() / 2, v / 2,
                f"{mult:.2f}x",
                ha="center", va="center", fontsize=9.5, fontweight="bold", color="#FFFFFF"
            )

    ax1.annotate(
        "4.39x vs llama.cpp Plain\n3.02x vs llama.cpp MTP-3",
        xy=(3.72, vals[4] - 1.5), xytext=(0.15, 34.5),
        fontsize=8.8, fontweight="bold", color=VELTRA_ACCENT,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=BADGE_BG, edgecolor=BADGE_EDGE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=VELTRA_PRIMARY, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        zorder=5
    )

    # --- Right Panel: Per-Prompt Breakdown ---
    prompts = ["code_cpp_gen", "chat_nl", "chat_en", "code_cpp_edit", "long_ctx"]
    prompt_labels = ["code_cpp_gen", "chat_nl", "chat_en", "code_cpp_edit", "long_ctx\n(2.3k prompt)"]
    llama_p = [
        lc["mtp_n3"]["per_prompt_median"]["code_cpp_gen"],
        lc["mtp_n3"]["per_prompt_median"]["chat_nl"],
        lc["mtp_n3"]["per_prompt_median"]["chat_en"],
        lc["mtp_n3"]["per_prompt_median"]["code_cpp_edit"],
        0.0,
    ]
    v5_p = [
        vl["v5_lossless"]["per_prompt_median"]["code_cpp_gen"],
        vl["v5_lossless"]["per_prompt_median"]["chat_nl"],
        vl["v5_lossless"]["per_prompt_median"]["chat_en"],
        vl["v5_lossless"]["per_prompt_median"]["code_cpp_edit"],
        vl["v5_lossless"]["long_ctx_tok_s"],
    ]

    xp = np.arange(len(prompts))
    w = 0.36
    b_l = ax2.bar(xp[:4] - w / 2, llama_p[:4], width=w, color=LLAMA_MTP_COLOR, label="llama.cpp (03ab4fa) MTP n=3", zorder=3)
    b_v = ax2.bar(np.append(xp[:4] + w / 2, xp[4]), v5_p, width=w, color=VELTRA_PRIMARY, label="Veltra v5_lossless (EAGLE-3 + Tree)", zorder=3)

    style_ax(ax2, "y")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(prompt_labels, fontsize=9.2, fontweight="medium")
    ax2.set_ylabel("Decode Speed (tok/s)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 67)
    ax2.set_title("Per-Prompt Breakdown (3-rep median, temp=0)", fontsize=11.5, fontweight="bold", pad=12, color=TEXT_DARK)

    for b, v in zip(b_l, llama_p[:4]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.2f}", ha="center", va="bottom", fontsize=8.8, color=TEXT_MUTED, fontweight="semibold")
    for i, (b, v) in enumerate(zip(b_v, v5_p)):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.2f}", ha="center", va="bottom", fontsize=9.2, color=VELTRA_PRIMARY, fontweight="bold")
        if i < 4:
            ratio = v / llama_p[i]
            ax2.text(b.get_x() + b.get_width() / 2, v / 2, f"{ratio:.2f}x", ha="center", va="center", fontsize=8.2, color="#FFFFFF", fontweight="bold")

    ax2.legend(loc="upper left", frameon=True, facecolor=CARD_BG, edgecolor=GRID_COLOR, fontsize=9)

    fig.suptitle(
        "Qwen4-35B-A3B on Consumer CPU (Ryzen 9 3900 · 9 Threads · DDR4-2666 ~31 GB/s)",
        fontsize=14, fontweight="bold", y=0.98, color=TEXT_DARK
    )
    fig.text(
        0.5, 0.922,
        "1.90x raw DRAM bandwidth (38.48 vs 20.2 tok/s L=1)  |  14/14 bit-exact greedy MD5 parity  |  llama.cpp UD-Q4_K_M vs Veltra q4_35b_qk",
        ha="center", va="top", fontsize=9.8, fontweight="semibold", color=VELTRA_ACCENT
    )

    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.06, right=0.98)
    fig.savefig(OUT_DIR / "qwen4_de1_vs_llamacpp.png", dpi=300)
    plt.close(fig)


def chart_qwen4_batch_scaling(data: dict):
    cb = data["qwen4_35b_a3b"]["veltra"]["continuous_batching"]
    streams = cb["streams"]
    tps = cb["aggregate_tok_s"]
    labels = [f"{s} stream" if s == 1 else f"{s} streams" for s in streams]

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    fig.patch.set_facecolor(BG)
    style_ax(ax, "y")

    x = np.arange(len(streams))
    colors = [VELTRA_L1_COLOR, "#6366F1", "#4F46E5", VELTRA_PRIMARY]
    bars = ax.bar(x, tps, width=0.52, color=colors, zorder=3)
    ax.plot(x, tps, color=VELTRA_ACCENT, marker="o", linewidth=2.0, markersize=6.5, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="semibold")
    ax.set_ylabel("Aggregate Throughput (tok/s)", fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, 70)

    base = tps[0]
    for b, v in zip(bars, tps):
        mult = v / base
        ax.text(
            b.get_x() + b.get_width() / 2, v + 2.8,
            f"{v:.1f} tok/s",
            ha="center", va="bottom", fontsize=10.8, fontweight="bold", color=VELTRA_ACCENT
        )
        ax.text(
            b.get_x() + b.get_width() / 2, v / 2 - 1.5,
            f"{mult:.2f}x",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#FFFFFF"
        )

    fig.suptitle(
        "Qwen4-35B-A3B Multi-Stream Continuous Batching on CPU",
        fontsize=13.5, fontweight="bold", y=0.955, color=TEXT_DARK
    )
    fig.text(
        0.5, 0.89,
        "AMD Ryzen 9 3900 · DDR4-2666 · --bench-hybrid-batch (no speculative decoding) · 2.93x aggregate scaling at 8 streams",
        ha="center", va="top", fontsize=9.3, color=TEXT_MUTED
    )

    fig.subplots_adjust(top=0.81, bottom=0.12, left=0.10, right=0.96)
    fig.savefig(OUT_DIR / "qwen4_de1_batch_scaling.png", dpi=300)
    plt.close(fig)


def chart_qwen36_vs_llamacpp(data: dict):
    cfg = data["qwen36_35b_a3b"]["configs"]

    labels = [
        "llama.cpp\n(c212d25, top-8)",
        "ik_llama.cpp\n(acb18b1, top-8)",
        "Veltra Top-8\nPlain (--mtp 0)",
        "Veltra Top-8 + MTP\n(exact routing)",
        "Veltra Top-5 + MTP\n(--apex)",
    ]
    mean_vals = [
        cfg["llamacpp_top8"]["decode_tok_s"],
        cfg["ik_llama_top8"]["decode_tok_s"],
        cfg["veltra_top8_no_mtp"]["decode_tok_s"],
        cfg["veltra_top8_mtp"]["agy_mean_tok_s"],
        cfg["veltra_top5_mtp"]["agy_mean_tok_s"],
    ]
    peak_vals = [
        None,
        None,
        None,
        cfg["veltra_top8_mtp"]["agy_peak_tok_s"],
        cfg["veltra_top5_mtp"]["agy_peak_tok_s"],
    ]
    real_vals = [
        None,
        None,
        None,
        cfg["veltra_top8_mtp"]["real_chat_mean_tok_s"],
        cfg["veltra_top5_mtp"]["real_chat_mean_tok_s"],
    ]
    colors = [LLAMA_COLOR, IK_COLOR, VELTRA_L1_COLOR, "#4F46E5", VELTRA_PRIMARY]

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    fig.patch.set_facecolor(BG)
    style_ax(ax, "y")

    x = np.arange(len(labels))
    bars = ax.bar(x, mean_vals, width=0.58, color=colors, zorder=3)

    base = mean_vals[0]
    for i, (b, v) in enumerate(zip(bars, mean_vals)):
        mult = v / base
        top_label = f"{v:.2f} tok/s"
        if peak_vals[i] is not None:
            top_label += f"\n(peak {peak_vals[i]:.2f})"
        ax.text(
            b.get_x() + b.get_width() / 2, v + 1.0,
            top_label,
            ha="center", va="bottom", fontsize=9.5,
            fontweight="bold" if i >= 3 else "semibold",
            color=VELTRA_ACCENT if i >= 3 else TEXT_DARK
        )
        if i >= 1:
            txt_col = "#FFFFFF" if i >= 2 else TEXT_DARK
            ax.text(
                b.get_x() + b.get_width() / 2, v * 0.56,
                f"{mult:.2f}x",
                ha="center", va="center", fontsize=9.8, fontweight="bold", color=txt_col
            )
        if real_vals[i] is not None:
            ax.text(
                b.get_x() + b.get_width() / 2, v * 0.24,
                f"REAL chat:\n{real_vals[i]:.2f}",
                ha="center", va="center", fontsize=8.2, color="#E0E7FF", fontweight="semibold"
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="medium")
    ax.set_ylabel("Decode Speed (tok/s)", fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, 66)

    fig.suptitle(
        "Qwen3.6-35B-A3B Decode on Consumer CPU (Ryzen 9 3900 · 12 Cores · DDR4-2666)",
        fontsize=13.5, fontweight="bold", y=0.955, color=TEXT_DARK
    )
    fig.text(
        0.5, 0.895,
        "UD-Q2_K_XL (11.44 GiB GGUF vs 11.90 GiB .vlt) · Top-8 exact = 3.60x (2.99x on 162 tasks) · Top-5 (--apex) = 4.19x (3.38x on 162 tasks)",
        ha="center", va="top", fontsize=9.2, color=TEXT_MUTED
    )
    fig.text(
        0.5, 0.025,
        "Note: --apex (top-5) reduces active experts below native top-8 (wiki.test.raw PPL 9.55 vs 8.78 Native Top-8 / 8.00 llama.cpp). Native Top-8 + MTP is 6/6 token-identical to --mtp 0.",
        ha="center", va="bottom", fontsize=8.3, color=TEXT_MUTED, style="italic"
    )

    fig.subplots_adjust(top=0.81, bottom=0.16, left=0.08, right=0.97)
    fig.savefig(OUT_DIR / "qwen36_de1_vs_llamacpp.png", dpi=300)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_rc()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    chart_qwen4_vs_llamacpp(data)
    chart_qwen4_batch_scaling(data)
    chart_qwen36_vs_llamacpp(data)
    print("Generated charts in", OUT_DIR)


if __name__ == "__main__":
    main()
