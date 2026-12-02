"""One-off: splits the old README.md (kept as archive/README_before.md) into focused documents under docs/. Text is moved, not rewritten."""
import re

old = open("archive/README_before.md", encoding="utf-8").read().split("\n")


def seg(a, b):
    """Lines a..b of the old README, 1-indexed and inclusive."""
    return "\n".join(old[a - 1:b]).strip("\n") + "\n"


def fix(text, anchors):
    text = text.replace("docs/assets/", "assets/")
    text = text.replace("](docs/", "](")
    text = text.replace("](benchmarks/", "](../benchmarks/").replace("](MODEL_CARD.md)", "](../MODEL_CARD.md)")
    text = text.replace("](THIRD_PARTY_NOTICES.md)", "](../THIRD_PARTY_NOTICES.md)")
    for anchor, target in anchors.items():
        text = text.replace("](#%s)" % anchor, "](%s#%s)" % (target, anchor) if target else "](#%s)" % anchor)
    return text


A = {"measured-results": "BENCHMARKS.md", "limitations--methodology": "BENCHMARKS.md", "improvement-in-percent": "BENCHMARKS.md",
     "pareto-mode-beta-research-preview": "EXPERIMENTS.md", "speed-gain-and-quality-cost-together": "EXPERIMENTS.md",
     "what-the-engine-does": "ENGINE.md", "apex-release-candidate-020": "APEX.md"}


def doc(path, title, intro, parts, own):
    anchors = dict(A)
    for k in own:
        anchors[k] = ""
    body = "\n".join(fix(p, anchors) for p in parts)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# %s\n\n%s\n\n%s" % (title, intro, body))
    print("wrote", path, len(body.split("\n")), "lines")


doc("docs/BENCHMARKS.md", "Benchmarks",
    "Qwen3-30B-A3B on one AMD Ryzen 9 3900 server, CPU only. The numbers in the README come from this page; the measurement files are in `benchmarks/results/`.",
    [seg(71, 178), seg(357, 379)], ["measured-results", "limitations--methodology", "improvement-in-percent"])

doc("docs/EXPERIMENTS.md", "Experiments",
    "Optional modes and ideas that are not part of the default engine: Pareto mode (beta), GPU offload (experimental) and what did not work.",
    [seg(180, 186), seg(192, 228), seg(279, 296), seg(298, 312)], ["pareto-mode-beta-research-preview", "speed-gain-and-quality-cost-together"])

doc("docs/ENGINE.md", "Engine",
    "What is in the source tree, which flags exist and what each one changes.",
    [seg(230, 277), seg(339, 355).replace("### Speed options", "## Speed options"), seg(395, 404)], ["what-the-engine-does"])

doc("docs/ROADMAP.md", "Roadmap",
    "Directions without dates. None of this is part of the current release.",
    [seg(384, 393)], [])
