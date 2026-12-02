# Cleanup report

Scope: `veltra-public` (this repo, branch `release/apex`), `veltra-cowork` and the internal `apex16/docs` charts. Nothing was committed or pushed; renames done with `git mv` are staged, everything else is in the working tree for review.

## Charts

| chart | before | after |
|---|---|---|
| `apex_preview` | default matplotlib font, gridlines through the value labels, 4-line footnote | house style (Segoe UI, rounded bars, translucent for modes that change answers), no axis numbers, one-line footnote |
| `decode_speed`, `prompt_processing`, `improvement_percent`, `quality_vs_speed`, `memory_and_footprint`, `output_head` | 2-3 line footnotes (task scores, prompt-cache remarks, "not a general benchmark") | one line: model, machine, threads, "engines run different model files"; the rest is in `docs/BENCHMARKS.md` |
| `pareto_beta` | one image with 3 panels, ~25 text lines, an orange block covering the lower panel | removed from the docs (kept in `archive/charts_before/`); its tables are in `docs/EXPERIMENTS.md`. `make_charts.py --pareto-beta` still draws it |
| `apex16/docs/assets/apex_dev_best` (Dutch, internal) | colliding labels (`+3,82% BEHOUDEN (3 herh.)`), threshold text on top of lines | two panels, labels without annotations, legend underneath; generator now lives next to it (`make_dev_chart.py`) |
| `apex16/docs/assets/mosaic_apex_overnight` | 26 mini panels in one image | moved to `apex16/docs/archive/`; the report now shows `apex_dev_best` and links the archive |
| Reddit charts in Downloads | 3-line footnote, axis numbers, grid | one-line footnote, caveats in the bar labels ("changes answers") |

Side by side: `archive/before_after_charts.png`. Old images: `archive/charts_before/`. All numbers in the regenerated charts come from the same result files as before; `improvements.json` is unchanged.

## Documentation

| file | before | after |
|---|---|---|
| `README.md` | 404 lines: marketing bullets, a TODO comment, status, APEX, results, methodology, Pareto, GPU, roadmap, reproduction | 62 lines: description, one chart and one table, status, quickstart, documentation index |
| `docs/BENCHMARKS.md` | (inside the README) | measured results, quality, memory, methodology and limits, reproduction |
| `docs/ENGINE.md` | (inside the README) | techniques, `--moe-k` measurements, speed flags, model files, environment variables |
| `docs/EXPERIMENTS.md` | (inside the README) | Pareto mode (beta), other hardware, GPU offload, what did not work |
| `docs/ROADMAP.md` | (inside the README) | roadmap |
| `docs/APEX.md` | -- | gains a Notes section with the caveats that used to sit under the README chart |

Text was moved, not rewritten; links were fixed (checked: no broken relative link in `README.md` or `docs/`). Removed: the "Why Veltra" marketing bullets ("zero-bloat", "open source by choice ... community-owned"), the `TODO: update once v0.3-vulkan-en is merged` comment and the repeated "[charts index]" paragraph. `veltra-cowork/README.md` was rewritten to the same format. The old README is in `archive/README_before.md`.

## Structure

| change | why |
|---|---|
| `benchmarks/night/` -> `benchmarks/harness/` | the folder is the measuring harness used by `reproduce.sh`; references updated |
| `benchmarks/apex_proto/`, `benchmarks/lbt50/` -> `experiments/` | research prototypes, not part of the benchmark pipeline; references updated |
| `benchmarks/chartlib.py` (new) | `round_bars` / `tag` shared by both chart scripts instead of copied |
| `smoke_apex2.log`, `st3.json` | untracked stray files in the repo root, moved to `archive/logs/` locally and not committed |
| `veltra-cowork/sandbox/` | removed 10 debug files (scripts, screenshots, logs) and the test settings; kept the test folders and the recovered copy of `pasted-text.txt` until you have checked it; added `.gitignore` (`.venv`, `build`, `dist`, `sandbox`) |

Checked after the moves: `bash -n` on `reproduce.sh` and the harness scripts, `py_compile` on the moved Python files, `make_charts.py` and `make_apex_preview.py` run and write all charts, offline tests of `veltra-cowork` pass.

## Not done

- **Code comments in the C++ engine and the Python tools** were not reviewed line by line: that is tens of thousands of lines and a risk to a working build. Worth a pass of its own.
- **`desktop_ui/index.html`** still carries the earlier uncommitted `max_tokens` fix on this branch.
- **docs that stayed as they were**: `LBT50_LOG.md`, `LBT50_MATH.md`, `TMAC_25BIT_PLAN.md`, `VELTRA_APEX_V2_SPEC.md` (research notes; only path references changed) and the Dutch internal reports in `apex16/docs`.
- APEX is in every speed chart and in the README table, measured on 2 December with the same harness (see `docs/BENCHMARKS.md`); its quality score (148 of 160) is an internal run without a per-task file, so the quality chart shows it as text only. `ik_llama.cpp -rtr` was removed from charts, tables and the manifest (its raw files stay in `benchmarks/results/raw/ik2/`).
