# autoquant

An unattended search for the smallest model file that still passes hard quality gates. One command, resumable, a report at the end.
Nobody has to steer it step by step: give it a model, a RAM budget, public evaluation text and a list of plans.

```
python tools/autoquant/autoquant.py --workdir work --model-dir <hf checkpoint> --texts <dir of public .txt files> \
    --ref-model <reference.vlt> --plans tools/autoquant/plans/qwen3_moe_n4.json \
    --veltra-gen build/veltra-gen --ram-gb 48 --gate-kl 0.10 --gate-top1 0.90
```

What happens: tokenise the texts -> dump reference logits -> for each plan build the model, refuse it when the file is over 80% of the RAM
budget (paging from disk is what made the 71 GiB run so slow), dump logits, measure mean KL / top-1 / perplexity against the reference ->
reject plans that miss a gate -> choose the smallest plan that passes -> `report.md` and `report.json`. A failing plan never stops the search;
a second run reuses finished plans.

## Works on any model by adding plans, not by changing the tool
A plan is just a command that writes `{out}`. Placeholders: `{model_dir} {out} {python_dir} {workdir} {threads}`.
- `plans/qwen3_moe_n4.json`: works today (HF Qwen3-MoE -> `.vlt` through `python/export_qwen3_moe_stream.py`, INT4 g128, int8 or f16 head).
- `plans/gguf_kquant_template.json`: the route for 2-3 bit plans (llama.cpp `llama-imatrix` + `llama-quantize` with per-tensor overrides, then
  `python/export_qwen3_moe_qk.py`). **Template only, not tested here**: it needs a small wrapper script that you write for your llama.cpp build.
- Another architecture: add its exporter as a plan command. The model must be one the engine can run.

## What it does not do (read this)
- It does not train or calibrate anything itself. A GPTQ / imatrix step belongs inside a plan command and must use public text only.
- **The reference defines "quality".** If the reference is quantised (say Q4), the KL of a 2-bit plan against it understates the loss against
  bf16. Use the best reference you can run, or dump bf16 logits elsewhere and pass `--ref-logits <dir>` (one `<name>.bin` per ids file).
- KL on a few thousand positions of a few texts is a screening gate, not a benchmark. Keep the texts varied (code, prose, non-English).
- A lossy plan can still pass loose gates. The defaults (KL <= 0.10, top-1 >= 90%) are a starting point: set them on purpose.

## Tested
`python tools/autoquant/test_autoquant.py` checks the metric maths against hand-computed values and runs the whole pipeline (build, dump,
compare, gate, choose smallest, resume) with a fake engine. Not tested yet: tokenising with a real `tokenizer.json`, a real `veltra-gen`
run through this script, and any real plan beyond the fake ones.
