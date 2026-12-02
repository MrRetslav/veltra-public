# Prompt for Claude (copy everything below the line into Claude Code, in the folder where you want the work done)

---

You are going to use **autoquant**, a tool in the Veltra repo (`tools/autoquant/`) that searches for the smallest model file that still passes hard quality gates. Read `tools/autoquant/README.md` first.

**Step 0 - update.** Run `tools/autoquant/friend/update_autoquant.ps1` (Windows) or `update_autoquant.sh` (Linux/macOS). If it reports local changes, stop and tell me; do not stash, reset or force anything. If the self-test fails, stop and show me the output.

**Step 1 - collect what is needed, and ask me for anything missing instead of guessing:**
- `--model-dir`: the Hugging Face checkpoint folder of the model (must contain `tokenizer.json`);
- `--veltra-gen`: path to a built `veltra-gen` (build it from the repo with CMake if it does not exist, and tell me before installing anything);
- `--ref-model`: the best reference `.vlt` we can run (or `--ref-logits` with bf16 logits dumped elsewhere);
- `--texts`: a folder of **public** `.txt` files (varied: prose, code, one non-English). Never use private or personal text;
- `--ram-gb`: this machine's RAM (the tool refuses files over 80% of it);
- `--plans`: start with `tools/autoquant/plans/qwen3_moe_n4.json`.

**Step 2 - run** (one command, resumable; use a fresh `--workdir`):

```
python tools/autoquant/autoquant.py --workdir work_<modelname> --model-dir <dir> --texts <dir> --ref-model <ref.vlt> \
  --plans tools/autoquant/plans/qwen3_moe_n4.json --veltra-gen <path> --ram-gb <N> --gate-kl 0.10 --gate-top1 0.90
```

**Step 3 - report back faithfully.** Read `work_<modelname>/report.md` and give me the table as it is: plan, size, KL, top-1, perplexity (reference vs plan), status. Say which plan was chosen, or say plainly that none passed.

**Rules (these matter more than finishing quickly):**
1. **Never loosen a gate to make a plan pass**, and never pick "the closest one". If nothing passes, say so and propose plans with more bits or a mixed-bit plan; I decide.
2. Report the numbers exactly as the report has them. If a stage failed or was skipped, say so. Do not call something verified that you did not run.
3. Say which reference was used and that KL against a quantised reference **understates** the real loss against bf16.
4. Do not download models, texts or tools, install packages beyond `numpy` and `tokenizers`, or delete files, without asking me first. Do not send any of my files or text anywhere.
5. Do not edit `autoquant.py` or the plans to get a result. If the tool seems wrong, show me the evidence and ask.
6. KL on a few thousand positions is a screen, not a benchmark: remind me of that when I want to publish a number.
7. 2-bit or 3-bit plans need a calibrated quantiser (imatrix/GPTQ) with public text only; `plans/gguf_kquant_template.json` is an untested template. Ask me before building that route.
