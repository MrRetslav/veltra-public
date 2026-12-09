# Real-task test

162 prompts with an automatic pass/fail check, sent to any OpenAI-compatible server (Veltra or llama.cpp) with temperature 0 and thinking off.
Results and interpretation: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#162-real-tasks-8-december-2026).

| file | what |
|---|---|
| `tasks.py` | the task set: 30 code, 40 math, 30 knowledge, 20 Dutch, 15 format, 12 SQL, 15 long-context |
| `run.py` | `run.py --selftest` checks the tasks against reference solutions; `run.py NAME PORT` runs all tasks against `http://127.0.0.1:PORT` and appends to `results_NAME.jsonl` (resumes where it stopped) |
| `report.py` | reads `results_llama_top8.jsonl`, `results_veltra_top8.jsonl`, `results_veltra_top5.jsonl` and prints pass counts, speeds, per-category table, paired comparison and the failing tasks |
| `RESULTS_2026-12-08.txt` | the output of `report.py` for the run quoted in the benchmarks page |

```sh
python3 run.py --selftest                       # expect: 162 tasks ... bad: 0
build/veltra-server --model model.vlt --port 8130 --thinking 0 --mtp 1 --mtp-k 6 --apex-exact --moe-k 8 &
python3 run.py veltra_top8 8130
```

Requirements: Python 3 standard library only. Linux with `unshare` and `setpriv` (util-linux) run as root, because model-written code runs in a sandbox (no network, user `nobody`, CPU, memory and
process limits). Without them the code tasks fail. The raw per-task result files (about 700 KB) are not part of the repository.
