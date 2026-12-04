# Veltra

C++20 inference engine for Mixture-of-Experts language models on CPU. Memory-mapped `.vlt` weights, AVX2 / AVX-512 / NEON kernels (only x86 is benchmarked),
speculative decoding, an OpenAI-compatible server and a Windows desktop app (Dutch interface).

Apache-2.0 · no model weights included ([model card](MODEL_CARD.md)) · [third-party notices](THIRD_PARTY_NOTICES.md)

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_preview_dark.png">
  <img alt="How much faster than llama.cpp: ik_llama.cpp, Veltra, Pareto mode and APEX on Qwen3-30B-A3B, in percent" src="docs/assets/apex_preview.png">
</picture>

| engine | decode, tok/s | prompt processing, tok/s | tasks passed (of 160) | peak RAM |
|---|---|---|---|---|
| Veltra | 19.5 / 18.6 / 17.3 | 93 / 97 / 88 | 145 | 9.7 GiB |
| Veltra `--pareto-max` (beta, changes answers) | 25.6 / 24.7 / 22.0 | 105 / 127 / 111 | 140 | 9.4 GiB |
| llama.cpp | 17.0 / 15.6 / 11.9 | 57 / 66 / 57 | 148 | 13.6 GiB |
| Veltra `--apex` (release candidate, changes answers) | 34.5 / 31.0 / 26.6 | 130 / 150 / 127 | 148 (internal) | 9.4 GiB |

Prompts of 63 / 524 / 2088 tokens. Qwen3-30B-A3B, AMD Ryzen 9 3900, CPU only, 8 threads, greedy, medians. The engines run different model
files; the APEX row was measured later (2 December) on the public model file, where Veltra default gave 20.2 / 19.7 / 18.0. Method and limits:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

More APEX results, all in percent so they carry over to other hardware ([details](docs/BENCHMARKS.md#apex-in-more-detail)):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_by_task_dark.png">
  <img alt="APEX gain per kind of task on Qwen3-30B-A3B" src="docs/assets/apex_by_task.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_35b_v2_dark.png">
  <img alt="APEX with native MTP on Qwen3.6-35B-A3B (52.59 tok/s bit-exact avg, 60.11 tok/s --apex-turbo code+JSON)" src="docs/assets/apex_35b_v2.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/apex_35b_progression_dark.png">
  <img alt="Qwen3.6-35B-A3B Optimization Progression from Plain to Release R9 + --apex-turbo" src="docs/assets/apex_35b_progression.png">
</picture>

## Status

| part | status |
|---|---|
| Standard mode, x86 kernels, speculative decoding, OpenAI-compatible server | working, measured |
| ARM (NEON) kernels | compile-checked only |
| `--pareto-max` | beta, off by default, changes answers |
| `--apex`, `--apex-exact` | release candidate 0.2.0, off by default; `--apex` changes answers |
| GPU offload | experimental, not part of this release |

## Quickstart

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target veltra-server veltra-gen veltra-selftest
build/veltra-server --model model.vlt --port 8099 --threads 8
curl http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

Chat page: `http://127.0.0.1:8099/chat`. APEX needs a converted drafter next to the model:

```sh
build/veltra-server --model models/qwen3-30b-a3b.vlt --apex          # fastest, changes answers
build/veltra-server --model models/qwen3-30b-a3b.vlt --apex-exact    # same tokens as --pareto-max
```

## Documentation

| | |
|---|---|
| [docs/APEX.md](docs/APEX.md) | APEX presets, drafter set-up, flags, requirements |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | measurements, quality, memory, methodology, how to reproduce |
| [docs/ENGINE.md](docs/ENGINE.md) | techniques in the source tree, speed flags, model files, environment variables |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Pareto mode (beta), GPU offload, ideas that did not work |
| [docs/WINDOWS_BUILD.md](docs/WINDOWS_BUILD.md) | Windows desktop app build |
| [docs/INTERFACES.md](docs/INTERFACES.md) · [qk_format](docs/qk_format.md) · [i3_format](docs/i3_format.md) | file formats and interfaces |
| [docs/ROADMAP.md](docs/ROADMAP.md) · [CHANGELOG.md](CHANGELOG.md) | plans and release notes |
