# Setup and the `veltra` command

`veltra` is one executable that scans your machine, tunes itself, gets or converts a model and starts the server. It runs the server in-process, so nothing else has to be installed
next to it. `veltra-server` (the plain server) still exists and ignores everything described here.

## Build

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target veltra veltra-server veltra-selftest
build/veltra-selftest        # the tests, including the ones of the setup logic
```

Needs a C++20 compiler and CMake. Windows: [WINDOWS_BUILD.md](WINDOWS_BUILD.md). The CPU must support AVX2 + FMA (x86-64) or NEON (ARM, compile-checked only); otherwise `veltra`
stops with exit code 3.

## 30 seconds

```sh
build/veltra setup      # hardware scan + tuning, mode, model, smoke test
build/veltra run        # starts the server and opens the chat page
```

Without a desktop session (a server over SSH) `run` prints the address instead of opening a browser: `http://127.0.0.1:8080/chat`.

## Commands

| command | what it does |
|---|---|
| `veltra setup` | four steps: 1. hardware scan and auto-tune, 2. mode, 3. model (filtered by your free RAM), 4. a short smoke test that prints the measured speed. Writes [config.json](CONFIG.md) |
| `veltra tune` | step 1 on its own: measure again and update the tuning in config.json (`--no-save`, `--json`); see [CPU_TUNING.md](CPU_TUNING.md) |
| `veltra convert <hf_dir> -o model.vlt` | Hugging Face checkpoint to `.vlt`; see [CONVERSION.md](CONVERSION.md) |
| `veltra run [MODEL] [--verbose]` | start the server with the config defaults and open the chat in the browser |
| `veltra serve [MODEL] [--verbose]` | the same, in this console, without opening a browser |
| `veltra version` | print the version |

`MODEL` is a `.vlt` file, a catalog id (for example `qwen3-4b`) or a file name in the models folder. Without it the model chosen in `setup` is used. Any further
arguments are server flags (`veltra-server --help`), and what you give always wins over config.json.

`--verbose` prints what `veltra` decided: the machine, the model and its family, which values came from config.json, which defaults were added for this model, and the complete server command line
including the environment variables. `--reconfigure` tunes again before starting, `--no-pin` leaves the compute threads unpinned.

### The two modes

| mode (`setup --mode`) | server flag | meaning |
|---|---|---|
| `apex` | `--apex` | the fastest preset; **changes answers** compared with the plain model (fewer routed experts per token) |
| `exact` | `--apex-exact` | same tokens as `--pareto-max` (top-6 experts), faster through drafts; on Qwen3.6 `veltra` also adds `--moe-k 8`, which is native top-8 routing |

For the measured numbers of each setting see the [README](../README.md#benchmarks) and [BENCHMARKS.md](BENCHMARKS.md).

### Non-interactive setup

```sh
veltra setup --yes --mode exact --model qwen3-4b
veltra setup --yes --mode apex --model /data/models/q36-35b-a3b.vlt --skip-smoke
```

`--yes` never reads stdin and needs `--mode`. Without `--model` it takes the largest local model that fits in RAM, otherwise it downloads a small catalog model (`--no-download` prevents that;
no model is then chosen and the smoke test is skipped). `--models-dir DIR` sets the models folder, `--smoke-timeout SEC` limits the smoke test.

### Where models come from

| model | how |
|---|---|
| Qwen3-0.6B / 1.7B / 4B / 8B | `veltra setup` downloads the official checkpoint from Hugging Face (size and SHA-256 are checked, downloads resume) and converts it on your machine |
| Qwen3-30B-A3B, Qwen3.6-35B-A3B | convert them yourself: [CONVERSION.md](CONVERSION.md). This repository does not ship or link a ready-made `.vlt` for them |
| Qwen4-35B-A3B | not in this release |

Some Hugging Face repositories need a login; set `HF_TOKEN` or put the token in `hf_token.txt` in the data folder. It is never stored in config.json.

## Exit codes

| code | meaning |
|---|---|
| 0 | ok |
| 1 | error |
| 2 | usage error (unknown flag, missing argument) |
| 3 | CPU not supported (no AVX2/NEON) |
| 4 | smoke test failed |
| 5 | model problem (missing, too big, login needed, unsupported type, not enough disk) |

## Troubleshooting

| symptom | what to do |
|---|---|
| "will page" / "tight" warning at start | the model file is larger than (or close to) the free RAM: close programs, or pick a smaller model. See the fit check in [CPU_TUNING.md](CPU_TUNING.md) |
| slower than expected | `veltra tune` on an idle machine; check `veltra run --verbose` for threads and pinning; make sure nothing else is using the memory bandwidth |
| "config.json was tuned on another machine" | the file was copied or the hardware changed: `veltra tune` |
| "No config.json yet" | normal before `veltra setup`; the engine defaults and the model defaults apply |
| the browser does not open | no desktop session: open the printed address yourself |
