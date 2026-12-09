# config.json

`veltra setup` and `veltra tune` write one small JSON file with the tuning of this machine and the choices you made. `veltra run` and `veltra serve` read it.
`veltra-server` does not: it ignores config.json and behaves as before.

**Rule:** a flag on the command line always wins over config.json, and an environment variable that the engine already knows (`VELTRA_THREADS`, `VELTRA_PIN`,
`VELTRA_PREFILL_THREADS`, `VELTRA_PREFIX_CACHE_BYTES`) wins over the tuned value. `veltra run --verbose` shows the final command line and which part came from config.json.

## Location

| platform | path |
|---|---|
| any, if set | `$VELTRA_DATA_DIR/config.json` |
| Linux | `$XDG_DATA_HOME/veltra/config.json`, else `~/.local/share/veltra/config.json` |
| Windows | `%APPDATA%\Veltra\config.json`, else `<folder of veltra.exe>\data\config.json` |

`veltra` prints the path it uses (`Config: ...` at the end of `veltra --help`). The file is written atomically (a temporary file next to it, then renamed). It never contains a
Hugging Face token. Deleting the file resets everything; the engine defaults apply.

## Example

Written by `veltra tune` on the reference machine (Ryzen 9 3900), then trimmed:

```json
{
  "schema": 1,
  "machine": {"cpu": "AMD Ryzen 9 3900 12-Core Processor", "physical": 12, "logical": 24, "ram_bucket": 16, "ram_gib": 125.7},
  "tuning": {
    "threads": 12,
    "prefill_threads": 0,
    "pin": "auto",
    "prompt_cache_mb": 2048,
    "moe_k": 0,
    "mtp": -1,
    "bandwidth_gbs": 30.7,
    "curve": [{"threads": 6, "gbs": 27.3}, {"threads": 12, "gbs": 30.7}, {"threads": 24, "gbs": 25.4}],
    "tuned_at": "2026-12-09T11:42:35Z",
    "topology": "12 P-cores, 24 logical CPUs, L3 64 MiB, 1 NUMA node(s); physical cores (SMT siblings left out)"
  },
  "choices": {"mode": "apex", "model": "", "models_dir": "", "host": "127.0.0.1", "port": 8080, "ui": "auto"}
}
```

## Fields

### `machine` (fingerprint)

Compared with the current machine at every start. If the CPU name, the physical/logical core counts or the RAM size class differ, the stored tuning is ignored and a notice
asks you to run `veltra tune`. `ram_bucket` is the installed RAM in half-power-of-two steps, so 15.6 GB and 16 GB count as the same machine. `ram_gib` is informational.

### `tuning` (written by `veltra tune`, see [CPU_TUNING.md](CPU_TUNING.md))

| key | meaning | default / allowed |
|---|---|---|
| `threads` | compute threads; `0` means "not tuned" and the engine default is used | 0..1024 |
| `prefill_threads` | extra workers that only join prefill-sized passes; `0` = same as `threads` | 0..1024 |
| `pin` | `"auto"` pins compute threads to the performance cores, `"off"` does not pin | `auto`, `off` |
| `prompt_cache_mb` | byte budget of the prompt cache for hybrid models, in MiB; `0` = only the entry count limits | 0.. |
| `moe_k` | number of routed experts per token; `0` = the mode's preset. **Never set by the tuner**, edit by hand | 0..4096 |
| `mtp` | `1` = MTP drafts on, `0` = off, `-1` = engine/model default. **Never set by the tuner**, edit by hand | -1, 0, 1 |
| `bandwidth_gbs`, `curve`, `tuned_at`, `topology` | what the tuner measured and saw; informational | |

### `choices` (written by `veltra setup`)

| key | meaning | default / allowed |
|---|---|---|
| `mode` | `"apex"` runs `--apex` (fastest preset, answers can differ from the plain model); `"exact"` runs `--apex-exact` (same tokens as `--pareto-max`; on Qwen3.6 it also runs `--moe-k 8`, native routing) | `apex`, `exact` |
| `model` | catalog id (for example `qwen3-4b`), a file name in `models_dir`, or an absolute path to a `.vlt`; empty = none chosen | `""` |
| `models_dir` | folder scanned for `.vlt` / `.lbt` files and used for downloads; empty = `<data folder>/models` (Windows: `models` next to `veltra.exe` if it already holds models) | `""` |
| `host` | listen address; keep `127.0.0.1` unless you know why not | `127.0.0.1` |
| `port` | listen port, `0` = pick a free one | `8080` |
| `ui` | `"browser"` or `"auto"` open the chat page in the browser on `veltra run`; `"window"` is the Windows desktop app window | `auto`, `browser`, `window` |

## Tolerant reading

Unknown keys are ignored, missing keys take their default and out-of-range values fall back to the default. A file that is not valid JSON is reported
(`config.json cannot be read`) and the defaults are used for that run; it is not overwritten until you run `veltra setup` or `veltra tune`.

## Environment variables used by the `veltra` command

| variable | effect |
|---|---|
| `VELTRA_DATA_DIR` | folder for config.json, the models folder default, downloaded files and the HF token file |
| `VELTRA_PYTHON` | Python interpreter used by `veltra convert` (default `python3`, on Windows `python`) |
| `VELTRA_PYTHON_DIR` | folder with the converter scripts (default: `python/` next to the executable or in the source tree) |
| `HF_TOKEN` | Hugging Face token for gated downloads (or put it in `hf_token.txt` in the data folder); never written to config.json |

Engine variables (`VELTRA_PIN`, `VELTRA_PREFILL_THREADS`, `VELTRA_DN_F16`, ...) are described in [ENGINE.md](ENGINE.md).
