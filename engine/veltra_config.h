// engine/veltra_config.h - the persistent config of the `veltra` app (<app data dir>/config.json, docs/CONFIG.md) and the pure
// decision logic of `veltra tune`: which thread count / pin mode / prompt-cache budget follow from the topology and the bandwidth curve.
//
// The file holds the tuning profile of THIS machine, the user's choices and a hardware fingerprint (a different machine is detected
// and re-tuning is offered). It never holds a Hugging Face token. Explicit command line flags always win over it (engine/veltra_cli.cpp).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "cpu_topology.h"
#include "membw.h"

namespace veltra::cfg {

constexpr int kSchema = 1;

struct Fingerprint {
    std::string cpu;        // CPU brand string, whitespace collapsed
    int physical = 0, logical = 0;
    int ram_bucket = 0;     // ram_bucket_for(total RAM): half-power-of-two steps, so 15.6 and 16 GiB are the same bucket
    double ram_gib = 0;     // informational only, not compared
};

struct Tuning {
    int threads = 0;            // compute threads (0 = not tuned: engine default)
    int prefill_threads = 0;    // extra workers that only join prefill-sized forwards (VELTRA_PREFILL_THREADS); 0 = same as threads
    std::string pin = "auto";   // "auto" = pin to the P-cores of the topology when that is possible, "off"
    int prompt_cache_mb = 0;    // byte budget of the hybrid prompt cache (0 = unlimited, the engine default)
    int moe_k = 0;              // 0 = the mode's preset; set by hand only (tune never sets it)
    int mtp = -1;               // -1 = engine default; set by hand only
    double bandwidth_gbs = 0;   // best of the sweep
    std::vector<membw::Sample> curve;
    std::string tuned_at;       // UTC, ISO 8601
    std::string topology;       // one line: what the tune saw (informational)
};

struct Choices {
    std::string mode = "apex";        // "apex" (--apex) | "exact" (--apex-exact)
    std::string model;                // catalog id, file name in models_dir or absolute path ("" = none chosen)
    std::string models_dir;           // "" = <app data dir>/models
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string ui = "auto";          // "auto" | "browser" | "window" (window = Windows desktop app)
};

struct Config {
    int schema = kSchema;
    Fingerprint machine;
    Tuning tuning;
    Choices choices;
    bool tuned() const { return tuning.threads > 0; }
};

enum class LoadStatus { Missing, Ok, Corrupt };

// <app data dir>/config.json ("" when there is no usable data dir)
std::string config_path();
std::string to_json(const Config& c);
// Tolerant: unknown keys are ignored, missing ones keep their default, out-of-range values fall back to the default.
LoadStatus parse_config(const std::string& text, Config* out, std::string* err);
// path "" = config_path()
LoadStatus load_config(Config* out, std::string* err, const std::string& path = "");
// Atomic: written to a temporary file next to the target, then renamed over it.
bool save_config(const Config& c, std::string* err, const std::string& path = "");

// ---- fingerprint
int ram_bucket_for(double ram_total_gib);
Fingerprint make_fingerprint(const std::string& cpu_brand, int physical, int logical, double ram_total_gib);
bool same_machine(const Fingerprint& a, const Fingerprint& b);
std::string describe(const Fingerprint& f);   // "AMD Ryzen 9 3900 12-Core Processor, 12 cores / 24 threads, ~128 GiB RAM"

// ---- tune decisions (pure)
struct TuneInputs {
    CpuTopology topology;
    std::vector<membw::Sample> curve;   // may be empty (no measurement possible)
    double ram_total_gib = 0, ram_free_gib = 0;
};
// threads = smallest measured count within 5% of the best bandwidth, never more than the P-cores (no SMT siblings, no E-cores);
// prefill_threads = all P-cores when decode uses fewer (prefill is compute bound); pin "auto" when the P-core CPUs are known;
// prompt cache = 10% of the free RAM, 256 MiB .. 2 GiB. Only the tuning fields are set.
Tuning derive_tuning(const TuneInputs& in);
// The prompt-cache budget actually used for one model: the profile value, but never more than half of what is left in RAM after the
// model and 1 GiB for the OS (floor 32 MiB). A profile of 0 (unlimited) or an unknown RAM figure leave the value as it is.
uint64_t fit_prompt_cache_bytes(uint64_t profile_bytes, uint64_t available_ram, uint64_t model_bytes);

// ---- the model file, model-aware defaults, RAM fit, convert routing (all pure)
// What `veltra serve|run` knows about the model it is about to load, read from the .vlt header (engine/veltra_cli.cpp fills it).
struct ModelFacts {
    bool valid = false;        // false: the file could not be read as a Veltra model; no model-aware defaults are added then
    std::string arch, name;    // meta "arch" / "model_name"
    bool moe = false;          // num_experts > 0
    bool hybrid = false;       // Gated DeltaNet + full attention layers (meta "layer_types")
    bool has_mtp = false;      // the file carries a native MTP block (tensors "mtp.*")
};
// "hybrid-moe-mtp" (Qwen3.6-35B-A3B), "hybrid-moe", "moe", "dense" or "unknown" (invalid facts).
std::string model_family(const ModelFacts& f);

// ---- config -> server command line (pure)
// What `veltra serve|run`, the Windows window and the setup smoke test pass to the server. Flags the user gave explicitly (and variables
// they set in the environment) are never overridden: the config only fills in what was left open.
enum class LaunchKind { Serve, Run, Window, Smoke };
struct LaunchInputs {
    Config cfg;
    bool config_found = true;            // a config.json was read (false: no mode flag is added, the server runs with its own defaults)
    bool tuning_applies = false;         // the config was tuned on this machine (fingerprint matches)
    LaunchKind kind = LaunchKind::Serve;
    std::vector<std::string> user_args;  // the command line after the subcommand
    std::vector<int> p_core_cpus;        // this machine's P-cores in pin order (CpuTopology::p_core_cpus)
    int max_pin_cpu = 1 << 20;           // highest logical CPU that can be pinned (Windows: 63, one processor group)
    uint64_t avail_ram = 0, model_bytes = 0;
    std::string model_path;              // resolved choices.model ("" = none)
    ModelFacts model;                    // what the model file says about itself (valid = false when it could not be read)
    std::string models_dir;              // resolved models folder
    bool no_pin = false;                 // --no-pin
    std::function<bool(const char*)> env_set;   // is VELTRA_<name> (or LB_<name>) set? name without prefix
};
struct Launch {
    std::vector<std::string> args;                            // server arguments, to be put in front of user_args
    std::vector<std::pair<std::string, std::string>> env;     // variables to set (full names, never overriding a set one)
    std::vector<std::string> notes;                           // one line per decision that is not obvious
};
Launch build_launch(const LaunchInputs& in);

enum class Fit { Unknown, Fits, Tight, Pages };
struct FitReport {
    Fit fit = Fit::Unknown;
    std::string message;   // "" when everything is fine; otherwise one short paragraph for the user
};
// Compares the model file with the RAM that is available (MemAvailable counts page cache that can be dropped). Weights are memory-mapped:
// a model that does not fit still starts, but the engine then reads weights from the disk during generation.
// Pages: model + 1 GiB for the system does not fit. Tight: it fits but with less than 3 GiB left for the KV cache and the prompt cache.
FitReport check_model_fit(uint64_t model_bytes, uint64_t avail_ram, uint64_t total_ram);

// What `veltra serve|run` adds for a model family on top of the config: only flags the user left out, never an environment variable the user set.
// Today: hybrid-moe-mtp models get `--mtp 1 --mtp-k 6` (native MTP drafts: the same tokens as without, measured faster, docs/BENCHMARKS.md).
void add_model_defaults(const ModelFacts& f, const std::vector<std::string>& user_args, Launch* out);

// `veltra convert`: which converter a Hugging Face checkpoint needs, from config.json "model_type".
enum class ConvertKind { Dense, Moe, HybridMoe, Qwen4, Unsupported };
ConvertKind convert_kind(const std::string& model_type);


}  // namespace veltra::cfg
