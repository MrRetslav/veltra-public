// engine/veltra_config.cpp - see veltra_config.h.
#include "veltra_config.h"

#include "json.h"
#include "platform.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>

#if !defined(_WIN32)
#  include <unistd.h>
#endif

namespace veltra::cfg {
namespace {

namespace json = lb::json;

std::string collapse_ws(const std::string& s) {
    std::string o;
    bool space = false;
    for (unsigned char c : s) {
        if (std::isspace(c)) { space = !o.empty(); continue; }
        if (space) o += ' ';
        space = false;
        o += static_cast<char>(c);
    }
    return o;
}

std::string q(const std::string& s) {
    std::string o;
    json::Value::escape_to(o, s);
    return o;
}
std::string num(double v, int prec = 2) {
    char b[48];
    std::snprintf(b, sizeof b, "%.*f", prec, std::isfinite(v) ? v : 0.0);
    return b;
}

int int_or(const json::Value& v, int lo, int hi, int def) {
    if (!v.is_number()) return def;
    const int64_t x = v.as_int(def);
    return x < lo || x > hi ? def : static_cast<int>(x);
}
std::string str_in(const json::Value& v, std::initializer_list<const char*> allowed, const std::string& def) {
    if (!v.is_string()) return def;
    for (const char* a : allowed)
        if (v.as_string() == a) return std::string(a);
    return def;
}

}  // namespace

std::string config_path() {
    const std::string d = plat::app_data_dir();
#if defined(_WIN32)
    return d.empty() ? std::string() : d + "\\config.json";
#else
    return d.empty() ? std::string() : d + "/config.json";
#endif
}

std::string to_json(const Config& c) {
    std::string o = "{\n";
    o += "  \"schema\": " + std::to_string(c.schema) + ",\n";
    o += "  \"machine\": {\"cpu\": " + q(c.machine.cpu) + ", \"physical\": " + std::to_string(c.machine.physical) + ", \"logical\": " +
         std::to_string(c.machine.logical) + ", \"ram_bucket\": " + std::to_string(c.machine.ram_bucket) + ", \"ram_gib\": " + num(c.machine.ram_gib, 1) + "},\n";
    const Tuning& t = c.tuning;
    o += "  \"tuning\": {\n";
    o += "    \"threads\": " + std::to_string(t.threads) + ",\n";
    o += "    \"prefill_threads\": " + std::to_string(t.prefill_threads) + ",\n";
    o += "    \"pin\": " + q(t.pin) + ",\n";
    o += "    \"prompt_cache_mb\": " + std::to_string(t.prompt_cache_mb) + ",\n";
    o += "    \"moe_k\": " + std::to_string(t.moe_k) + ",\n";
    o += "    \"mtp\": " + std::to_string(t.mtp) + ",\n";
    o += "    \"bandwidth_gbs\": " + num(t.bandwidth_gbs, 1) + ",\n";
    o += "    \"curve\": [";
    for (size_t i = 0; i < t.curve.size(); i++)
        o += std::string(i ? ", " : "") + "{\"threads\": " + std::to_string(t.curve[i].threads) + ", \"gbs\": " + num(t.curve[i].gbs, 1) + "}";
    o += "],\n";
    o += "    \"tuned_at\": " + q(t.tuned_at) + ",\n";
    o += "    \"topology\": " + q(t.topology) + "\n  },\n";
    const Choices& h = c.choices;
    o += "  \"choices\": {\n";
    o += "    \"mode\": " + q(h.mode) + ",\n";
    o += "    \"model\": " + q(h.model) + ",\n";
    o += "    \"models_dir\": " + q(h.models_dir) + ",\n";
    o += "    \"host\": " + q(h.host) + ",\n";
    o += "    \"port\": " + std::to_string(h.port) + ",\n";
    o += "    \"ui\": " + q(h.ui) + "\n  }\n}\n";
    return o;
}

LoadStatus parse_config(const std::string& text, Config* out, std::string* err) {
    json::Value root;
    std::string e;
    if (!json::parse(text, &root, &e) || !root.is_object()) {
        if (err) *err = e.empty() ? "not a JSON object" : e;
        return LoadStatus::Corrupt;
    }
    Config c;
    c.schema = int_or(root["schema"], 1, 1000000, kSchema);
    const json::Value& m = root["machine"];
    c.machine.cpu = collapse_ws(m["cpu"].as_string(""));
    c.machine.physical = int_or(m["physical"], 0, 4096, 0);
    c.machine.logical = int_or(m["logical"], 0, 4096, 0);
    c.machine.ram_bucket = int_or(m["ram_bucket"], 0, 1000, 0);
    c.machine.ram_gib = m["ram_gib"].as_double(0);
    const json::Value& t = root["tuning"];
    c.tuning.threads = int_or(t["threads"], 0, 1024, 0);
    c.tuning.prefill_threads = int_or(t["prefill_threads"], 0, 1024, 0);
    c.tuning.pin = str_in(t["pin"], {"auto", "off"}, "auto");
    c.tuning.prompt_cache_mb = int_or(t["prompt_cache_mb"], 0, 1 << 22, 0);
    c.tuning.moe_k = int_or(t["moe_k"], 0, 4096, 0);
    c.tuning.mtp = int_or(t["mtp"], -1, 1, -1);
    c.tuning.bandwidth_gbs = t["bandwidth_gbs"].as_double(0);
    for (const json::Value& s : t["curve"].as_array())
        if (s["threads"].is_number() && s["gbs"].is_number()) c.tuning.curve.push_back({static_cast<int>(s["threads"].as_int()), s["gbs"].as_double()});
    c.tuning.tuned_at = t["tuned_at"].as_string("");
    c.tuning.topology = t["topology"].as_string("");
    const json::Value& h = root["choices"];
    c.choices.mode = str_in(h["mode"], {"apex", "exact"}, "apex");
    c.choices.model = h["model"].as_string("");
    c.choices.models_dir = h["models_dir"].as_string("");
    c.choices.host = h["host"].as_string("127.0.0.1");
    if (c.choices.host.empty()) c.choices.host = "127.0.0.1";
    c.choices.port = int_or(h["port"], 0, 65535, 8080);
    c.choices.ui = str_in(h["ui"], {"auto", "browser", "window"}, "auto");
    *out = c;
    return LoadStatus::Ok;
}

LoadStatus load_config(Config* out, std::string* err, const std::string& path_in) {
    const std::string path = path_in.empty() ? config_path() : path_in;
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec)) return LoadStatus::Missing;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot read " + path;
        return LoadStatus::Corrupt;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_config(ss.str(), out, err);
}

bool save_config(const Config& c, std::string* err, const std::string& path_in) {
    namespace fs = std::filesystem;
    const std::string path = path_in.empty() ? config_path() : path_in;
    if (path.empty()) {
        if (err) *err = "no writable data folder (set VELTRA_DATA_DIR)";
        return false;
    }
    const std::string tmp = path + ".tmp";
    const std::string body = to_json(c);
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        if (err) *err = "cannot write " + tmp;
        return false;
    }
    bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size() && std::fflush(f) == 0;
#if !defined(_WIN32)
    ok = ok && fsync(fileno(f)) == 0;
#endif
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok) {
        fs::rename(tmp, path, ec);
        if (ec) {   // some platforms refuse to rename over an existing file
            fs::remove(path, ec);
            fs::rename(tmp, path, ec);
        }
        ok = !ec;
    }
    if (!ok) {
        fs::remove(tmp, ec);
        if (err) *err = "cannot write " + path;
    }
    return ok;
}

int ram_bucket_for(double ram_total_gib) {
    if (ram_total_gib < 0.5) return 0;
    return static_cast<int>(std::floor(2.0 * std::log2(ram_total_gib) + 0.5)) + 2;   // 16 GiB -> 10, 32 GiB -> 12
}

Fingerprint make_fingerprint(const std::string& cpu_brand, int physical, int logical, double ram_total_gib) {
    Fingerprint f;
    f.cpu = collapse_ws(cpu_brand);
    f.physical = physical;
    f.logical = logical;
    f.ram_bucket = ram_bucket_for(ram_total_gib);
    f.ram_gib = ram_total_gib;
    return f;
}

bool same_machine(const Fingerprint& a, const Fingerprint& b) {
    return a.cpu == b.cpu && a.physical == b.physical && a.logical == b.logical && a.ram_bucket == b.ram_bucket;
}

std::string describe(const Fingerprint& f) {
    char b[64];
    std::snprintf(b, sizeof b, "%d cores / %d threads, ~%.0f GiB RAM", f.physical, f.logical, f.ram_gib);
    return (f.cpu.empty() ? std::string("unknown CPU") : f.cpu) + ", " + b;
}

Tuning derive_tuning(const TuneInputs& in) {
    Tuning t;
    const CpuTopology& topo = in.topology;
    const int p = std::max(1, topo.p_cores);
    int pick = membw::pick_threads(in.curve);
    if (pick <= 0) pick = p;   // nothing measured: all performance cores
    t.threads = std::max(1, std::min(pick, p));
    t.prefill_threads = t.threads < p ? p : 0;
    t.pin = topo.p_core_cpus.empty() ? "off" : "auto";
    for (const membw::Sample& s : in.curve) t.bandwidth_gbs = std::max(t.bandwidth_gbs, s.gbs);
    t.curve = in.curve;
    const double mb = std::max(256.0, std::min(2048.0, in.ram_free_gib * 1024.0 * 0.10));
    t.prompt_cache_mb = static_cast<int>(std::floor(mb / 64.0) * 64.0);
    char b[96];
    std::snprintf(b, sizeof b, ", %d logical CPUs, L3 %.0f MiB, %d NUMA node(s); ", topo.logical, topo.l3_total_bytes / 1048576.0, topo.numa_nodes);
    t.topology = std::to_string(topo.p_cores) + " P-cores" + (topo.e_cores ? ", " + std::to_string(topo.e_cores) + " E-cores" : std::string()) + b + topo.source;
    const std::time_t now = std::time(nullptr);
    char ts[32] = {0};
    std::tm tmv{};
#if defined(_WIN32)
    gmtime_s(&tmv, &now);
#else
    gmtime_r(&now, &tmv);
#endif
    std::strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%SZ", &tmv);
    t.tuned_at = ts;
    return t;
}

uint64_t fit_prompt_cache_bytes(uint64_t profile_bytes, uint64_t available_ram, uint64_t model_bytes) {
    constexpr uint64_t kOs = 1ull << 30, kFloor = 32ull << 20;
    if (profile_bytes == 0 || available_ram == 0) return profile_bytes;
    const uint64_t left = available_ram > model_bytes + kOs ? (available_ram - model_bytes - kOs) / 2 : 0;
    return std::max(kFloor, std::min(profile_bytes, left));
}

namespace {

bool has_flag(const std::vector<std::string>& a, const char* f) { return std::find(a.begin(), a.end(), f) != a.end(); }
int flag_int(const std::vector<std::string>& a, const char* f, int def) {
    for (size_t i = 0; i + 1 < a.size(); i++)
        if (a[i] == f) return std::atoi(a[i + 1].c_str());
    return def;
}

}  // namespace

Launch build_launch(const LaunchInputs& in) {
    Launch out;
    const Config& c = in.cfg;
    const std::vector<std::string>& u = in.user_args;
    auto env_set = [&](const char* n) { return in.env_set && in.env_set(n); };
    auto add = [&](const std::string& a, const std::string& b = std::string()) {
        out.args.push_back(a);
        if (!b.empty()) out.args.push_back(b);
    };

    if (in.config_found && !has_flag(u, "--apex") && !has_flag(u, "--apex-exact") && !has_flag(u, "--pareto-max")) add(c.choices.mode == "exact" ? "--apex-exact" : "--apex");
    if (!in.models_dir.empty() && !has_flag(u, "--models-dir")) add("--models-dir", in.models_dir);
    if (!in.model_path.empty() && !has_flag(u, "--model")) add("--model", in.model_path);
    if (in.kind == LaunchKind::Serve || in.kind == LaunchKind::Run) {
        if (!has_flag(u, "--host")) add("--host", c.choices.host);
        if (!has_flag(u, "--port")) add("--port", std::to_string(c.choices.port));
    }
    if (in.kind == LaunchKind::Run && c.choices.ui != "window") add("--open-browser");

    int threads = flag_int(u, "--threads", -1);   // effective compute threads, for the pin list
    if (in.tuning_applies) {
        const Tuning& t = c.tuning;
        if (t.threads > 0 && !has_flag(u, "--threads") && !env_set("THREADS")) { add("--threads", std::to_string(t.threads)); threads = t.threads; }
        if (t.moe_k > 0 && !has_flag(u, "--moe-k")) add("--moe-k", std::to_string(t.moe_k));
        if (t.mtp >= 0 && !has_flag(u, "--mtp")) add("--mtp", std::to_string(t.mtp));
        if (t.prompt_cache_mb > 0 && !has_flag(u, "--prefix-cache-mb") && !env_set("PREFIX_CACHE_BYTES")) {
            const uint64_t b = fit_prompt_cache_bytes(static_cast<uint64_t>(t.prompt_cache_mb) << 20, in.avail_ram, in.model_bytes);
            add("--prefix-cache-mb", std::to_string(std::max<uint64_t>(1, b >> 20)));
        }
        int wide = 0;   // extra prefill workers (they only join prefill-sized forwards)
        // (a pin list of the user's own would be shorter than the workers: the extra ones would share cores, so no extra workers then)
        if (t.prefill_threads > threads && threads > 0 && !has_flag(u, "--threads") && !env_set("PREFILL_THREADS") && !env_set("PIN")) {
            wide = t.prefill_threads;
            out.env.push_back({"VELTRA_PREFILL_THREADS", std::to_string(wide)});
        }
        if (t.pin == "auto" && !in.no_pin && !env_set("PIN") && threads > 0) {
            std::vector<int> cpus;
            for (int cpu : in.p_core_cpus)
                if (cpu <= in.max_pin_cpu) cpus.push_back(cpu);
            const int want = std::max(threads, wide);
            if (static_cast<int>(cpus.size()) >= want) {
                cpus.resize(static_cast<size_t>(want));
                std::string list;
                for (int cpu : cpus) list += (list.empty() ? "" : ",") + std::to_string(cpu);
                out.env.push_back({"VELTRA_PIN", list});
                out.notes.push_back("compute threads pinned to the performance cores " + list + " (--no-pin or VELTRA_PIN overrides)");
            } else if (!cpus.empty()) {
                out.notes.push_back("threads not pinned: " + std::to_string(want) + " threads asked for, " + std::to_string(cpus.size()) + " performance cores can be pinned");
            }
        }
    }
    std::vector<std::string> seen = u;   // the model defaults must not repeat a flag the user or the config already set
    seen.insert(seen.end(), out.args.begin(), out.args.end());
    Launch fam;
    add_model_defaults(in.model, seen, &fam);
    for (const std::string& a : fam.args) out.args.push_back(a);
    for (const std::string& n : fam.notes) out.notes.push_back(n);
    for (const auto& e : fam.env) out.env.push_back(e);
    return out;
}

std::string model_family(const ModelFacts& f) {
    if (!f.valid) return "unknown";
    if (f.hybrid && f.moe) return f.has_mtp ? "hybrid-moe-mtp" : "hybrid-moe";
    return f.moe ? "moe" : "dense";
}

FitReport check_model_fit(uint64_t model_bytes, uint64_t avail_ram, uint64_t total_ram) {
    constexpr uint64_t kGiB = 1ull << 30;
    FitReport r;
    if (model_bytes == 0 || avail_ram == 0) return r;
    auto g = [](uint64_t b) { char s[32]; std::snprintf(s, sizeof s, "%.1f GiB", b / 1073741824.0); return std::string(s); };
    if (model_bytes + kGiB > avail_ram) {
        r.fit = Fit::Pages;
        r.message = "The model file is " + g(model_bytes) + " but only " + g(avail_ram) + " of RAM is available (" + (total_ram ? g(total_ram) + " installed, " : std::string()) +
                    "and the system needs about 1 GiB). The model is memory-mapped, so it still starts, but whatever does not fit in RAM is read from the disk while "
                    "generating, which is far slower than RAM. Close other programs, or use a smaller model or quantization.";
    } else if (model_bytes + 3 * kGiB > avail_ram) {
        r.fit = Fit::Tight;
        r.message = "The model file is " + g(model_bytes) + " and " + g(avail_ram) + " of RAM is available: it fits, but with less than 3 GiB left for the KV cache and "
                    "the prompt cache. Long prompts may slow down; close other programs if generation stalls.";
    } else {
        r.fit = Fit::Fits;
    }
    return r;
}

void add_model_defaults(const ModelFacts& f, const std::vector<std::string>& user_args, Launch* out) {
    if (model_family(f) != "hybrid-moe-mtp") return;
    const bool q36 = f.arch == "qwen3", q4 = f.arch == "qwen4";   // the architectures this tree runs with a native MTP block: Qwen3.6 and Qwen4
    if (!q36 && !q4) return;
    const std::string label = f.name.empty() ? f.arch : f.name;
    // --apex-exact alone keeps the top-6 experts of --pareto-max; the measured lossless setting of Qwen3.6 is native top-8 routing
    if (q36 && has_flag(user_args, "--apex-exact") && !has_flag(user_args, "--moe-k")) {
        out->args.push_back("--moe-k");
        out->args.push_back("8");
        out->notes.push_back("model " + label + ": --apex-exact runs native top-8 routing (--moe-k 8); pass --moe-k 6 for the faster top-6 setting");
    }
    // Qwen4: sparse outlier residual instead of the second int8 activation plane (passes the 8k-token KL gate at c=5; c=6 does not). Environment: a variable that is set wins.
    if (q4) {
        out->env.push_back({"VELTRA_OUTL", "5"});
        out->env.push_back({"VELTRA_MTP_MCOST_Q4", "1"});   // measured verify-pass cost table of Qwen4 for the draft-length accountant
        out->notes.push_back("model " + label + ": VELTRA_OUTL=5 (sparse outlier residual, exact quality gate passed); set VELTRA_OUTL=0 to turn it off");
    }
    for (size_t i = 0; i + 1 < user_args.size(); i++)
        if (user_args[i] == "--mtp" && user_args[i + 1] == "0") return;      // the user switched MTP off: leave it alone
    std::string added;
    if (!has_flag(user_args, "--mtp")) { out->args.push_back("--mtp"); out->args.push_back("1"); added += " --mtp 1"; }
    if (!has_flag(user_args, "--mtp-k") && !has_flag(user_args, "--apex-turbo")) {
        const char* k = q4 ? "1" : "6";   // with --adaptive-draft this is the base length; the draft head's confidence pushes it beyond or stops early
        out->args.push_back("--mtp-k"); out->args.push_back(k); added += std::string(" --mtp-k ") + k;
    }
    // Qwen3.6 in exact (top-8) mode: --adaptive-draft measured about 5% slower than fixed --mtp-k 6 (docs/BENCHMARKS.md), so it is not added there
    if (!has_flag(user_args, "--adaptive-draft") && !(q36 && has_flag(user_args, "--apex-exact"))) { out->args.push_back("--adaptive-draft"); added += " --adaptive-draft"; }
    // n-gram extension of the draft chain: a measured win on Qwen4 (+7.8%), slower on Qwen3.6
    out->env.push_back({"VELTRA_ADAPT_NGRAM", q4 ? "1" : "0"});
    if (!added.empty()) out->notes.push_back("model " + label + " has a native MTP block:" + added + " (same tokens as without MTP; --mtp 0 turns it off, --adaptive-draft 0 uses fixed draft lengths)");
}

ConvertKind convert_kind(const std::string& model_type) {
    if (model_type == "qwen3") return ConvertKind::Dense;
    if (model_type == "qwen3_moe") return ConvertKind::Moe;
    if (model_type == "qwen3_5_moe") return ConvertKind::HybridMoe;
    if (model_type == "qwen4_moe") return ConvertKind::Qwen4;
    return ConvertKind::Unsupported;
}

}  // namespace veltra::cfg
