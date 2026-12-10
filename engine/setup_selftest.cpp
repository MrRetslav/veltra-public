// engine/setup_selftest.cpp - see setup_selftest.h.
#include "setup_selftest.h"

#include "cpu_topology.h"
#include "membw.h"
#include "prefix_budget.h"
#include "veltra_config.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace veltra {
namespace {

namespace fs = std::filesystem;

struct Check {
    std::string* report;
    int failures = 0;
    void operator()(bool ok, const std::string& name) {
        *report += std::string(ok ? "ok   " : "FAIL ") + "setup: " + name + "\n";
        if (!ok) failures++;
    }
};

void write_file(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f << text;
}

struct FixCpu {
    int cpu = 0, pkg = 0, core = 0;
    int l3 = -1;                  // L3 group, -1 = no cache files
    std::string capacity, freq;   // "" = file missing
};

// A sysfs tree like the kernel's, reduced to the files the reader looks at.
void make_sysfs(const fs::path& root, const std::vector<FixCpu>& cpus, const std::string& online, const std::string& cpu_core, const std::string& nodes,
                const std::string& l3_size = "16384K") {
    const fs::path c = root / "devices/system/cpu";
    if (!online.empty()) write_file(c / "online", online + "\n");
    if (!cpu_core.empty()) write_file(root / "devices/cpu_core/cpus", cpu_core + "\n");
    if (!nodes.empty()) write_file(root / "devices/system/node/online", nodes + "\n");
    for (const FixCpu& x : cpus) {
        const fs::path d = c / ("cpu" + std::to_string(x.cpu));
        write_file(d / "topology/physical_package_id", std::to_string(x.pkg) + "\n");
        write_file(d / "topology/core_id", std::to_string(x.core) + "\n");
        if (!x.capacity.empty()) write_file(d / "cpu_capacity", x.capacity + "\n");
        if (!x.freq.empty()) write_file(d / "cpufreq/cpuinfo_max_freq", x.freq + "\n");
        write_file(d / "cache/index0/level", "1\n");
        write_file(d / "cache/index0/type", "Data\n");
        write_file(d / "cache/index0/size", "32K\n");
        if (x.l3 >= 0) {
            std::string shared;
            for (const FixCpu& y : cpus)
                if (y.l3 == x.l3) shared += (shared.empty() ? "" : ",") + std::to_string(y.cpu);
            write_file(d / "cache/index3/level", "3\n");
            write_file(d / "cache/index3/type", "Unified\n");
            write_file(d / "cache/index3/size", l3_size + "\n");
            write_file(d / "cache/index3/shared_cpu_list", shared + "\n");
        }
    }
}

std::vector<FixCpu> zen2_like() {   // 12 cores x 2 threads, 4 L3 groups of 3 cores
    std::vector<FixCpu> v;
    for (int t = 0; t < 2; t++)
        for (int core = 0; core < 12; core++) v.push_back({core + 12 * t, 0, core, core / 3, "", ""});
    return v;
}

bool eq(const std::vector<int>& a, const std::vector<int>& b) { return a == b; }

void test_topology(Check& check, const fs::path& tmp) {
    check(parse_cpu_list("0-3,8,10-11") == std::vector<int>({0, 1, 2, 3, 8, 10, 11}), "cpu list 0-3,8,10-11");
    check(parse_cpu_list("").empty() && parse_cpu_list("x").empty(), "cpu list: empty and garbage");
    check(parse_cache_size("32768K") == 32768ull * 1024 && parse_cache_size("32M") == 32ull << 20 && parse_cache_size("1G") == 1ull << 30 && parse_cache_size("") == 0,
          "cache size strings");

    {   // Zen 2 desktop: SMT, 4 L3 instances
        const fs::path r = tmp / "zen2";
        make_sysfs(r, zen2_like(), "0-23", "", "0");
        CpuTopology t;
        const bool ok = read_sysfs_topology(r.string(), nullptr, &t);
        check(ok && t.logical == 24 && t.physical == 12 && t.p_cores == 12 && t.e_cores == 0 && !t.hybrid, "zen2-like: 12 cores / 24 threads, not hybrid");
        check(t.l3_total_bytes == 64ull << 20 && t.l3_instances == 4 && t.numa_nodes == 1, "zen2-like: L3 4 x 16 MiB = 64 MiB, one NUMA node");
        check(eq(t.p_core_cpus, {0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11}), "zen2-like: pin order spreads over the L3 instances, no SMT siblings");
        CpuTopology a;
        const std::vector<int> allowed = {0, 1, 2, 12, 13, 14};
        const bool ok2 = read_sysfs_topology(r.string(), &allowed, &a);
        check(ok2 && a.logical == 6 && a.physical == 3 && a.source.find("affinity mask") != std::string::npos, "zen2-like: affinity mask limits the CPUs");
    }
    {   // Intel hybrid: 8 P-cores with HT (cpus 0-15), 8 E-cores (cpus 16-23), one L3, two NUMA-less
        const fs::path r = tmp / "hybrid";
        std::vector<FixCpu> v;
        for (int core = 0; core < 8; core++) { v.push_back({2 * core, 0, core, 0, "", ""}); v.push_back({2 * core + 1, 0, core, 0, "", ""}); }
        for (int e = 0; e < 8; e++) v.push_back({16 + e, 0, 16 + e, 0, "", ""});
        make_sysfs(r, v, "0-23", "0-15", "0", "30720K");
        CpuTopology t;
        const bool ok = read_sysfs_topology(r.string(), nullptr, &t);
        check(ok && t.hybrid && t.p_cores == 8 && t.e_cores == 8 && t.physical == 16 && t.logical == 24, "hybrid: 8 P + 8 E cores");
        check(eq(t.p_core_cpus, {0, 2, 4, 6, 8, 10, 12, 14}) && eq(t.e_core_cpus, {16, 17, 18, 19, 20, 21, 22, 23}), "hybrid: P-core list has no SMT siblings and no E-cores");
        check(t.source.find("cpu_core") != std::string::npos && t.l3_total_bytes == 30ull << 20, "hybrid: source and L3 size");
    }
    {   // ARM big.LITTLE through cpu_capacity
        const fs::path r = tmp / "arm";
        std::vector<FixCpu> v;
        for (int i = 0; i < 8; i++) v.push_back({i, 0, i, -1, i < 4 ? "430" : "1024", ""});
        make_sysfs(r, v, "0-7", "", "0");
        CpuTopology t;
        const bool ok = read_sysfs_topology(r.string(), nullptr, &t);
        check(ok && t.hybrid && t.p_cores == 4 && t.e_cores == 4 && eq(t.p_core_cpus, {4, 5, 6, 7}) && t.l3_total_bytes == 0, "cpu_capacity: the 4 big cores are P");
    }
    {   // no capacity file: grouping by maximum frequency; small spread = not hybrid
        const fs::path r = tmp / "freq";
        std::vector<FixCpu> v;
        for (int i = 0; i < 8; i++) v.push_back({i, 0, i, -1, "", i < 4 ? "4800000" : "2400000"});
        make_sysfs(r, v, "0-7", "", "0");
        CpuTopology t;
        check(read_sysfs_topology(r.string(), nullptr, &t) && t.hybrid && t.p_cores == 4 && t.source.find("frequency") != std::string::npos, "max frequency grouping finds 4 fast + 4 slow cores");
        const fs::path r2 = tmp / "freq2";
        std::vector<FixCpu> w;
        for (int i = 0; i < 8; i++) w.push_back({i, 0, i, -1, "", i % 2 ? "4700000" : "4500000"});
        make_sysfs(r2, w, "0-7", "", "0");
        CpuTopology u;
        check(read_sysfs_topology(r2.string(), nullptr, &u) && !u.hybrid && u.p_cores == 8, "4.5 vs 4.7 GHz boost spread is not a hybrid CPU");
    }
    {   // nothing but the online list; and nothing at all; two NUMA nodes
        const fs::path r = tmp / "bare";
        write_file(r / "devices/system/cpu/online", "0-3\n");
        CpuTopology t;
        check(read_sysfs_topology(r.string(), nullptr, &t) && t.physical == 4 && t.p_cores == 4 && eq(t.p_core_cpus, {0, 1, 2, 3}), "no topology files: every CPU counts as a core");
        CpuTopology none;
        check(!read_sysfs_topology((tmp / "empty").string(), nullptr, &none), "no sysfs at all: reader says no");
        const fs::path r2 = tmp / "numa";
        make_sysfs(r2, {{0, 0, 0, 0, "", ""}, {1, 1, 0, 1, "", ""}}, "0-1", "", "0-1");
        CpuTopology n;
        check(read_sysfs_topology(r2.string(), nullptr, &n) && n.numa_nodes == 2 && n.physical == 2 && n.l3_instances == 2, "two packages: 2 NUMA nodes, 2 L3 instances, 2 cores");
    }
    {   // the shared builder (Windows feeds it with EfficiencyClass)
        std::vector<CoreRecord> cores = {{{0, 1}, 1, 0}, {{2, 3}, 1, 0}, {{4}, 0, 1}, {{5}, 0, 1}};
        const CpuTopology t = topology_from_cores(cores, "test");
        check(t.hybrid && t.p_cores == 2 && t.e_cores == 2 && t.logical == 6 && eq(t.p_core_cpus, {0, 2}), "topology_from_cores: efficiency classes");
    }
    {   // the real machine: whatever it is, the numbers must be consistent
        const CpuTopology t = detect_topology();
        check(t.logical >= 1 && t.physical >= 1 && t.physical <= t.logical && t.p_cores >= 1 && t.p_cores <= t.physical &&
                  (t.p_core_cpus.empty() || static_cast<int>(t.p_core_cpus.size()) == t.p_cores),
              "detect_topology() on this machine is consistent (" + std::to_string(t.p_cores) + " P-cores, " + std::to_string(t.logical) + " logical, source: " + t.source + ")");
    }
}

void test_membw(Check& check) {
    using membw::Sample;
    check(membw::candidate_counts(12, 12, 24) == std::vector<int>({6, 12, 24}), "candidate thread counts 12/12/24");
    check(membw::candidate_counts(8, 8, 16) == std::vector<int>({4, 8, 16}) && membw::candidate_counts(1, 1, 1) == std::vector<int>({1}) &&
              membw::candidate_counts(4, 4, 4) == std::vector<int>({2, 4}) && membw::candidate_counts(8, 12, 20, 8) == std::vector<int>({4, 8}),
          "candidate thread counts: de-duplicated, ascending, capped");
    check(membw::buffer_bytes_for(64ull << 20, 0) == 256ull << 20 && membw::buffer_bytes_for(128ull << 20, 0) == 512ull << 20 &&
              membw::buffer_bytes_for(1ull << 30, 0) == 1ull << 30 && membw::buffer_bytes_for(64ull << 20, 1ull << 30) == 128ull << 20,
          "buffer size: max(256 MiB, 4 x L3), at most 1 GiB and 1/8 of the free RAM");
    // synthetic curves
    const std::vector<Sample> sat = {{1, 9}, {2, 17}, {4, 27}, {6, 30.5}, {8, 31.2}, {12, 31.5}, {24, 31.4}};
    check(membw::pick_threads(sat) == 6, "pick_threads: saturating curve -> 6 (30.5 >= 95% of 31.5)");
    const std::vector<Sample> rising = {{4, 10}, {8, 19}, {16, 36}};
    check(membw::pick_threads(rising) == 16, "pick_threads: still rising -> the largest count");
    const std::vector<Sample> flat = {{2, 20}, {4, 20.1}, {8, 19.9}};
    check(membw::pick_threads(flat) == 2, "pick_threads: flat curve -> the smallest count");
    check(membw::pick_threads({}) == 0 && membw::pick_threads({{4, 0}}) == 0, "pick_threads: nothing measured -> 0");
    check(membw::pick_threads({{12, 30}, {6, 20}, {24, 29.9}}) == 12, "pick_threads: order of the samples does not matter");
    const double g = membw::measure_gbs(2, 8u << 20, 1);
    check(g > 0.1, "measure_gbs works (" + std::to_string(g) + " GB/s on 2 threads, 8 MiB)");
    const auto sw = membw::sweep({1, 2}, 8u << 20, 1, 5.0);
    check(sw.size() == 2 && sw[0].threads == 1 && sw[1].gbs > 0, "sweep returns one sample per count");
}

void test_tuning(Check& check) {
    cfg::TuneInputs in;
    CpuTopology t;
    t.logical = 24; t.physical = 12; t.p_cores = 12;
    for (int i = 0; i < 12; i++) t.p_core_cpus.push_back(i);
    in.topology = t;
    in.curve = {{6, 30.5}, {12, 31.5}, {24, 31.4}};
    in.ram_total_gib = 64; in.ram_free_gib = 40;
    cfg::Tuning r = cfg::derive_tuning(in);
    check(r.threads == 6 && r.prefill_threads == 12 && r.pin == "auto" && r.prompt_cache_mb == 2048, "tuning: 6 decode threads, prefill up to 12, pinned, cache capped at 2 GiB");
    check(r.bandwidth_gbs == 31.5 && r.curve.size() == 3 && !r.tuned_at.empty() && !r.topology.empty(), "tuning: records the measurement");
    in.curve = {{6, 20}, {12, 30}, {24, 40}};   // SMT would still help: never more threads than P-cores
    check(cfg::derive_tuning(in).threads == 12, "tuning: never more threads than performance cores");
    in.curve = {};
    in.topology.p_core_cpus.clear();
    r = cfg::derive_tuning(in);
    check(r.threads == 12 && r.prefill_threads == 0 && r.pin == "off", "tuning: no measurement and no CPU list -> all P-cores, unpinned");
    in.ram_free_gib = 1.0;
    check(cfg::derive_tuning(in).prompt_cache_mb == 256, "tuning: prompt cache floor 256 MiB");
    in.ram_free_gib = 8.0;
    check(cfg::derive_tuning(in).prompt_cache_mb == 768, "tuning: prompt cache is 10% of the free RAM, in steps of 64 MiB");
    check(cfg::fit_prompt_cache_bytes(2048ull << 20, 0, 0) == 2048ull << 20 && cfg::fit_prompt_cache_bytes(0, 8ull << 30, 4ull << 30) == 0, "cache fit: unknown RAM / unlimited profile unchanged");
    check(cfg::fit_prompt_cache_bytes(2048ull << 20, 8ull << 30, 4ull << 30) == 1536ull << 20, "cache fit: half of what is left after the model and 1 GiB for the OS");
    check(cfg::fit_prompt_cache_bytes(2048ull << 20, 4ull << 30, 4ull << 30) == 32ull << 20, "cache fit: no room -> 32 MiB floor, never 0 (= unlimited)");
}

void test_config(Check& check, const fs::path& tmp) {
    cfg::Config c;
    c.machine = cfg::make_fingerprint("  AMD  Ryzen 9\t3900  ", 12, 24, 125.7);
    c.tuning.threads = 8; c.tuning.prefill_threads = 12; c.tuning.pin = "off"; c.tuning.prompt_cache_mb = 1024; c.tuning.moe_k = 5; c.tuning.mtp = 1;
    c.tuning.bandwidth_gbs = 31.5; c.tuning.curve = {{6, 30.5}, {12, 31.5}}; c.tuning.tuned_at = "2026-12-02T10:00:00Z"; c.tuning.topology = "12 P-cores \"quoted\"";
    c.choices.mode = "exact"; c.choices.model = "C:\\Models\\q.vlt"; c.choices.models_dir = "/data/models"; c.choices.host = "127.0.0.1"; c.choices.port = 8090; c.choices.ui = "browser";
    cfg::Config d;
    std::string err;
    const std::string js = cfg::to_json(c);
    check(cfg::parse_config(js, &d, &err) == cfg::LoadStatus::Ok, "config: own output parses");
    check(d.machine.cpu == "AMD Ryzen 9 3900" && d.machine.physical == 12 && d.machine.logical == 24 && d.machine.ram_bucket == c.machine.ram_bucket, "config: fingerprint round trip, whitespace collapsed");
    check(d.tuning.threads == 8 && d.tuning.prefill_threads == 12 && d.tuning.pin == "off" && d.tuning.prompt_cache_mb == 1024 && d.tuning.moe_k == 5 && d.tuning.mtp == 1 &&
              d.tuning.curve.size() == 2 && d.tuning.curve[1].threads == 12 && std::abs(d.tuning.curve[1].gbs - 31.5) < 0.05 && d.tuning.tuned_at == c.tuning.tuned_at &&
              d.tuning.topology == c.tuning.topology,
          "config: tuning round trip");
    check(d.choices.mode == "exact" && d.choices.model == c.choices.model && d.choices.models_dir == "/data/models" && d.choices.port == 8090 && d.choices.ui == "browser", "config: choices round trip (backslashes, quotes)");
    std::string lower = js;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char x) { return static_cast<char>(std::tolower(x)); });
    check(lower.find("token") == std::string::npos && lower.find("hf_") == std::string::npos, "config: nothing about a Hugging Face token is stored");
    // tolerant parser
    cfg::Config e;
    const std::string odd = "{\"schema\":7,\"extra\":{\"x\":[1,2]},\"tuning\":{\"threads\":\"abc\",\"pin\":\"weird\",\"prompt_cache_mb\":-5,\"mtp\":5},\"choices\":{\"mode\":\"fast\",\"port\":99999,\"host\":\"\"}}";
    check(cfg::parse_config(odd, &e, &err) == cfg::LoadStatus::Ok && e.schema == 7 && e.tuning.threads == 0 && e.tuning.pin == "auto" && e.tuning.prompt_cache_mb == 0 &&
              e.tuning.mtp == -1 && e.choices.mode == "apex" && e.choices.port == 8080 && e.choices.host == "127.0.0.1" && !e.tuned(),
          "config: unknown keys ignored, bad values fall back to the defaults");
    check(cfg::parse_config("{not json", &e, &err) == cfg::LoadStatus::Corrupt && !err.empty() && cfg::parse_config("[]", &e, &err) == cfg::LoadStatus::Corrupt &&
              cfg::parse_config("", &e, &err) == cfg::LoadStatus::Corrupt,
          "config: broken JSON is reported as corrupt");
    // files
    const std::string path = (tmp / "cfgdir" / "config.json").string();
    fs::create_directories(tmp / "cfgdir");
    check(cfg::load_config(&e, &err, path) == cfg::LoadStatus::Missing, "config: missing file is reported as missing");
    check(cfg::save_config(c, &err, path) && cfg::load_config(&d, &err, path) == cfg::LoadStatus::Ok && d.tuning.threads == 8, "config: save + load");
    c.tuning.threads = 6;
    check(cfg::save_config(c, &err, path) && cfg::load_config(&d, &err, path) == cfg::LoadStatus::Ok && d.tuning.threads == 6, "config: overwrite replaces the file");
    check(!fs::exists(path + ".tmp"), "config: no temporary file is left behind");
    check(!cfg::save_config(c, &err, (tmp / "no" / "such" / "dir" / "config.json").string()) && !err.empty() && !fs::exists(tmp / "no"), "config: a failed write reports the error and creates nothing");
    write_file(path, "{broken");
    check(cfg::load_config(&e, &err, path) == cfg::LoadStatus::Corrupt, "config: a truncated file on disk is corrupt, not missing");
    // fingerprint
    using cfg::make_fingerprint;
    check(cfg::ram_bucket_for(15.6) == cfg::ram_bucket_for(16.0) && cfg::ram_bucket_for(16.0) != cfg::ram_bucket_for(32.0) && cfg::ram_bucket_for(125.7) == cfg::ram_bucket_for(128.0),
          "fingerprint: 15.6 and 16 GiB share a bucket, 16 and 32 do not");
    const cfg::Fingerprint a = make_fingerprint("CPU X", 8, 16, 15.6);
    check(cfg::same_machine(a, make_fingerprint("CPU  X", 8, 16, 16.0)), "fingerprint: same machine");
    check(!cfg::same_machine(a, make_fingerprint("CPU Y", 8, 16, 16.0)) && !cfg::same_machine(a, make_fingerprint("CPU X", 6, 12, 16.0)) &&
              !cfg::same_machine(a, make_fingerprint("CPU X", 8, 16, 32.0)),
          "fingerprint: other CPU, other core count or other RAM size is another machine");
}

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }
std::string after(const std::vector<std::string>& v, const std::string& s) {
    for (size_t i = 0; i + 1 < v.size(); i++)
        if (v[i] == s) return v[i + 1];
    return "<none>";
}
std::string env_of(const cfg::Launch& l, const std::string& k) {
    for (const auto& kv : l.env)
        if (kv.first == k) return kv.second;
    return "<unset>";
}

void test_launch(Check& check) {
    cfg::LaunchInputs in;
    in.cfg.tuning.threads = 8; in.cfg.tuning.prefill_threads = 12; in.cfg.tuning.pin = "auto"; in.cfg.tuning.prompt_cache_mb = 1024;
    in.cfg.choices.mode = "apex"; in.cfg.choices.host = "127.0.0.1"; in.cfg.choices.port = 8080;
    in.tuning_applies = true;
    in.p_core_cpus = {0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11};
    in.model_path = "/m/q.vlt"; in.models_dir = "/m";
    in.env_set = [](const char*) { return false; };
    cfg::Launch l = cfg::build_launch(in);
    check(has(l.args, "--apex") && after(l.args, "--threads") == "8" && after(l.args, "--model") == "/m/q.vlt" && after(l.args, "--models-dir") == "/m" && after(l.args, "--host") == "127.0.0.1" &&
              after(l.args, "--port") == "8080" && after(l.args, "--prefix-cache-mb") == "1024",
          "launch: config fills mode, threads, model, folder, address, prompt cache");
    check(env_of(l, "VELTRA_PREFILL_THREADS") == "12" && env_of(l, "VELTRA_PIN") == "0,3,6,9,1,4,7,10,2,5,8,11", "launch: prefill workers and the pin list");
    in.config_found = false;
    check(!has(cfg::build_launch(in).args, "--apex") && !has(cfg::build_launch(in).args, "--apex-exact") && after(cfg::build_launch(in).args, "--port") == "8080",
          "launch: without a config file no mode flag is added (the server keeps its own defaults)");
    in.config_found = true;
    in.env_set = [](const char* n) { return std::string(n) == "PIN"; };
    l = cfg::build_launch(in);
    check(env_of(l, "VELTRA_PREFILL_THREADS") == "<unset>" && env_of(l, "VELTRA_PIN") == "<unset>", "launch: a pin list of the user's own gets no extra prefill workers");
    in.env_set = [](const char*) { return false; };
    in.user_args = {"--threads", "4"};
    l = cfg::build_launch(in);
    check(!has(l.args, "--threads") && env_of(l, "VELTRA_PIN") == "0,3,6,9" && env_of(l, "VELTRA_PREFILL_THREADS") == "<unset>", "launch: --threads on the command line wins (pins exactly those threads)");
    in.user_args = {"--threads", "16"};
    l = cfg::build_launch(in);
    check(env_of(l, "VELTRA_PIN") == "<unset>" && !l.notes.empty(), "launch: more threads than performance cores -> no pinning, with a note");
    in.user_args = {"--apex-exact", "--model", "/other.vlt", "--port", "9", "--prefix-cache-mb", "5"};
    l = cfg::build_launch(in);
    check(!has(l.args, "--apex") && !has(l.args, "--model") && !has(l.args, "--port") && !has(l.args, "--prefix-cache-mb") && after(l.args, "--threads") == "8",
          "launch: explicit mode / model / port / cache flags are not overridden");
    in.user_args = {"--pareto-max"};
    check(!has(cfg::build_launch(in).args, "--apex"), "launch: --pareto-max on the command line suppresses the config mode");
    in.user_args.clear();
    in.env_set = [](const char* n) { return std::string(n) == "THREADS" || std::string(n) == "PIN" || std::string(n) == "PREFIX_CACHE_BYTES" || std::string(n) == "PREFILL_THREADS"; };
    l = cfg::build_launch(in);
    check(!has(l.args, "--threads") && !has(l.args, "--prefix-cache-mb") && l.env.empty(), "launch: variables the user set are not overridden");
    in.env_set = [](const char*) { return false; };
    in.tuning_applies = false;
    l = cfg::build_launch(in);
    check(!has(l.args, "--threads") && !has(l.args, "--prefix-cache-mb") && l.env.empty() && has(l.args, "--apex"), "launch: tuning of another machine is not applied, the choices are");
    in.tuning_applies = true;
    in.cfg.choices.mode = "exact";
    check(has(cfg::build_launch(in).args, "--apex-exact"), "launch: mode exact -> --apex-exact");
    in.kind = cfg::LaunchKind::Window;
    l = cfg::build_launch(in);
    check(!has(l.args, "--host") && !has(l.args, "--port") && !has(l.args, "--open-browser"), "launch: the window picks its own address");
    in.kind = cfg::LaunchKind::Run;
    check(has(cfg::build_launch(in).args, "--open-browser"), "launch: run opens the browser");
    in.cfg.choices.ui = "window";
    check(!has(cfg::build_launch(in).args, "--open-browser"), "launch: ui window -> no browser");
    in.kind = cfg::LaunchKind::Serve;
    in.max_pin_cpu = 7;
    check(env_of(cfg::build_launch(in), "VELTRA_PIN") == "<unset>", "launch: not enough pinnable CPUs for 12 threads -> no pinning");
    in.cfg.tuning.prefill_threads = 0;
    check(env_of(cfg::build_launch(in), "VELTRA_PIN") == "0,3,6,1,4,7,2,5", "launch: CPUs above the pinnable limit are skipped");
    in.no_pin = true;
    check(env_of(cfg::build_launch(in), "VELTRA_PIN") == "<unset>", "launch: --no-pin");
}

void test_model_awareness(Check& check) {
    cfg::ModelFacts q36;   // Qwen3.6-35B-A3B: hybrid DeltaNet + MoE with a native MTP block
    q36.valid = true; q36.arch = "qwen3"; q36.name = "Qwen/Qwen3.6-35B-A3B"; q36.moe = true; q36.hybrid = true; q36.has_mtp = true;
    cfg::ModelFacts moe = q36; moe.hybrid = false; moe.has_mtp = false;
    cfg::ModelFacts dense = moe; dense.moe = false;
    cfg::ModelFacts nomtp = q36; nomtp.has_mtp = false;
    check(cfg::model_family(q36) == "hybrid-moe-mtp" && cfg::model_family(nomtp) == "hybrid-moe" && cfg::model_family(moe) == "moe" &&
          cfg::model_family(dense) == "dense" && cfg::model_family(cfg::ModelFacts()) == "unknown", "model family from the file facts");

    cfg::Launch l;
    cfg::add_model_defaults(q36, {}, &l);
    auto envv = [](const cfg::Launch& x, const char* k) { for (const auto& kv : x.env) if (kv.first == k) return kv.second; return std::string("<unset>"); };
    check(l.args == std::vector<std::string>({"--mtp", "1", "--mtp-k", "6", "--adaptive-draft"}) && l.notes.size() == 1, "defaults: Qwen3.6 gets --mtp 1 --mtp-k 6 --adaptive-draft");
    check(envv(l, "VELTRA_ADAPT_NGRAM") == "0" && envv(l, "VELTRA_OUTL") == "<unset>", "defaults: Qwen3.6 runs ADAPT_NGRAM=0 and no outlier residual");
    cfg::Launch l2;
    cfg::add_model_defaults(q36, {"--mtp", "0"}, &l2);
    check(l2.args.empty() && l2.notes.empty(), "defaults: a user --mtp 0 switches the model defaults off");
    cfg::Launch l3;
    cfg::add_model_defaults(q36, {"--mtp", "1", "--mtp-k", "3"}, &l3);
    check(l3.args == std::vector<std::string>({"--adaptive-draft"}), "defaults: a user --mtp-k is never overridden");
    cfg::Launch l3b;
    cfg::add_model_defaults(q36, {"--adaptive-draft", "0"}, &l3b);
    check(l3b.args == std::vector<std::string>({"--mtp", "1", "--mtp-k", "6"}), "defaults: a user --adaptive-draft 0 is never overridden");
    cfg::Launch l4;
    cfg::add_model_defaults(q36, {"--apex-turbo"}, &l4);
    check(l4.args == std::vector<std::string>({"--mtp", "1", "--adaptive-draft"}), "defaults: --apex-turbo keeps its own mtp-k");
    cfg::Launch l7;
    cfg::add_model_defaults(q36, {"--apex-exact"}, &l7);
    check(l7.args == std::vector<std::string>({"--moe-k", "8", "--mtp", "1", "--mtp-k", "6"}), "defaults: --apex-exact on Qwen3.6 means native top-8 routing and no --adaptive-draft (5% slower there)");
    cfg::Launch l7b;
    cfg::add_model_defaults(q36, {"--apex-exact", "--adaptive-draft"}, &l7b);
    check(!has(l7b.args, "--adaptive-draft") && has(l7b.args, "--mtp"), "defaults: an explicit --adaptive-draft is kept in exact mode");
    cfg::Launch l8;
    cfg::add_model_defaults(q36, {"--apex-exact", "--moe-k", "6", "--mtp", "0"}, &l8);
    check(l8.args.empty(), "defaults: an explicit --moe-k wins over the exact-mode default");
    cfg::Launch l9;
    cfg::add_model_defaults(q36, {"--apex"}, &l9);
    check(!has(l9.args, "--moe-k"), "defaults: --apex keeps its own expert count");
    cfg::ModelFacts q4 = q36; q4.arch = "qwen4";
    cfg::Launch l6;
    cfg::add_model_defaults(q4, {}, &l6);
    check(l6.args == std::vector<std::string>({"--mtp", "1", "--mtp-k", "1", "--adaptive-draft"}), "defaults: Qwen4 gets --mtp 1 --mtp-k 1 --adaptive-draft");
    check(envv(l6, "VELTRA_OUTL") == "5" && envv(l6, "VELTRA_ADAPT_NGRAM") == "1" && envv(l6, "VELTRA_MTP_MCOST_Q4") == "1", "defaults: Qwen4 runs OUTL=5, ADAPT_NGRAM=1 and the Qwen4 verify-cost table");
    cfg::Launch l6b;
    cfg::add_model_defaults(q4, {"--apex-exact"}, &l6b);
    check(!has(l6b.args, "--moe-k") && has(l6b.args, "--adaptive-draft"), "defaults: --apex-exact on Qwen4 does not add --moe-k (the top-8 default is a Qwen3.6 measurement)");
    cfg::Launch l6c;
    cfg::add_model_defaults(q4, {"--mtp", "0"}, &l6c);
    check(l6c.args.empty() && envv(l6c, "VELTRA_OUTL") == "5" && envv(l6c, "VELTRA_ADAPT_NGRAM") == "<unset>", "defaults: Qwen4 with --mtp 0 keeps only the outlier residual");
    cfg::ModelFacts other = q36; other.arch = "llama";
    cfg::Launch l6d;
    cfg::add_model_defaults(other, {}, &l6d);
    check(l6d.args.empty() && l6d.env.empty(), "defaults: an architecture this release does not know gets none");
    cfg::Launch l5;
    cfg::add_model_defaults(moe, {}, &l5);
    cfg::add_model_defaults(dense, {}, &l5);
    cfg::add_model_defaults(nomtp, {}, &l5);
    cfg::add_model_defaults(cfg::ModelFacts(), {}, &l5);
    check(l5.args.empty(), "defaults: nothing added for other families or an unreadable model");

    cfg::LaunchInputs in;
    in.config_found = false;
    in.kind = cfg::LaunchKind::Serve;
    in.model = q36;
    check(has(cfg::build_launch(in).args, "--mtp") && after(cfg::build_launch(in).args, "--mtp-k") == "6", "launch: model defaults apply without a config.json");
    in.cfg.tuning.threads = 8;
    in.cfg.tuning.mtp = 0;
    in.tuning_applies = true;
    check(after(cfg::build_launch(in).args, "--mtp") == "0", "launch: an mtp setting of the config beats the model default");

    check(cfg::check_model_fit(0, 8ull << 30, 16ull << 30).fit == cfg::Fit::Unknown && cfg::check_model_fit(8ull << 30, 0, 0).fit == cfg::Fit::Unknown, "fit: unknown sizes give no verdict");
    check(cfg::check_model_fit(12ull << 30, 12ull << 30, 16ull << 30).fit == cfg::Fit::Pages, "fit: model as big as the free RAM will page");
    check(cfg::check_model_fit(10ull << 30, 12ull << 30, 16ull << 30).fit == cfg::Fit::Tight, "fit: less than 3 GiB to spare is tight");
    check(cfg::check_model_fit(10ull << 30, 14ull << 30, 16ull << 30).fit == cfg::Fit::Fits && cfg::check_model_fit(10ull << 30, 14ull << 30, 16ull << 30).message.empty(), "fit: enough room says nothing");
    check(cfg::check_model_fit(12ull << 30, 8ull << 30, 16ull << 30).message.find("far slower") != std::string::npos, "fit: the paging warning explains the consequence");

    check(cfg::convert_kind("qwen3") == cfg::ConvertKind::Dense && cfg::convert_kind("qwen3_moe") == cfg::ConvertKind::Moe && cfg::convert_kind("qwen3_5_moe") == cfg::ConvertKind::HybridMoe &&
          cfg::convert_kind("qwen4_moe") == cfg::ConvertKind::Qwen4 && cfg::convert_kind("qwen4") == cfg::ConvertKind::Unsupported && cfg::convert_kind("") == cfg::ConvertKind::Unsupported && cfg::convert_kind("llama") == cfg::ConvertKind::Unsupported,
          "convert: model_type picks the converter, anything else is unsupported");
}

void test_evict(Check& check) {
    using lb::PcEntryInfo;
    using lb::pc_evict_plan;
    const std::vector<PcEntryInfo> e = {{100, 5}, {100, 3}, {100, 9}};
    check(pc_evict_plan(e, 3, 0).empty() && pc_evict_plan(e, 3, 300).empty(), "prompt cache: within the limits nothing is dropped");
    check(pc_evict_plan(e, 2, 0) == std::vector<size_t>({1}), "prompt cache: entry count only (no budget) drops the least recently used");
    check(pc_evict_plan(e, 3, 250) == std::vector<size_t>({1}) && pc_evict_plan(e, 3, 150) == std::vector<size_t>({1, 0}), "prompt cache: byte budget drops the oldest until it fits");
    check(pc_evict_plan(e, 3, 50) == std::vector<size_t>({1, 0, 2}), "prompt cache: an entry bigger than the whole budget is not kept");
}

}  // namespace

int run_setup_selftest(std::string& report) {
    Check check{&report};
    const fs::path tmp = fs::temp_directory_path() / ("veltra_setup_selftest_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(tmp, ec);
    test_topology(check, tmp);
    test_membw(check);
    test_tuning(check);
    test_config(check, tmp);
    test_launch(check);
    test_model_awareness(check);
    test_evict(check);
    fs::remove_all(tmp, ec);
    return check.failures;
}

}  // namespace veltra
