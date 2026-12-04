// engine/cpu_topology.cpp - see cpu_topology.h.
#include "cpu_topology.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>
#include <utility>

#if defined(_WIN32)
#  ifndef _WIN32_WINNT
#    define _WIN32_WINNT 0x0A00
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <sched.h>
#endif

namespace veltra {
namespace {

// A core class split needs a clear gap: slower cores run at less than this fraction of the fastest ones.
constexpr double kClassGap = 0.75;

std::string read_small(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

// fastest class = 1, the rest 0, when the slowest value is below kClassGap of the fastest; false when all values are alike or missing
bool split_by_value(const std::vector<long>& v, std::vector<int>* cls) {
    if (v.empty() || std::find(v.begin(), v.end(), -1L) != v.end()) return false;
    const long mx = *std::max_element(v.begin(), v.end()), mn = *std::min_element(v.begin(), v.end());
    if (mx <= 0 || mn >= kClassGap * mx) return false;
    cls->clear();
    for (long x : v) cls->push_back(x >= kClassGap * mx ? 1 : 0);
    return true;
}

}  // namespace

std::vector<int> parse_cpu_list(const std::string& s) {
    std::vector<int> r;
    size_t i = 0;
    while (i < s.size()) {
        char* end = nullptr;
        const long a = std::strtol(s.c_str() + i, &end, 10);
        if (end == s.c_str() + i) break;
        long b = a;
        i = static_cast<size_t>(end - s.c_str());
        if (i < s.size() && s[i] == '-') {
            b = std::strtol(s.c_str() + i + 1, &end, 10);
            i = static_cast<size_t>(end - s.c_str());
        }
        for (long c = a; c <= b && c < 65536; c++) r.push_back(static_cast<int>(c));
        if (i < s.size() && s[i] == ',') i++;
        else break;
    }
    return r;
}

uint64_t parse_cache_size(const std::string& s) {
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || v <= 0) return 0;
    uint64_t mul = 1;
    if (*end == 'K' || *end == 'k') mul = 1024ull;
    else if (*end == 'M' || *end == 'm') mul = 1024ull * 1024;
    else if (*end == 'G' || *end == 'g') mul = 1024ull * 1024 * 1024;
    return static_cast<uint64_t>(v * static_cast<double>(mul));
}

CpuTopology topology_from_cores(const std::vector<CoreRecord>& cores, const std::string& source) {
    CpuTopology t;
    t.source = source;
    t.physical = static_cast<int>(cores.size());
    int top = 0;
    for (const CoreRecord& c : cores) {
        t.logical += static_cast<int>(c.cpus.size());
        top = std::max(top, c.perf_class);
    }
    // one CPU per core, grouped by L3 instance, then dealt out round-robin across the groups
    auto spread = [&](bool want_p) {
        std::vector<std::pair<int, std::vector<int>>> groups;   // (l3, cpus) in order of first appearance; -1 = each core its own group
        for (const CoreRecord& c : cores) {
            if (c.cpus.empty() || (c.perf_class == top) != want_p) continue;
            auto it = std::find_if(groups.begin(), groups.end(), [&](const auto& g) { return c.l3 >= 0 && g.first == c.l3; });
            if (it == groups.end()) { groups.push_back({c.l3, {}}); it = groups.end() - 1; }
            it->second.push_back(c.cpus.front());
        }
        std::vector<int> out;
        for (size_t round = 0;; round++) {
            bool any = false;
            for (const auto& g : groups)
                if (round < g.second.size()) { out.push_back(g.second[round]); any = true; }
            if (!any) break;
        }
        return out;
    };
    t.p_core_cpus = spread(true);
    t.e_core_cpus = spread(false);
    t.p_cores = static_cast<int>(t.p_core_cpus.size());
    t.e_cores = static_cast<int>(t.e_core_cpus.size());
    t.hybrid = t.e_cores > 0;
    return t;
}

bool read_sysfs_topology(const std::string& sys_root, const std::vector<int>* allowed, CpuTopology* out) {
    namespace fs = std::filesystem;
    const std::string cpu_root = sys_root + "/devices/system/cpu/";
    std::vector<int> cpus = parse_cpu_list(read_small(cpu_root + "online"));
    if (cpus.empty()) {   // no "online" file: the cpuN directories
        std::error_code ec;
        for (const auto& de : fs::directory_iterator(cpu_root, ec)) {
            const std::string n = de.path().filename().string();
            if (n.size() > 3 && n.compare(0, 3, "cpu") == 0 && std::all_of(n.begin() + 3, n.end(), [](unsigned char c) { return std::isdigit(c) != 0; }))
                cpus.push_back(std::atoi(n.c_str() + 3));
        }
        std::sort(cpus.begin(), cpus.end());
    }
    if (cpus.empty()) return false;
    const std::vector<int> all_online = cpus;
    bool restricted = false;
    if (allowed) {
        std::vector<int> k;
        for (int c : cpus)
            if (std::find(allowed->begin(), allowed->end(), c) != allowed->end()) k.push_back(c);
        if (!k.empty() && k.size() < cpus.size()) { cpus = k; restricted = true; }
    }

    // core class per CPU
    std::vector<int> cls(cpus.size(), 1);
    std::string how = "physical cores";
    const std::vector<int> pc = parse_cpu_list(read_small(sys_root + "/devices/cpu_core/cpus"));   // Intel hybrid: the P-core CPUs
    std::vector<int> split;
    if (!pc.empty() && std::any_of(cpus.begin(), cpus.end(), [&](int c) { return std::find(pc.begin(), pc.end(), c) == pc.end(); })) {
        for (size_t i = 0; i < cpus.size(); i++) cls[i] = std::find(pc.begin(), pc.end(), cpus[i]) != pc.end() ? 1 : 0;
        how = "hybrid CPU: P-cores from /sys/devices/cpu_core";
    } else {
        std::vector<long> cap, freq;
        for (int c : cpus) {
            const std::string b = cpu_root + "cpu" + std::to_string(c) + "/";
            const std::string a = read_small(b + "cpu_capacity"), f = read_small(b + "cpufreq/cpuinfo_max_freq");
            cap.push_back(a.empty() ? -1 : std::atol(a.c_str()));
            freq.push_back(f.empty() ? -1 : std::atol(f.c_str()));
        }
        if (split_by_value(cap, &split)) { cls = split; how = "hybrid CPU: cpu_capacity"; }
        else if (split_by_value(freq, &split)) { cls = split; how = "hybrid CPU: grouped by maximum frequency (heuristic)"; }
    }

    // L3: one size per distinct shared_cpu_list; remember which instance each CPU belongs to
    std::map<std::string, int> l3_index;
    std::map<int, int> cpu_l3;
    uint64_t l3_total = 0;
    for (int c : all_online) {
        for (int idx = 0; idx < 10; idx++) {
            const std::string b = cpu_root + "cpu" + std::to_string(c) + "/cache/index" + std::to_string(idx) + "/";
            const std::string level = read_small(b + "level");
            if (level.empty()) continue;
            if (level != "3" || read_small(b + "type") == "Instruction") continue;
            const std::string shared = read_small(b + "shared_cpu_list");
            const std::string key = shared.empty() ? "cpu" + std::to_string(c) : shared;
            auto it = l3_index.find(key);
            if (it == l3_index.end()) {
                it = l3_index.emplace(key, static_cast<int>(l3_index.size())).first;
                l3_total += parse_cache_size(read_small(b + "size"));
            }
            cpu_l3[c] = it->second;
            break;
        }
    }

    // physical cores = distinct (package, core id); CPUs without topology files count as their own core
    std::vector<CoreRecord> cores;
    std::map<std::pair<long, long>, size_t> index;
    for (size_t i = 0; i < cpus.size(); i++) {
        const std::string base = cpu_root + "cpu" + std::to_string(cpus[i]) + "/topology/";
        const std::string pk = read_small(base + "physical_package_id"), co = read_small(base + "core_id");
        const std::pair<long, long> key = co.empty() ? std::make_pair(-1L - cpus[i], -1L) : std::make_pair(pk.empty() ? 0L : std::atol(pk.c_str()), std::atol(co.c_str()));
        auto it = index.find(key);
        if (it == index.end()) {
            it = index.emplace(key, cores.size()).first;
            const auto l3 = cpu_l3.find(cpus[i]);
            cores.push_back({{}, cls[i], l3 == cpu_l3.end() ? -1 : l3->second});
        }
        cores[it->second].cpus.push_back(cpus[i]);
    }
    *out = topology_from_cores(cores, how);
    if (!out->hybrid && out->logical > out->physical) out->source = "physical cores (SMT siblings left out)";
    if (restricted) out->source += ", affinity mask";

    out->l3_total_bytes = l3_total;
    out->l3_instances = static_cast<int>(l3_index.size());
    // NUMA nodes
    std::vector<int> nodes = parse_cpu_list(read_small(sys_root + "/devices/system/node/online"));
    if (nodes.empty()) {
        std::error_code ec;
        for (const auto& de : fs::directory_iterator(sys_root + "/devices/system/node", ec)) {
            const std::string n = de.path().filename().string();
            if (n.size() > 4 && n.compare(0, 4, "node") == 0 && std::all_of(n.begin() + 4, n.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) nodes.push_back(0);
        }
    }
    out->numa_nodes = std::max<int>(1, static_cast<int>(nodes.size()));
    return true;
}

namespace {

CpuTopology unknown_topology() {
    CpuTopology t;
    unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    t.logical = static_cast<int>(hw);
#if defined(__x86_64__) || defined(_M_X64)
    if (hw >= 8 && hw % 2 == 0) hw /= 2;   // x86 with SMT
#endif
    t.physical = t.p_cores = static_cast<int>(hw);
    t.source = "topology unknown, logical CPUs (halved with SMT)";
    return t;
}

}  // namespace

#if defined(_WIN32)

CpuTopology detect_topology() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    if (len == 0) return unknown_topology();
    std::vector<unsigned char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationAll, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len)) return unknown_topology();
    std::vector<CoreRecord> cores;
    uint64_t l3 = 0;
    int l3_n = 0, nodes = 0;
    std::map<int, int> cpu_l3;   // logical CPU (group * 64 + bit) -> index of its L3 instance
    for (DWORD off = 0; off < len;) {
        const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (e->Size == 0) break;
        if (e->Relationship == RelationProcessorCore) {
            CoreRecord c;
            c.perf_class = reinterpret_cast<const unsigned char*>(&e->Processor)[1];   // EfficiencyClass (higher = faster)
            for (WORD g = 0; g < e->Processor.GroupCount; g++)
                for (int bit = 0; bit < 64; bit++)
                    if ((static_cast<unsigned long long>(e->Processor.GroupMask[g].Mask) >> bit) & 1) c.cpus.push_back(e->Processor.GroupMask[g].Group * 64 + bit);
            std::sort(c.cpus.begin(), c.cpus.end());
            cores.push_back(std::move(c));
        } else if (e->Relationship == RelationCache && e->Cache.Level == 3 && e->Cache.Type != CacheInstruction) {
            l3 += e->Cache.CacheSize;
            const GROUP_AFFINITY& ga = e->Cache.GroupMask;
            for (int bit = 0; bit < 64; bit++)
                if ((static_cast<unsigned long long>(ga.Mask) >> bit) & 1) cpu_l3[ga.Group * 64 + bit] = l3_n;
            l3_n++;
        } else if (e->Relationship == RelationNumaNode) {
            nodes++;
        }
        off += e->Size;
    }
    if (cores.empty()) return unknown_topology();
    for (CoreRecord& c : cores) {
        if (c.cpus.empty()) continue;
        const auto it = cpu_l3.find(c.cpus.front());
        if (it != cpu_l3.end()) c.l3 = it->second;
    }
    CpuTopology t = topology_from_cores(cores, "physical cores");
    if (t.hybrid) t.source = "hybrid CPU: Windows EfficiencyClass";
    else if (t.logical > t.physical) t.source = "physical cores (SMT siblings left out)";
    t.l3_total_bytes = l3;
    t.l3_instances = l3_n;
    t.numa_nodes = std::max(1, nodes);
    return t;
}

#else

CpuTopology detect_topology() {
    std::vector<int> allowed;
#  if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0)   // only the CPUs this process may run on (containers, taskset)
        for (int c = 0; c < CPU_SETSIZE; c++)
            if (CPU_ISSET(c, &set)) allowed.push_back(c);
#  endif
    CpuTopology t;
    if (read_sysfs_topology("/sys", allowed.empty() ? nullptr : &allowed, &t)) return t;
    return unknown_topology();
}

#endif

}  // namespace veltra
