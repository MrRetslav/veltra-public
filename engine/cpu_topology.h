// engine/cpu_topology.h - CPU layout of this machine, the same on Linux and Windows: physical vs logical cores, P-cores vs
// E-cores on hybrid CPUs, L3 size, NUMA nodes. Used for thread pinning and sizing (veltra tune / setup, ThreadPool, APEX).
//   Linux:   /sys/devices/system/cpu/cpuN/{topology,cache,cpu_capacity,cpufreq}, /sys/devices/cpu_core, /sys/devices/system/node
//   Windows: GetLogicalProcessorInformationEx (RelationProcessorCore + EfficiencyClass, RelationCache, RelationNumaNode)
// The sysfs reader takes the root directory as a parameter so it can be tested against fixture directories.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace veltra {

struct CoreRecord {          // one physical core as the OS reports it
    std::vector<int> cpus;   // its logical CPUs (SMT siblings), ascending
    int perf_class = 0;      // higher = faster class (Windows EfficiencyClass; Linux: 1 = P, 0 = E); equal everywhere on non-hybrid CPUs
    int l3 = -1;             // index of the L3 cache instance it belongs to (-1 = unknown)
};

struct CpuTopology {
    int logical = 0, physical = 0;
    int p_cores = 0, e_cores = 0;     // physical cores of the fastest class / of all slower classes
    bool hybrid = false;              // more than one core class
    std::vector<int> p_core_cpus;     // one logical CPU per P-core (SMT siblings left out) = where to pin compute threads, in this order:
                                      // spread round-robin over the L3 instances (chiplet CPUs reach more memory bandwidth with few threads that way)
    std::vector<int> e_core_cpus;
    uint64_t l3_total_bytes = 0;      // all L3 instances together (0 = unknown)
    int l3_instances = 0;
    int numa_nodes = 1;
    std::string source;               // how the P/E split was decided ("topology unknown" = nothing could be read)
};

// P/E split and counts from a list of physical cores. perf_class decides: the highest class is P, the rest E. The CPU lists come out
// ordered round-robin over the L3 instances (CoreRecord::l3); cores without L3 information keep their order.
CpuTopology topology_from_cores(const std::vector<CoreRecord>& cores, const std::string& source);

// "0-3,8,10-11" -> {0,1,2,3,8,10,11}
std::vector<int> parse_cpu_list(const std::string& s);
// "32768K" / "32M" / "1G" / "512" (bytes) -> bytes, 0 when unparsable
uint64_t parse_cache_size(const std::string& s);

// Reads a sysfs tree rooted at `sys_root` (normally "/sys"). `allowed` (optional): only these logical CPUs count (affinity mask).
// False when the tree has no usable CPU list.
bool read_sysfs_topology(const std::string& sys_root, const std::vector<int>* allowed, CpuTopology* out);

// This machine. Never fails: when nothing can be read the result has source "topology unknown", physical = logical / 2 on x86 with
// SMT (>= 8 even logical CPUs) else logical, and no p_core_cpus (so nothing gets pinned).
CpuTopology detect_topology();

}  // namespace veltra
