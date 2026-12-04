// engine/membw.h - the one memory-bandwidth measurement of Veltra (sequential reads, GB/s).
// Used by the marketplace speed estimates (engine/catalog.cpp) and by `veltra tune` / `veltra setup` (engine/veltra_cli.cpp),
// which sweep it over thread counts to find where this machine's memory saturates.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace veltra::membw {

struct Sample {
    int threads = 0;
    double gbs = 0;   // GB/s (1e9 bytes), best of the passes
};

// Read bandwidth with `threads` threads over a fresh buffer of `bytes` (best of `passes` passes). pin_cpus: logical CPU of thread i
// (empty = unpinned; threads beyond the list stay unpinned). Returns 0 when the buffer cannot be allocated.
double measure_gbs(int threads, size_t bytes, int passes, const std::vector<int>& pin_cpus = {});

// The same measurement for several thread counts over ONE buffer. Stops early (the remaining counts are left out) once `budget_s`
// seconds are used up. Counts are measured in the given order.
std::vector<Sample> sweep(const std::vector<int>& counts, size_t bytes, int passes, double budget_s, const std::vector<int>& pin_cpus = {});

// Buffer size for a sweep: larger than the caches, max(256 MiB, 4 x L3), but never more than 1/8 of the available RAM (0 = unknown) and
// never more than 1 GiB.
size_t buffer_bytes_for(uint64_t l3_total_bytes, uint64_t available_ram_bytes);

// Thread counts worth measuring: P/2, P, physical, logical (P = performance cores), ascending, de-duplicated, each in [1, cap].
std::vector<int> candidate_counts(int p_cores, int physical, int logical, int cap = 64);

// The smallest measured thread count whose bandwidth is at least `fraction` of the best one (0 when there are no samples).
int pick_threads(const std::vector<Sample>& samples, double fraction = 0.95);

}  // namespace veltra::membw
