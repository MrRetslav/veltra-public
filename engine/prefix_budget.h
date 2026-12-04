// engine/prefix_budget.h - which entries of the hybrid prompt cache to drop so that it stays within a count and a byte budget.
// Pure function (engine/engine.cpp uses it; tested in engine/setup_selftest.cpp).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace lb {

struct PcEntryInfo {
    size_t bytes = 0;
    uint64_t stamp = 0;   // last use; the smallest is dropped first
};

// Indices to drop (least recently used first) until at most `max_entries` remain and, when budget_bytes > 0, their bytes fit the budget.
// budget_bytes == 0 means no byte limit (the historical behaviour: only the entry count counts).
inline std::vector<size_t> pc_evict_plan(const std::vector<PcEntryInfo>& e, size_t max_entries, size_t budget_bytes) {
    std::vector<size_t> order(e.size());
    for (size_t i = 0; i < e.size(); i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return e[a].stamp < e[b].stamp; });
    size_t total = 0;
    for (const PcEntryInfo& x : e) total += x.bytes;
    std::vector<size_t> drop;
    size_t count = e.size();
    for (size_t k = 0; k < order.size() && (count > max_entries || (budget_bytes > 0 && total > budget_bytes)); k++) {
        drop.push_back(order[k]);
        total -= e[order[k]].bytes;
        count--;
    }
    return drop;
}

}  // namespace lb
