// engine/membw.cpp - see membw.h. The read loop is the one the marketplace estimates were calibrated with (engine/catalog.cpp):
// four independent 64-bit accumulators per thread over its slice of the buffer.
#include "membw.h"

#include "platform.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <new>
#include <thread>

namespace veltra::membw {
namespace {

std::atomic<uint64_t> g_sink{0};   // keeps the compiler from dropping the reads

double run_passes(const uint64_t* buf, size_t words, int threads, int passes, const std::vector<int>& pin_cpus) {
    threads = std::max(1, threads);
    double best = 0;
    for (int pass = 0; pass < std::max(1, passes); pass++) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; t++)
            pool.emplace_back([&, t] {
                if (t < static_cast<int>(pin_cpus.size())) plat::pin_current_thread(pin_cpus[t]);
                uint64_t a = 0, b = 0, c = 0, d = 0;
                const size_t lo = words * t / threads, hi = words * (t + 1) / threads;
                for (size_t i = lo; i + 4 <= hi; i += 4) { a += buf[i]; b += buf[i + 1]; c += buf[i + 2]; d += buf[i + 3]; }
                g_sink += a + b + c + d;
            });
        for (auto& th : pool) th.join();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (s > 0) best = std::max(best, words * 8 / 1e9 / s);
    }
    return best;
}

std::unique_ptr<uint64_t[]> make_buffer(size_t bytes, size_t* words) {
    *words = std::max<size_t>(bytes / 8, 4096);
    try {
        std::unique_ptr<uint64_t[]> buf(new uint64_t[*words]);
        for (size_t i = 0; i < *words; i++) buf[i] = i;
        return buf;
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

}  // namespace

double measure_gbs(int threads, size_t bytes, int passes, const std::vector<int>& pin_cpus) {
    size_t words = 0;
    const auto buf = make_buffer(bytes, &words);
    return buf ? run_passes(buf.get(), words, threads, passes, pin_cpus) : 0.0;
}

std::vector<Sample> sweep(const std::vector<int>& counts, size_t bytes, int passes, double budget_s, const std::vector<int>& pin_cpus) {
    std::vector<Sample> out;
    size_t words = 0;
    const auto buf = make_buffer(bytes, &words);
    if (!buf) return out;
    const auto t0 = std::chrono::steady_clock::now();
    for (int n : counts) {
        if (!out.empty() && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > budget_s) break;
        out.push_back({n, run_passes(buf.get(), words, n, passes, pin_cpus)});
    }
    return out;
}

size_t buffer_bytes_for(uint64_t l3_total_bytes, uint64_t available_ram_bytes) {
    constexpr uint64_t kMin = 256ull << 20, kMax = 1ull << 30;
    uint64_t b = std::max<uint64_t>(kMin, 4 * l3_total_bytes);
    if (available_ram_bytes) b = std::min<uint64_t>(b, std::max<uint64_t>(available_ram_bytes / 8, 32ull << 20));
    return static_cast<size_t>(std::min(b, kMax));
}

std::vector<int> candidate_counts(int p_cores, int physical, int logical, int cap) {
    std::vector<int> v;
    for (int n : {p_cores / 2, p_cores, physical, logical})
        if (n >= 1) v.push_back(std::min(n, std::max(1, cap)));
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

int pick_threads(const std::vector<Sample>& samples, double fraction) {
    double best = 0;
    for (const Sample& s : samples) best = std::max(best, s.gbs);
    if (best <= 0) return 0;
    int pick = 0;
    for (const Sample& s : samples)
        if (s.gbs >= fraction * best && (pick == 0 || s.threads < pick)) pick = s.threads;
    return pick;
}

}  // namespace veltra::membw
