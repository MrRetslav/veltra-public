// APEX RC1 (A3): verify-cost calibration per machine + model. Only the draft-length choice reads these numbers; every emitted token still comes
// from the verify pass, so the output is unchanged. This is a timing table of the machine, not a model calibration: no weights change.
// The built-in tables kApexCostFull / kApexCostUnion (apex_chain.h) stay the fallback.
//   - first decode with APEX chains (per process, per key): ~1-3 s of real verify passes at T = 1, 2, 4, 8 (interleaved, median of 2-5 reps)
//     at the current position (the K/V they write lies beyond the committed length: the next real pass overwrites it, like a rejected draft).
//     Ratios t(T)/t(1), T = 3, 5..7 interpolated, T = 9..15 extrapolated (slope 4->8).
//   - cached as one line per key in LB_APEX_CALIB_FILE, default <app data dir>/apex_calib.txt (key = CPU brand, logical CPUs, threads, model
//     shape, moe-k, head mode, ISA), so later starts skip the measurement.
//   - online: an EMA of the T = 1 verify time and of t(T)/t(1) for every executed pass keeps the table matched to the run.
//   LB_APEX_CALIB=0       off: the built-in tables, no online update. LB_APEX_COST given: that table, no calibration.
//   --apex-tune           measure again at the next decode and replace the cached line (LB_APEX_CALIB=2 does the same).
//   If the cache file cannot be read or written, the measurement is used for this process only; if it is implausible, the built-in table is used.
//   LB_APEX_CALIB_LOG=1   one line with the online table at the end of every generation
// Hybrid (DeltaNet) models are not measured (their recurrent state is not rewound by a plain forward): table + online update only.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "lb_common.h"
#include "platform.h"
#include "apex_chain.h"
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace lb {

inline bool apex_calib_off() { const char* e = env_get("APEX_CALIB"); return e && std::atoi(e) == 0; }
inline bool apex_calib_wanted() { return !apex_calib_off() && !env_get("APEX_COST"); }
inline bool apex_calib_retune() { const char* e = env_get("APEX_CALIB"); return e && std::atoi(e) == 2; }

inline std::string apex_cpu_brand() {
    std::string s;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    unsigned r[12] = {0};
    if (__get_cpuid(0x80000002u, &r[0], &r[1], &r[2], &r[3]) && __get_cpuid(0x80000003u, &r[4], &r[5], &r[6], &r[7]) &&
        __get_cpuid(0x80000004u, &r[8], &r[9], &r[10], &r[11])) {
        char b[49];
        std::memcpy(b, r, 48);
        b[48] = 0;
        s = b;
    }
#endif
    std::string o;   // trimmed, no tabs / '|'
    for (char c : s) if (c != '\t' && c != '|' && c != '\n' && !(c == ' ' && (o.empty() || o.back() == ' '))) o += c;
    while (!o.empty() && o.back() == ' ') o.pop_back();
    return o.empty() ? std::string("cpu") : o;
}

struct ApexCalib {
    std::mutex mu;
    bool active = false;                       // online table in use (false: the built-in table, as before RC1)
    std::string key, source = "table";
    double cost[kApexChainMax + 2] = {0};      // [T], T = 1..15, relative to T = 1
    double table[kApexChainMax + 2] = {0};     // built-in table measured on the reference machine (fallback, printed for comparison)
    double ms1 = 0;                            // T = 1 verify ms: measured, then online EMA
    long online = 0;

    void set_table(const double* t) {
        for (int T = 1; T <= kApexChainMax + 1; T++) table[T] = cost[T] = t[T];
    }
    std::string row(const double* c) const {
        std::string s;
        char b[32];
        for (int T = 1; T <= kApexChainMax + 1; T++) { std::snprintf(b, sizeof b, "%s%.2f", T > 1 ? "," : "", c[T]); s += b; }
        return s;
    }
    // online update after a verify pass of T tokens (decode kernels, T <= 15)
    void observe(int T, double ms) {
        if (!active || ms <= 0 || T < 1 || T > kApexChainMax + 1) return;
        if (T == 1) { ms1 = ms1 > 0 ? 0.9 * ms1 + 0.1 * ms : ms; return; }
        if (ms1 <= 0) return;
        const double r = std::clamp(ms / ms1, 0.7 * cost[T], 1.4 * cost[T]);   // one noisy pass moves the entry a little at most
        cost[T] = std::max(1.0, 0.95 * cost[T] + 0.05 * r);
        online++;
    }
};

inline std::string apex_calib_file() {
    if (const char* e = env_get("APEX_CALIB_FILE")) if (*e) return e;
    const std::string d = veltra::plat::app_data_dir();
    return d.empty() ? std::string() : d + "/apex_calib.txt";
}

// cache line: key \t ms1 \t c1,..,c15 (a fourth field written by older builds is ignored)
inline bool apex_calib_load(ApexCalib& c) {
    const std::string path = apex_calib_file();
    if (path.empty()) return false;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.compare(0, c.key.size() + 1, c.key + "\t") != 0) continue;
        const char* p = line.c_str() + c.key.size() + 1;
        char* e = nullptr;
        const double ms1 = std::strtod(p, &e);
        if (e == p || *e != '\t') return false;
        p = e + 1;
        double v[kApexChainMax + 2] = {0};
        for (int T = 1; T <= kApexChainMax + 1; T++) {
            v[T] = std::strtod(p, &e);
            if (e == p || v[T] < 0.5 || v[T] > 40) return false;
            p = *e == ',' ? e + 1 : e;
        }
        for (int T = 1; T <= kApexChainMax + 1; T++) c.cost[T] = v[T];
        c.ms1 = ms1;
        return true;
    }
    return false;
}

inline void apex_calib_save(const ApexCalib& c) {
    const std::string path = apex_calib_file();
    if (path.empty()) return;
    std::vector<std::string> keep;
    {
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line))
            if (!line.empty() && line.compare(0, c.key.size() + 1, c.key + "\t") != 0 && keep.size() < 200) keep.push_back(line);
    }
    char b[64];
    std::snprintf(b, sizeof b, "%.3f", c.ms1);
    std::string me = c.key + "\t" + b + "\t" + c.row(c.cost);
    keep.push_back(me);
    std::ofstream o(path, std::ios::trunc);
    for (const auto& l : keep) o << l << "\n";
    if (!o) std::fprintf(stderr, "[apex-calib] could not write %s (calibration is used for this process only)\n", path.c_str());
}

// Measures the verify-cost ratios. pass_ms(T) runs one real verify pass of T tokens and returns its wall time in ms.
// Returns false (and leaves c.cost alone) when the numbers are implausible.
inline bool apex_calib_measure(ApexCalib& c, const std::function<double(int)>& pass_ms, double* spent_ms) {
    using Clk = std::chrono::steady_clock;
    const auto t0 = Clk::now();
    auto el = [&] { return std::chrono::duration<double, std::milli>(Clk::now() - t0).count(); };
    pass_ms(1);   // warm-up (caches, thread wake-up)
    pass_ms(4);
    static constexpr int kT[4] = {1, 2, 4, 8};
    std::vector<double> v[4];
    for (int rep = 0; rep < 5; rep++) {
        for (int i = 0; i < 4; i++) {   // the order of T alternates between reps
            const int j = rep % 2 ? 3 - i : i;
            v[j].push_back(pass_ms(kT[j]));
        }
        if ((rep >= 1 && el() > 1500) || el() > 2500) break;
    }
    auto med = [](std::vector<double> x) { std::sort(x.begin(), x.end()); const size_t n = x.size(); return n % 2 ? x[n / 2] : 0.5 * (x[n / 2 - 1] + x[n / 2]); };
    const double m1 = med(v[0]), m2 = med(v[1]), m4 = med(v[2]), m8 = med(v[3]);
    double r2 = m2 / m1, r4 = m4 / m1, r8 = m8 / m1;
    bool ok = m1 > 0 && std::isfinite(r2) && std::isfinite(r4) && std::isfinite(r8) && r2 >= 0.8 && r2 <= 3.0 && r4 >= 0.8 && r4 <= 6.0 && r8 >= 0.8 && r8 <= 12.0;
    if (ok) {
        r2 = std::max(1.0, r2);
        r4 = std::max(r2, r4);
        r8 = std::max(r4, r8);
        double n[kApexChainMax + 2] = {0};
        n[1] = 1.0; n[2] = r2; n[3] = 0.5 * (r2 + r4); n[4] = r4;
        for (int T = 5; T <= 8; T++) n[T] = r4 + (r8 - r4) * (T - 4) / 4.0;
        const double slope = std::max(0.0, (r8 - r4) / 4.0);
        for (int T = 9; T <= kApexChainMax + 1; T++) n[T] = r8 + slope * (T - 8);
        for (int T = 1; T <= kApexChainMax + 1; T++) c.cost[T] = n[T];
        c.ms1 = m1;
    }
    if (spent_ms) *spent_ms = el();
    return ok;
}

}  // namespace lb
