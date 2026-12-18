// Measurement-only fine timers for the HC / DeltaNet bandwidth experiment. Compiled in only with -DHCW_TIMERS=1 (separate build dir); production macros are empty.
#pragma once
#ifdef HCW_TIMERS
#include <chrono>
#include <cstdlib>
#include <cstdlib>
#include <cstdlib>
#include <cstdio>
#include <cstring>
namespace lb {
struct HcwT {
    static constexpr int NS = 64;
    double ns[10][NS]; long n[10][NS];
    int ctx = 0;   // 1 = inside hyb_deltanet, 2 = inside hyb_hc_pre
    bool on = std::getenv("HCW") != nullptr;
    HcwT() { reset(); }
    void reset() { std::memset(ns, 0, sizeof ns); std::memset(n, 0, sizeof n); }
    static const char* name(int s) {
        static const char* nm[NS] = {"hc.norm_region", "hc.silu", "hc.mix_inj_region", "hc.inject", "dn.gates_region", "dn.rule_region", "hc_pre.total", "dn.total", "dn.post_rule(dn_out call)", "hc.n9",
            "down.prep", "down.region", "down.combine", "", "", "", "", "", "", "",
            "up.prep", "up.region", "up.combine", "", "", "", "", "", "", "",
            "qkvz.prep", "qkvz.region", "qkvz.combine", "", "", "", "", "", "", "",
            "dnout.prep", "dnout.region", "dnout.combine", "", "", "", "", "", "", "",
            "", "", "", "", "", "", "", "", "", ""};
        return nm[s];
    }
    ~HcwT() {
        if (!on) return;
        for (int c = 1; c < 10; c++) for (int s = 0; s < NS; s++) if (n[c][s]) std::fprintf(stderr, "HCW T=%d %s ms=%.3f n=%ld us_each=%.2f\n", c, name(s), ns[c][s] / 1e6, n[c][s], ns[c][s] / 1e3 / n[c][s]);
    }
};
inline HcwT g_hcw;
inline long long hcw_now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline void hcw_add(int T, int slot, long long t0) { if (!g_hcw.on) return; const int c = T > 9 ? 9 : T; g_hcw.ns[c][slot] += (double)(hcw_now() - t0); g_hcw.n[c][slot]++; }
}
#define HCW_T0(v) long long v = ::lb::g_hcw.on ? ::lb::hcw_now() : 0
#define HCW_ADD(T, slot, v) ::lb::hcw_add((T), (slot), (v))
#define HCW_CTX(c) (::lb::g_hcw.ctx = (c))
#else
#define HCW_T0(v)
#define HCW_ADD(T, slot, v)
#define HCW_CTX(c)
#endif
